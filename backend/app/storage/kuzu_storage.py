"""
KuzuStorage — embedded Kuzu implementation of GraphStorage.

This backend is fully local (no server, no Docker requirement).
It preserves the GraphStorage contract used across the app.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ..config import Config
from ..utils.bm25_utils import BM25Ranker
from .embedding_service import EmbeddingService
from .graph_storage import GraphStorage
from .ner_extractor import NERExtractor

try:
    import kuzu
except Exception as exc:  # pragma: no cover - import guard
    kuzu = None
    _kuzu_import_error = exc
else:
    _kuzu_import_error = None


logger = logging.getLogger("mirofish.kuzu_storage")


class KuzuStorage(GraphStorage):
    """
    Kuzu implementation of the GraphStorage interface.

    Concurrency model:
    - One thread-local Kuzu connection per thread
    - A process-local write lock to serialize writes safely
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        ner_extractor: Optional[NERExtractor] = None,
    ):
        if kuzu is None:
            raise RuntimeError(
                "Kuzu Python package is not available. Install dependency `kuzu`."
            ) from _kuzu_import_error

        self._db_path = db_path or Config.KUZU_DB_PATH
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)

        self._db = kuzu.Database(self._db_path)
        self._conn_local = threading.local()
        self._write_lock = threading.RLock()
        self._cache_lock = threading.RLock()
        self._bm25_cache: Dict[tuple[str, str], BM25Ranker] = {}

        self._embedding = embedding_service or EmbeddingService()
        self._ner = ner_extractor or NERExtractor()

        self._ensure_schema()

    def close(self):
        # Kuzu Python handles connection cleanup via GC; keep explicit hook for API parity.
        pass

    def _conn(self):
        conn = getattr(self._conn_local, "conn", None)
        if conn is None:
            conn = kuzu.Connection(self._db)
            self._conn_local.conn = conn
        return conn

    @staticmethod
    def _q(value: Any) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return str(value)
        # Escape for Cypher string literals, including control chars that break parsing.
        escaped = (
            str(value)
            .replace("\\", "\\\\")
            .replace("'", "''")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        return "'" + escaped + "'"

    def _execute(self, query: str, params: Optional[Dict[str, Any]] = None):
        if params is None:
            return self._conn().execute(query)
        return self._conn().execute(query, params)

    def _rows(self, result) -> List[Dict[str, Any]]:
        if result is None:
            return []
        rows: List[Dict[str, Any]] = []
        col_names: List[str] = []
        try:
            col_names = list(result.get_column_names())
        except Exception:
            col_names = []

        while True:
            try:
                has_next = result.has_next()
            except Exception:
                break
            if not has_next:
                break
            raw = result.get_next()
            if isinstance(raw, dict):
                rows.append(raw)
            elif isinstance(raw, (list, tuple)):
                if col_names and len(col_names) == len(raw):
                    rows.append(dict(zip(col_names, raw)))
                else:
                    rows.append({str(i): v for i, v in enumerate(raw)})
            else:
                rows.append({"0": raw})
        return rows

    @staticmethod
    def _cosine(vec_a: List[float], vec_b: List[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _get_hybrid_weights(self) -> tuple[float, float]:
        default_vector = 0.5
        default_keyword = 0.5

        try:
            vector_weight = float(Config.SEARCH_VECTOR_WEIGHT)
            keyword_weight = float(Config.SEARCH_KEYWORD_WEIGHT)
        except (TypeError, ValueError):
            return default_vector, default_keyword

        if not math.isfinite(vector_weight) or not math.isfinite(keyword_weight):
            return default_vector, default_keyword
        if vector_weight < 0 or keyword_weight < 0:
            return default_vector, default_keyword

        total = vector_weight + keyword_weight
        if total <= 0:
            return default_vector, default_keyword

        return vector_weight / total, keyword_weight / total

    def _get_rrf_k(self) -> int:
        default_k = 60
        try:
            value = int(Config.SEARCH_RRF_K)
        except (TypeError, ValueError):
            return default_k
        if value <= 0:
            return default_k
        return value

    def _get_bm25_top_k(self) -> int:
        default_top_k = 100
        try:
            value = int(Config.SEARCH_BM25_TOP_K)
        except (TypeError, ValueError):
            return default_top_k
        if value <= 0:
            return default_top_k
        return value

    @staticmethod
    def _rank_map_from_scores(scores: Dict[str, float]) -> Dict[str, int]:
        """
        Convert score map into dense ranks (1 = best), tie-safe.
        """
        if not scores:
            return {}
        rounded_scores = {doc_id: round(float(score), 12) for doc_id, score in scores.items()}
        unique_sorted = sorted(set(rounded_scores.values()), reverse=True)
        dense_rank = {score: idx + 1 for idx, score in enumerate(unique_sorted)}
        return {doc_id: dense_rank[score] for doc_id, score in rounded_scores.items()}

    @staticmethod
    def _rrf_fuse(
        doc_ids: List[str],
        rank_sources: List[tuple[Dict[str, int], float]],
        rrf_k: int,
    ) -> Dict[str, float]:
        fused: Dict[str, float] = {}
        for doc_id in doc_ids:
            total = 0.0
            for rank_map, weight in rank_sources:
                rank = rank_map.get(doc_id)
                if rank is None:
                    continue
                total += weight / float(rrf_k + rank)
            fused[doc_id] = total
        return fused

    @staticmethod
    def _top_k_positive_scores(scores: Dict[str, float], top_k: int) -> Dict[str, float]:
        if not scores:
            return {}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        filtered = [(doc_id, score) for doc_id, score in ranked if score > 0][:top_k]
        return {doc_id: score for doc_id, score in filtered}

    def _invalidate_bm25_cache(self, graph_id: str) -> None:
        with self._cache_lock:
            for cache_key in list(self._bm25_cache.keys()):
                if cache_key[0] == graph_id:
                    self._bm25_cache.pop(cache_key, None)

    def _get_or_build_bm25_ranker(
        self,
        graph_id: str,
        scope: str,
        doc_ids: List[str],
        documents: List[str],
    ) -> BM25Ranker:
        cache_key = (graph_id, scope)
        with self._cache_lock:
            cached = self._bm25_cache.get(cache_key)
            if cached is not None and cached.doc_ids == doc_ids:
                return cached

        ranker = BM25Ranker(doc_ids=doc_ids, documents=documents)
        with self._cache_lock:
            self._bm25_cache[cache_key] = ranker
        return ranker

    def _ensure_schema(self):
        schema_queries = [
            """
            CREATE NODE TABLE IF NOT EXISTS Graph(
                graph_id STRING,
                name STRING,
                description STRING,
                ontology_json STRING,
                created_at STRING,
                PRIMARY KEY(graph_id)
            )
            """,
            """
            CREATE NODE TABLE IF NOT EXISTS Entity(
                entity_key STRING,
                uuid STRING,
                graph_id STRING,
                name STRING,
                name_lower STRING,
                entity_type STRING,
                summary STRING,
                attributes_json STRING,
                embedding_json STRING,
                created_at STRING,
                PRIMARY KEY(entity_key)
            )
            """,
            """
            CREATE NODE TABLE IF NOT EXISTS Episode(
                uuid STRING,
                graph_id STRING,
                data STRING,
                processed BOOL,
                created_at STRING,
                PRIMARY KEY(uuid)
            )
            """,
            """
            CREATE REL TABLE IF NOT EXISTS RELATION(
                FROM Entity TO Entity,
                uuid STRING,
                graph_id STRING,
                name STRING,
                fact STRING,
                fact_embedding_json STRING,
                attributes_json STRING,
                episode_ids_json STRING,
                created_at STRING,
                valid_at STRING,
                invalid_at STRING,
                expired_at STRING
            )
            """,
        ]

        with self._write_lock:
            for query in schema_queries:
                try:
                    self._execute(query)
                except Exception as exc:
                    logger.warning("Kuzu schema setup warning: %s", exc)

    def create_graph(self, name: str, description: str = "") -> str:
        graph_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        query = f"""
        CREATE (g:Graph {{
            graph_id: {self._q(graph_id)},
            name: {self._q(name)},
            description: {self._q(description)},
            ontology_json: {self._q("{}")},
            created_at: {self._q(now)}
        }})
        """
        with self._write_lock:
            self._execute(query)
        return graph_id

    def delete_graph(self, graph_id: str) -> None:
        with self._write_lock:
            self._execute(
                f"MATCH (src:Entity)-[r:RELATION]->(tgt:Entity) WHERE r.graph_id={self._q(graph_id)} DELETE r"
            )
            self._execute(f"MATCH (e:Episode) WHERE e.graph_id={self._q(graph_id)} DELETE e")
            self._execute(f"MATCH (n:Entity) WHERE n.graph_id={self._q(graph_id)} DELETE n")
            self._execute(f"MATCH (g:Graph) WHERE g.graph_id={self._q(graph_id)} DELETE g")
            self._invalidate_bm25_cache(graph_id)

    def set_ontology(self, graph_id: str, ontology: Dict[str, Any]) -> None:
        ontology_json = json.dumps(ontology, ensure_ascii=False)
        with self._write_lock:
            self._execute(
                f"""
                MATCH (g:Graph) WHERE g.graph_id={self._q(graph_id)}
                SET g.ontology_json={self._q(ontology_json)}
                """
            )

    def get_ontology(self, graph_id: str) -> Dict[str, Any]:
        rows = self._rows(
            self._execute(
                f"MATCH (g:Graph) WHERE g.graph_id={self._q(graph_id)} RETURN g.ontology_json AS oj"
            )
        )
        if not rows:
            return {}
        raw = rows[0].get("oj")
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except Exception:
            return {}

    def add_text(self, graph_id: str, text: str) -> str:
        episode_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        ontology = self.get_ontology(graph_id)
        extraction = self._ner.extract(text, ontology)
        entities = extraction.get("entities", [])
        relations = extraction.get("relations", [])

        entity_summaries = [f"{e['name']} ({e['type']})" for e in entities]
        fact_texts = [r.get("fact", f"{r['source']} {r['type']} {r['target']}") for r in relations]
        all_texts = entity_summaries + fact_texts

        embeddings: List[List[float]] = []
        if all_texts:
            try:
                embeddings = self._embedding.embed_batch(all_texts)
            except Exception as exc:
                logger.warning("Embedding failed in add_text, using empty vectors: %s", exc)
                embeddings = [[] for _ in all_texts]
        entity_embeddings = embeddings[: len(entities)]
        relation_embeddings = embeddings[len(entities) :]

        with self._write_lock:
            self._execute(
                """
                CREATE (ep:Episode {
                    uuid: $episode_id,
                    graph_id: $graph_id,
                    data: $data,
                    processed: true,
                    created_at: $created_at
                })
                """,
                {
                    "episode_id": episode_id,
                    "graph_id": graph_id,
                    "data": text,
                    "created_at": now,
                },
            )

            entity_uuid_map: Dict[str, str] = {}
            for idx, entity in enumerate(entities):
                ename = entity["name"]
                etype = entity.get("type", "Entity") or "Entity"
                attrs = json.dumps(entity.get("attributes", {}), ensure_ascii=False)
                summary = entity_summaries[idx]
                embedding_json = json.dumps(entity_embeddings[idx] if idx < len(entity_embeddings) else [])
                entity_key = f"{graph_id}|{ename.lower()}"
                new_uuid = str(uuid.uuid4())

                merge_q = """
                MERGE (n:Entity {entity_key: $entity_key})
                ON CREATE SET
                    n.uuid=$new_uuid,
                    n.graph_id=$graph_id,
                    n.name=$name,
                    n.name_lower=$name_lower,
                    n.entity_type=$entity_type,
                    n.summary=$summary,
                    n.attributes_json=$attributes_json,
                    n.embedding_json=$embedding_json,
                    n.created_at=$created_at
                ON MATCH SET
                    n.attributes_json=$attributes_json,
                    n.embedding_json=$embedding_json,
                    n.entity_type=CASE WHEN n.entity_type IS NULL OR n.entity_type='' THEN $entity_type ELSE n.entity_type END,
                    n.summary=CASE WHEN n.summary IS NULL OR n.summary='' THEN $summary ELSE n.summary END
                RETURN n.uuid AS uuid
                """
                rows = self._rows(
                    self._execute(
                        merge_q,
                        {
                            "entity_key": entity_key,
                            "new_uuid": new_uuid,
                            "graph_id": graph_id,
                            "name": ename,
                            "name_lower": ename.lower(),
                            "entity_type": etype,
                            "summary": summary,
                            "attributes_json": attrs,
                            "embedding_json": embedding_json,
                            "created_at": now,
                        },
                    )
                )
                actual_uuid = (rows[0].get("uuid") if rows else None) or new_uuid
                entity_uuid_map[ename.lower()] = actual_uuid

            for idx, relation in enumerate(relations):
                source_uuid = entity_uuid_map.get(str(relation.get("source", "")).lower())
                target_uuid = entity_uuid_map.get(str(relation.get("target", "")).lower())
                if not source_uuid or not target_uuid:
                    continue
                r_uuid = str(uuid.uuid4())
                r_type = relation.get("type", "RELATED_TO")
                fact = relation.get("fact", "")
                fact_embedding_json = json.dumps(
                    relation_embeddings[idx] if idx < len(relation_embeddings) else []
                )

                self._execute(
                    """
                    MATCH (src:Entity), (tgt:Entity)
                    WHERE src.uuid=$source_uuid AND tgt.uuid=$target_uuid
                    CREATE (src)-[:RELATION {
                        uuid: $relation_uuid,
                        graph_id: $graph_id,
                        name: $relation_type,
                        fact: $fact,
                        fact_embedding_json: $fact_embedding_json,
                        attributes_json: $attributes_json,
                        episode_ids_json: $episode_ids_json,
                        created_at: $created_at,
                        valid_at: NULL,
                        invalid_at: NULL,
                        expired_at: NULL
                    }]->(tgt)
                    """,
                    {
                        "source_uuid": source_uuid,
                        "target_uuid": target_uuid,
                        "relation_uuid": r_uuid,
                        "graph_id": graph_id,
                        "relation_type": r_type,
                        "fact": fact,
                        "fact_embedding_json": fact_embedding_json,
                        "attributes_json": "{}",
                        "episode_ids_json": json.dumps([episode_id]),
                        "created_at": now,
                    },
                )

            self._invalidate_bm25_cache(graph_id)

        return episode_id

    def add_text_batch(
        self,
        graph_id: str,
        chunks: List[str],
        batch_size: int = 3,
        progress_callback: Optional[Callable] = None,
    ) -> List[str]:
        episode_ids: List[str] = []
        total = max(len(chunks), 1)
        for idx, chunk in enumerate(chunks):
            if not chunk or not chunk.strip():
                continue
            episode_ids.append(self.add_text(graph_id, chunk))
            if progress_callback:
                progress_callback((idx + 1) / total)
        return episode_ids

    def import_graph_data(
        self,
        graph_id: str,
        payload: Dict[str, Any],
        progress_callback: Optional[Callable] = None,
    ) -> Dict[str, int]:
        nodes = payload.get("nodes", [])
        edges = payload.get("edges", [])
        total_steps = max(len(nodes) + len(edges), 1)

        node_texts = []
        for node in nodes:
            label = next((label for label in node.get("labels", []) if label != "Entity"), "Entity")
            summary = str(node.get("summary") or "").strip()
            text = f"{node.get('name', '')} ({label}) {summary}".strip()
            node_texts.append(text)

        edge_texts = []
        for edge in edges:
            fact = str(edge.get("fact") or "").strip()
            if not fact:
                fact = (
                    f"{edge.get('source_node_uuid', '')} "
                    f"{edge.get('name', 'RELATED_TO')} "
                    f"{edge.get('target_node_uuid', '')}"
                ).strip()
            edge_texts.append(fact)

        embeddings: List[List[float]] = []
        all_texts = node_texts + edge_texts
        if all_texts:
            try:
                embeddings = self._embedding.embed_batch(all_texts)
            except Exception as exc:
                logger.warning("Embedding failed in import_graph_data, using empty vectors: %s", exc)
                embeddings = [[] for _ in all_texts]

        node_embeddings = embeddings[: len(nodes)]
        edge_embeddings = embeddings[len(nodes) :]

        with self._write_lock:
            for idx, node in enumerate(nodes):
                labels = node.get("labels", [])
                entity_type = next((label for label in labels if label != "Entity"), "Entity")
                node_uuid = str(node["uuid"])
                entity_key = f"{graph_id}|{node_uuid}"
                self._execute(
                    """
                    MERGE (n:Entity {entity_key: $entity_key})
                    SET
                        n.uuid=$uuid,
                        n.graph_id=$graph_id,
                        n.name=$name,
                        n.name_lower=$name_lower,
                        n.entity_type=$entity_type,
                        n.summary=$summary,
                        n.attributes_json=$attributes_json,
                        n.embedding_json=$embedding_json,
                        n.created_at=$created_at
                    """,
                    {
                        "entity_key": entity_key,
                        "uuid": node_uuid,
                        "graph_id": graph_id,
                        "name": node.get("name", ""),
                        "name_lower": str(node.get("name", "")).lower(),
                        "entity_type": entity_type,
                        "summary": node.get("summary", ""),
                        "attributes_json": json.dumps(node.get("attributes", {}), ensure_ascii=False),
                        "embedding_json": json.dumps(
                            node_embeddings[idx] if idx < len(node_embeddings) else []
                        ),
                        "created_at": node.get("created_at") or datetime.now(timezone.utc).isoformat(),
                    },
                )
                if progress_callback:
                    progress_callback(
                        f"Importing nodes ({idx + 1}/{len(nodes)})...",
                        (idx + 1) / total_steps,
                    )

            for idx, edge in enumerate(edges):
                fact = str(edge.get("fact") or "").strip()
                self._execute(
                    """
                    MATCH (src:Entity), (tgt:Entity)
                    WHERE src.uuid=$source_uuid AND tgt.uuid=$target_uuid
                    CREATE (src)-[:RELATION {
                        uuid: $uuid,
                        graph_id: $graph_id,
                        name: $name,
                        fact: $fact,
                        fact_embedding_json: $fact_embedding_json,
                        attributes_json: $attributes_json,
                        episode_ids_json: $episode_ids_json,
                        created_at: $created_at,
                        valid_at: $valid_at,
                        invalid_at: $invalid_at,
                        expired_at: $expired_at
                    }]->(tgt)
                    """,
                    {
                        "source_uuid": edge["source_node_uuid"],
                        "target_uuid": edge["target_node_uuid"],
                        "uuid": edge["uuid"],
                        "graph_id": graph_id,
                        "name": edge.get("name", "RELATED_TO"),
                        "fact": fact,
                        "fact_embedding_json": json.dumps(
                            edge_embeddings[idx] if idx < len(edge_embeddings) else []
                        ),
                        "attributes_json": json.dumps(edge.get("attributes", {}), ensure_ascii=False),
                        "episode_ids_json": "[]",
                        "created_at": edge.get("created_at") or datetime.now(timezone.utc).isoformat(),
                        "valid_at": edge.get("valid_at"),
                        "invalid_at": edge.get("invalid_at"),
                        "expired_at": edge.get("expired_at"),
                    },
                )
                if progress_callback:
                    progress_callback(
                        f"Importing edges ({idx + 1}/{len(edges)})...",
                        (len(nodes) + idx + 1) / total_steps,
                    )

            self._invalidate_bm25_cache(graph_id)

        return {
            "node_count": len(nodes),
            "edge_count": len(edges),
        }

    def wait_for_processing(
        self,
        episode_ids: List[str],
        progress_callback: Optional[Callable] = None,
        timeout: int = 600,
    ) -> None:
        # Synchronous backend; preserved for API compatibility.
        if progress_callback:
            progress_callback(1.0)

    def _entity_row_to_dict(self, row: Dict[str, Any]) -> Dict[str, Any]:
        attrs_json = row.get("attributes_json") or "{}"
        try:
            attrs = json.loads(attrs_json)
        except Exception:
            attrs = {}
        entity_type = row.get("entity_type") or ""
        labels = [entity_type] if entity_type and entity_type != "Entity" else []
        return {
            "uuid": row.get("uuid", ""),
            "name": row.get("name", ""),
            "labels": labels,
            "summary": row.get("summary", ""),
            "attributes": attrs,
            "created_at": row.get("created_at"),
        }

    def _edge_row_to_dict(self, row: Dict[str, Any]) -> Dict[str, Any]:
        attrs_json = row.get("attributes_json") or "{}"
        try:
            attrs = json.loads(attrs_json)
        except Exception:
            attrs = {}
        episode_ids_json = row.get("episode_ids_json") or "[]"
        try:
            episode_ids = json.loads(episode_ids_json)
        except Exception:
            episode_ids = []
        if not isinstance(episode_ids, list):
            episode_ids = [str(episode_ids)]
        return {
            "uuid": row.get("uuid", ""),
            "name": row.get("name", ""),
            "fact": row.get("fact", ""),
            "source_node_uuid": row.get("src_uuid", ""),
            "target_node_uuid": row.get("tgt_uuid", ""),
            "attributes": attrs,
            "fact_embedding_json": row.get("fact_embedding_json"),
            "created_at": row.get("created_at"),
            "valid_at": row.get("valid_at"),
            "invalid_at": row.get("invalid_at"),
            "expired_at": row.get("expired_at"),
            "episode_ids": episode_ids,
        }

    def get_all_nodes(self, graph_id: str, limit: int = 2000) -> List[Dict[str, Any]]:
        rows = self._rows(
            self._execute(
                f"""
                MATCH (n:Entity)
                WHERE n.graph_id={self._q(graph_id)}
                RETURN n.uuid AS uuid, n.name AS name, n.entity_type AS entity_type,
                       n.summary AS summary, n.attributes_json AS attributes_json,
                       n.created_at AS created_at
                ORDER BY n.created_at DESC
                LIMIT {int(limit)}
                """
            )
        )
        return [self._entity_row_to_dict(row) for row in rows]

    def get_node(self, uuid_value: str) -> Optional[Dict[str, Any]]:
        rows = self._rows(
            self._execute(
                f"""
                MATCH (n:Entity) WHERE n.uuid={self._q(uuid_value)}
                RETURN n.uuid AS uuid, n.name AS name, n.entity_type AS entity_type,
                       n.summary AS summary, n.attributes_json AS attributes_json,
                       n.created_at AS created_at
                LIMIT 1
                """
            )
        )
        if not rows:
            return None
        return self._entity_row_to_dict(rows[0])

    def get_node_edges(self, node_uuid: str) -> List[Dict[str, Any]]:
        rows = self._rows(
            self._execute(
                f"""
                MATCH (src:Entity)-[r:RELATION]->(tgt:Entity)
                WHERE src.uuid={self._q(node_uuid)} OR tgt.uuid={self._q(node_uuid)}
                RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact,
                       src.uuid AS src_uuid, tgt.uuid AS tgt_uuid,
                       r.fact_embedding_json AS fact_embedding_json,
                       r.attributes_json AS attributes_json, r.episode_ids_json AS episode_ids_json,
                       r.created_at AS created_at, r.valid_at AS valid_at,
                       r.invalid_at AS invalid_at, r.expired_at AS expired_at
                """
            )
        )
        return [self._edge_row_to_dict(row) for row in rows]

    def get_nodes_by_label(self, graph_id: str, label: str) -> List[Dict[str, Any]]:
        rows = self._rows(
            self._execute(
                f"""
                MATCH (n:Entity)
                WHERE n.graph_id={self._q(graph_id)} AND n.entity_type={self._q(label)}
                RETURN n.uuid AS uuid, n.name AS name, n.entity_type AS entity_type,
                       n.summary AS summary, n.attributes_json AS attributes_json,
                       n.created_at AS created_at
                """
            )
        )
        return [self._entity_row_to_dict(row) for row in rows]

    def get_all_edges(self, graph_id: str) -> List[Dict[str, Any]]:
        rows = self._rows(
            self._execute(
                f"""
                MATCH (src:Entity)-[r:RELATION]->(tgt:Entity)
                WHERE r.graph_id={self._q(graph_id)}
                RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact,
                       src.uuid AS src_uuid, tgt.uuid AS tgt_uuid,
                       r.fact_embedding_json AS fact_embedding_json,
                       r.attributes_json AS attributes_json, r.episode_ids_json AS episode_ids_json,
                       r.created_at AS created_at, r.valid_at AS valid_at,
                       r.invalid_at AS invalid_at, r.expired_at AS expired_at
                ORDER BY r.created_at DESC
                """
            )
        )
        return [self._edge_row_to_dict(row) for row in rows]

    def search(
        self,
        graph_id: str,
        query: str,
        limit: int = 10,
        scope: str = "edges",
    ):
        result = {"edges": [], "nodes": [], "query": query}
        vector_weight, keyword_weight = self._get_hybrid_weights()
        rrf_k = self._get_rrf_k()
        bm25_top_k = self._get_bm25_top_k()
        query_vec: List[float] = []
        try:
            query_vec = self._embedding.embed(query)
        except Exception:
            query_vec = []

        if scope in ("edges", "both"):
            all_edges = self.get_all_edges(graph_id)
            edge_doc_ids = [edge.get("uuid", "") for edge in all_edges]
            edge_docs = [
                f"{edge.get('name', '')} {edge.get('fact', '')}".strip() for edge in all_edges
            ]
            edge_ranker = self._get_or_build_bm25_ranker(
                graph_id=graph_id,
                scope="edges",
                doc_ids=edge_doc_ids,
                documents=edge_docs,
            )
            edge_keyword_scores = self._top_k_positive_scores(
                edge_ranker.score(query),
                bm25_top_k,
            )

            edge_vector_scores: Dict[str, float] = {}
            for edge in all_edges:
                edge_uuid = edge.get("uuid", "")
                emb_json = edge.get("fact_embedding_json")
                vec = []
                if emb_json:
                    try:
                        vec = json.loads(emb_json)
                    except Exception:
                        vec = []
                edge_vector_scores[edge_uuid] = self._cosine(query_vec, vec)

            edge_rrf_scores = self._rrf_fuse(
                doc_ids=edge_doc_ids,
                rank_sources=[
                    (self._rank_map_from_scores(edge_vector_scores), vector_weight),
                    (self._rank_map_from_scores(edge_keyword_scores), keyword_weight),
                ],
                rrf_k=rrf_k,
            )

            scored_edges = []
            for edge in all_edges:
                edge_uuid = edge.get("uuid", "")
                score = edge_rrf_scores.get(edge_uuid, 0.0)
                scored_edges.append((score, edge))
            scored_edges.sort(key=lambda x: x[0], reverse=True)
            for score, edge in scored_edges[:limit]:
                item = dict(edge)
                item["score"] = score
                result["edges"].append(item)

        if scope in ("nodes", "both"):
            scored_nodes = []
            rows = self._rows(
                self._execute(
                    f"""
                    MATCH (n:Entity) WHERE n.graph_id={self._q(graph_id)}
                    RETURN n.uuid AS uuid, n.name AS name, n.entity_type AS entity_type,
                           n.summary AS summary, n.attributes_json AS attributes_json,
                           n.embedding_json AS embedding_json, n.created_at AS created_at
                    """
                )
            )
            node_docs: List[str] = []
            node_doc_ids: List[str] = []
            normalized_nodes: List[Dict[str, Any]] = []
            for row in rows:
                node = self._entity_row_to_dict(row)
                normalized_nodes.append({"node": node, "row": row})
                node_doc_ids.append(node.get("uuid", ""))
                node_docs.append(f"{node.get('name', '')} {node.get('summary', '')}".strip())

            node_ranker = self._get_or_build_bm25_ranker(
                graph_id=graph_id,
                scope="nodes",
                doc_ids=node_doc_ids,
                documents=node_docs,
            )
            node_keyword_scores = self._top_k_positive_scores(
                node_ranker.score(query),
                bm25_top_k,
            )
            node_vector_scores: Dict[str, float] = {}

            for entry in normalized_nodes:
                node = entry["node"]
                row = entry["row"]
                node_uuid = node.get("uuid", "")
                vec = []
                emb_json = row.get("embedding_json")
                if emb_json:
                    try:
                        vec = json.loads(emb_json)
                    except Exception:
                        vec = []
                node_vector_scores[node_uuid] = self._cosine(query_vec, vec)

            node_rrf_scores = self._rrf_fuse(
                doc_ids=node_doc_ids,
                rank_sources=[
                    (self._rank_map_from_scores(node_vector_scores), vector_weight),
                    (self._rank_map_from_scores(node_keyword_scores), keyword_weight),
                ],
                rrf_k=rrf_k,
            )

            for entry in normalized_nodes:
                node = entry["node"]
                node_uuid = node.get("uuid", "")
                score = node_rrf_scores.get(node_uuid, 0.0)
                scored_nodes.append((score, node))
            scored_nodes.sort(key=lambda x: x[0], reverse=True)
            for score, node in scored_nodes[:limit]:
                item = dict(node)
                item["score"] = score
                result["nodes"].append(item)

        return result

    def get_graph_info(self, graph_id: str) -> Dict[str, Any]:
        node_rows = self._rows(
            self._execute(
                f"MATCH (n:Entity) WHERE n.graph_id={self._q(graph_id)} RETURN count(n) AS cnt"
            )
        )
        edge_rows = self._rows(
            self._execute(
                f"MATCH (src:Entity)-[r:RELATION]->(tgt:Entity) WHERE r.graph_id={self._q(graph_id)} RETURN count(r) AS cnt"
            )
        )
        type_rows = self._rows(
            self._execute(
                f"""
                MATCH (n:Entity)
                WHERE n.graph_id={self._q(graph_id)} AND n.entity_type IS NOT NULL AND n.entity_type <> ''
                RETURN DISTINCT n.entity_type AS lbl
                """
            )
        )
        return {
            "graph_id": graph_id,
            "node_count": (node_rows[0].get("cnt", 0) if node_rows else 0),
            "edge_count": (edge_rows[0].get("cnt", 0) if edge_rows else 0),
            "entity_types": [row.get("lbl") for row in type_rows if row.get("lbl")],
        }

    def get_graph_data(self, graph_id: str) -> Dict[str, Any]:
        nodes = self.get_all_nodes(graph_id)
        edge_rows = self._rows(
            self._execute(
                f"""
                MATCH (src:Entity)-[r:RELATION]->(tgt:Entity)
                WHERE r.graph_id={self._q(graph_id)}
                RETURN r.uuid AS uuid, r.name AS name, r.fact AS fact,
                       src.uuid AS src_uuid, tgt.uuid AS tgt_uuid,
                       src.name AS src_name, tgt.name AS tgt_name,
                       r.fact_embedding_json AS fact_embedding_json,
                       r.attributes_json AS attributes_json, r.episode_ids_json AS episode_ids_json,
                       r.created_at AS created_at, r.valid_at AS valid_at,
                       r.invalid_at AS invalid_at, r.expired_at AS expired_at
                """
            )
        )
        edges: List[Dict[str, Any]] = []
        for row in edge_rows:
            edge = self._edge_row_to_dict(row)
            edge["fact_type"] = edge["name"]
            edge["source_node_name"] = row.get("src_name") or ""
            edge["target_node_name"] = row.get("tgt_name") or ""
            edge["episodes"] = edge.get("episode_ids", [])
            edges.append(edge)
        return {
            "graph_id": graph_id,
            "nodes": nodes,
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }
