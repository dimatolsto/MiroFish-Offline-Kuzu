from __future__ import annotations

from pathlib import Path

from app.config import Config
from app.storage.kuzu_storage import KuzuStorage
from app.utils.bm25_utils import BM25Ranker, normalize_score_map, tokenize_for_bm25


class _StubEmbeddingService:
    def embed(self, text: str):
        return [1.0, 0.0]

    def embed_batch(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _StubNERExtractor:
    def extract(self, text: str, ontology):
        entities = [
            {"name": "Alpha", "type": "Org", "attributes": {}},
            {"name": "Beta", "type": "Topic", "attributes": {}},
        ]
        relations = [
            {
                "source": "Alpha",
                "target": "Beta",
                "type": "MENTIONS",
                "fact": text,
            }
        ]

        if "gamma" in text.lower():
            entities.append({"name": "Gamma", "type": "Org", "attributes": {}})
            relations.append(
                {
                    "source": "Gamma",
                    "target": "Beta",
                    "type": "MENTIONS",
                    "fact": text,
                }
            )

        return {"entities": entities, "relations": relations}


def _create_storage(db_path: Path) -> KuzuStorage:
    return KuzuStorage(
        db_path=str(db_path),
        embedding_service=_StubEmbeddingService(),
        ner_extractor=_StubNERExtractor(),
    )


def test_bm25_ranker_prefers_overlap():
    ranker = BM25Ranker(
        doc_ids=["doc_a", "doc_b"],
        documents=["market rally momentum", "football transfer window"],
    )

    scores = normalize_score_map(ranker.score("market rally"))
    assert scores["doc_a"] > scores["doc_b"]


def test_tokenizer_handles_english_cjk_and_unicode():
    english_tokens = tokenize_for_bm25("Graph Build pipeline works")
    assert "graph" in english_tokens
    assert "build" in english_tokens

    cjk_tokens = tokenize_for_bm25("中国经济增长")
    assert "中" in cjk_tokens
    assert "中国" in cjk_tokens

    mixed_tokens = tokenize_for_bm25("ＣＮＮ market，增长")
    assert "cnn" in mixed_tokens
    assert "market" in mixed_tokens


def test_kuzu_search_builds_reuses_and_invalidates_bm25_cache(tmp_path):
    storage = _create_storage(tmp_path / "cache_test.kuzu")
    graph_id = storage.create_graph("Cache Test")
    storage.set_ontology(graph_id, {})

    storage.add_text(graph_id, "Alpha drives market rally.")
    assert (graph_id, "edges") not in storage._bm25_cache

    first = storage.search(graph_id=graph_id, query="market rally", scope="edges")
    assert first["edges"]
    assert (graph_id, "edges") in storage._bm25_cache
    cached_ranker = storage._bm25_cache[(graph_id, "edges")]

    storage.search(graph_id=graph_id, query="market rally", scope="edges")
    assert storage._bm25_cache[(graph_id, "edges")] is cached_ranker

    storage.add_text(graph_id, "Gamma shifts policy narrative.")
    assert (graph_id, "edges") not in storage._bm25_cache

    refreshed = storage.search(graph_id=graph_id, query="policy narrative", scope="edges")
    assert refreshed["edges"]
    assert (graph_id, "edges") in storage._bm25_cache


def test_search_response_shape_is_stable(tmp_path):
    storage = _create_storage(tmp_path / "shape_test.kuzu")
    graph_id = storage.create_graph("Shape Test")
    storage.set_ontology(graph_id, {})
    storage.add_text(graph_id, "Alpha and Beta discuss market behavior.")

    result = storage.search(graph_id=graph_id, query="market", limit=5, scope="both")
    assert set(result.keys()) == {"edges", "nodes", "query"}
    assert result["query"] == "market"

    if result["edges"]:
        edge = result["edges"][0]
        assert "uuid" in edge
        assert "name" in edge
        assert "fact" in edge
        assert "score" in edge

    if result["nodes"]:
        node = result["nodes"][0]
        assert "uuid" in node
        assert "name" in node
        assert "summary" in node
        assert "score" in node


def test_rrf_prefers_bm25_match_when_vector_scores_tie(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "SEARCH_VECTOR_WEIGHT", 0.5)
    monkeypatch.setattr(Config, "SEARCH_KEYWORD_WEIGHT", 0.5)
    monkeypatch.setattr(Config, "SEARCH_RRF_K", 60)
    monkeypatch.setattr(Config, "SEARCH_BM25_TOP_K", 100)

    storage = _create_storage(tmp_path / "rrf_test.kuzu")
    graph_id = storage.create_graph("RRF Test")
    storage.set_ontology(graph_id, {})

    storage.add_text(graph_id, "Market rally accelerates across sectors.")
    storage.add_text(graph_id, "Sports transfer rumors spread quickly.")

    result = storage.search(graph_id=graph_id, query="market rally", limit=2, scope="edges")
    assert result["edges"]
    top_fact = result["edges"][0].get("fact", "").lower()
    assert "market" in top_fact
