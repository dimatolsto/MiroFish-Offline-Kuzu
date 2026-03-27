"""
Structured graph JSON parser and normalizer.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from .file_parser import FileParser


class GraphImportParser:
    """Validate and normalize structured graph JSON payloads."""

    @classmethod
    def load_file(cls, file_path: str) -> Dict[str, Any]:
        payload = FileParser.load_json(file_path)
        return cls.normalize_payload(payload)

    @classmethod
    def normalize_payload(cls, payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Structured graph JSON must be a top-level object")

        raw_nodes = payload.get("nodes")
        raw_edges = payload.get("edges")
        if raw_edges is None:
            raw_edges = payload.get("links")

        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise ValueError("Structured graph JSON must contain a non-empty 'nodes' array")
        if not isinstance(raw_edges, list):
            raise ValueError("Structured graph JSON must contain an 'edges' or 'links' array")

        normalized_nodes: List[Dict[str, Any]] = []
        node_ids: set[str] = set()
        name_to_uuid: Dict[str, str] = {}

        for idx, raw_node in enumerate(raw_nodes):
            if not isinstance(raw_node, dict):
                raise ValueError(f"Node at index {idx} must be an object")

            name = str(raw_node.get("name") or raw_node.get("id") or "").strip()
            if not name:
                raise ValueError(f"Node at index {idx} is missing required field 'name'")

            node_uuid = str(raw_node.get("uuid") or raw_node.get("id") or uuid.uuid4())
            if node_uuid in node_ids:
                raise ValueError(f"Duplicate node uuid detected: {node_uuid}")
            node_ids.add(node_uuid)

            labels = cls._normalize_labels(raw_node)
            name_key = name.lower()
            if name_key in name_to_uuid and name_to_uuid[name_key] != node_uuid:
                raise ValueError(
                    f"Duplicate node name '{name}' is ambiguous for name-based edge resolution"
                )
            name_to_uuid[name_key] = node_uuid

            normalized_nodes.append(
                {
                    "uuid": node_uuid,
                    "name": name,
                    "labels": labels,
                    "summary": str(raw_node.get("summary") or "").strip(),
                    "attributes": cls._normalize_attributes(
                        raw_node.get("attributes"),
                        {
                            key: value
                            for key, value in raw_node.items()
                            if key not in {"uuid", "id", "name", "labels", "summary", "attributes", "created_at", "entity_type", "type"}
                        },
                    ),
                    "created_at": cls._normalize_optional_str(raw_node.get("created_at")),
                }
            )

        normalized_edges: List[Dict[str, Any]] = []
        for idx, raw_edge in enumerate(raw_edges):
            if not isinstance(raw_edge, dict):
                raise ValueError(f"Edge at index {idx} must be an object")

            source_uuid = cls._resolve_endpoint_uuid(
                raw_edge,
                node_ids=node_ids,
                name_to_uuid=name_to_uuid,
                endpoint="source",
            )
            target_uuid = cls._resolve_endpoint_uuid(
                raw_edge,
                node_ids=node_ids,
                name_to_uuid=name_to_uuid,
                endpoint="target",
            )
            if not source_uuid or not target_uuid:
                raise ValueError(f"Edge at index {idx} has unresolvable endpoints")

            edge_name = str(
                raw_edge.get("name")
                or raw_edge.get("fact_type")
                or raw_edge.get("relation_type")
                or raw_edge.get("type")
                or "RELATED_TO"
            ).strip() or "RELATED_TO"

            normalized_edges.append(
                {
                    "uuid": str(raw_edge.get("uuid") or uuid.uuid4()),
                    "name": edge_name,
                    "fact": str(raw_edge.get("fact") or "").strip(),
                    "source_node_uuid": source_uuid,
                    "target_node_uuid": target_uuid,
                    "attributes": cls._normalize_attributes(
                        raw_edge.get("attributes"),
                        {
                            key: value
                            for key, value in raw_edge.items()
                            if key not in {
                                "uuid", "name", "fact", "fact_type", "relation_type",
                                "source", "target", "source_uuid", "target_uuid",
                                "source_node_uuid", "target_node_uuid",
                                "source_name", "target_name", "source_node_name", "target_node_name",
                                "attributes", "created_at", "valid_at", "invalid_at", "expired_at",
                            }
                        },
                    ),
                    "created_at": cls._normalize_optional_str(raw_edge.get("created_at")),
                    "valid_at": cls._normalize_optional_str(raw_edge.get("valid_at")),
                    "invalid_at": cls._normalize_optional_str(raw_edge.get("invalid_at")),
                    "expired_at": cls._normalize_optional_str(raw_edge.get("expired_at")),
                }
            )

        ontology = cls._normalize_or_derive_ontology(
            payload.get("ontology"),
            normalized_nodes,
            normalized_edges,
        )

        graph_meta = payload.get("graph")
        graph_meta_name = graph_meta.get("name", "") if isinstance(graph_meta, dict) else ""
        graph_name = str(
            payload.get("graph_name")
            or payload.get("name")
            or graph_meta_name
            or ""
        ).strip()

        return {
            "graph_name": graph_name,
            "ontology": ontology,
            "nodes": normalized_nodes,
            "edges": normalized_edges,
        }

    @staticmethod
    def _normalize_labels(node: Dict[str, Any]) -> List[str]:
        labels = node.get("labels")
        if isinstance(labels, str):
            labels = [labels]
        elif not isinstance(labels, list):
            entity_type = str(node.get("entity_type") or node.get("type") or "Entity").strip()
            labels = [entity_type] if entity_type else ["Entity"]

        normalized: List[str] = []
        for label in labels:
            label_str = str(label).strip()
            if label_str and label_str not in normalized:
                normalized.append(label_str)

        if not normalized:
            normalized.append("Entity")

        if "Entity" not in normalized:
            normalized.insert(0, "Entity")

        return normalized

    @staticmethod
    def _normalize_attributes(value: Any, extras: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        attributes = value if isinstance(value, dict) else {}
        merged = dict(attributes)
        if isinstance(extras, dict):
            for key, extra_value in extras.items():
                if key not in merged:
                    merged[key] = extra_value
        return merged

    @staticmethod
    def _normalize_optional_str(value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @classmethod
    def _resolve_endpoint_uuid(
        cls,
        edge: Dict[str, Any],
        node_ids: set[str],
        name_to_uuid: Dict[str, str],
        endpoint: str,
    ) -> Optional[str]:
        uuid_keys = [
            f"{endpoint}_node_uuid",
            f"{endpoint}_uuid",
        ]
        name_keys = [
            f"{endpoint}_name",
            f"{endpoint}_node_name",
        ]

        if endpoint not in uuid_keys:
            uuid_keys.append(endpoint)
        if endpoint not in name_keys:
            name_keys.append(endpoint)

        for key in uuid_keys:
            value = edge.get(key)
            if value is None:
                continue
            value_str = str(value).strip()
            if value_str in node_ids:
                return value_str

        for key in name_keys:
            value = edge.get(key)
            if value is None:
                continue
            name = str(value).strip().lower()
            if name and name in name_to_uuid:
                return name_to_uuid[name]

        return None

    @classmethod
    def _normalize_or_derive_ontology(
        cls,
        ontology: Any,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not isinstance(ontology, dict):
            return cls._derive_ontology(nodes, edges)

        entity_types = cls._normalize_ontology_items(ontology.get("entity_types"))
        edge_types = cls._normalize_ontology_items(
            ontology.get("edge_types") or ontology.get("relation_types")
        )

        if entity_types and edge_types:
            return {
                "entity_types": entity_types,
                "edge_types": edge_types,
            }

        derived = cls._derive_ontology(nodes, edges)
        return {
            "entity_types": entity_types or derived["entity_types"],
            "edge_types": edge_types or derived["edge_types"],
        }

    @staticmethod
    def _normalize_ontology_items(items: Any) -> List[Dict[str, Any]]:
        if not isinstance(items, list):
            return []

        normalized: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            if isinstance(item, dict):
                name = str(item.get("name") or "").strip()
                if not name or name in seen:
                    continue
                seen.add(name)
                normalized.append(
                    {
                        "name": name,
                        "description": str(item.get("description") or "").strip(),
                    }
                )
            else:
                name = str(item).strip()
                if not name or name in seen:
                    continue
                seen.add(name)
                normalized.append({"name": name, "description": ""})
        return normalized

    @classmethod
    def _derive_ontology(
        cls,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        entity_types = []
        seen_entities: set[str] = set()
        for node in nodes:
            label = next((label for label in node["labels"] if label != "Entity"), "Entity")
            if label in seen_entities:
                continue
            seen_entities.add(label)
            entity_types.append({"name": label, "description": ""})

        edge_types = []
        seen_edges: set[str] = set()
        for edge in edges:
            edge_name = edge["name"]
            if edge_name in seen_edges:
                continue
            seen_edges.add(edge_name)
            edge_types.append({"name": edge_name, "description": ""})

        return {
            "entity_types": entity_types,
            "edge_types": edge_types,
        }
