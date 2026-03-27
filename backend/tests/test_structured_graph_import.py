from __future__ import annotations

from pathlib import Path

import pytest

from app.storage.kuzu_storage import KuzuStorage
from app.utils.graph_import_parser import GraphImportParser


class _StubEmbeddingService:
    def embed(self, text: str):
        return [1.0, 0.0]

    def embed_batch(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _StubNERExtractor:
    def extract(self, text: str, ontology):
        return {"entities": [], "relations": []}


def _create_storage(db_path: Path) -> KuzuStorage:
    return KuzuStorage(
        db_path=str(db_path),
        embedding_service=_StubEmbeddingService(),
        ner_extractor=_StubNERExtractor(),
    )


def test_graph_import_parser_derives_ontology_and_resolves_names():
    payload = {
        "graph_name": "Imported Graph",
        "nodes": [
            {"name": "Alice", "labels": ["Person"], "summary": "Lead analyst"},
            {"name": "Acme", "labels": ["Company"]},
        ],
        "edges": [
            {
                "source_name": "Alice",
                "target_name": "Acme",
                "fact_type": "WORKS_AT",
                "fact": "Alice works at Acme.",
            }
        ],
    }

    normalized = GraphImportParser.normalize_payload(payload)
    assert normalized["graph_name"] == "Imported Graph"
    assert len(normalized["nodes"]) == 2
    assert len(normalized["edges"]) == 1
    assert normalized["edges"][0]["name"] == "WORKS_AT"
    assert normalized["edges"][0]["source_node_uuid"]
    assert normalized["edges"][0]["target_node_uuid"]
    assert {item["name"] for item in normalized["ontology"]["entity_types"]} == {"Person", "Company"}
    assert {item["name"] for item in normalized["ontology"]["edge_types"]} == {"WORKS_AT"}


def test_graph_import_parser_accepts_graph_data_roundtrip_shape():
    payload = {
        "graph_id": "ignored",
        "node_count": 2,
        "edge_count": 1,
        "nodes": [
            {"uuid": "n1", "name": "Alpha", "labels": ["Entity", "Org"], "summary": "Alpha summary"},
            {"uuid": "n2", "name": "Beta", "labels": ["Entity", "Topic"], "summary": "Beta summary"},
        ],
        "edges": [
            {
                "uuid": "e1",
                "fact_type": "MENTIONS",
                "source_node_uuid": "n1",
                "target_node_uuid": "n2",
                "fact": "Alpha mentions Beta.",
                "source_node_name": "Alpha",
                "target_node_name": "Beta",
                "episodes": [],
            }
        ],
    }

    normalized = GraphImportParser.normalize_payload(payload)
    assert normalized["edges"][0]["uuid"] == "e1"
    assert normalized["edges"][0]["name"] == "MENTIONS"
    assert normalized["ontology"]["entity_types"]
    assert normalized["ontology"]["edge_types"]


def test_graph_import_parser_accepts_networkx_node_link_shape():
    payload = {
        "directed": True,
        "multigraph": False,
        "graph": {"name": "NetworkX Import"},
        "nodes": [
            {"id": "alice", "type": "Person", "summary": "Lead analyst"},
            {"id": "acme", "type": "Company", "industry": "Manufacturing"},
        ],
        "links": [
            {
                "source": "alice",
                "target": "acme",
                "type": "WORKS_AT",
                "fact": "Alice works at Acme.",
                "weight": 0.9,
            }
        ],
    }

    normalized = GraphImportParser.normalize_payload(payload)
    assert normalized["graph_name"] == "NetworkX Import"
    assert normalized["nodes"][0]["uuid"] == "alice"
    assert normalized["nodes"][1]["attributes"]["industry"] == "Manufacturing"
    assert normalized["edges"][0]["source_node_uuid"] == "alice"
    assert normalized["edges"][0]["target_node_uuid"] == "acme"
    assert normalized["edges"][0]["attributes"]["weight"] == 0.9
    assert normalized["edges"][0]["name"] == "WORKS_AT"


def test_graph_import_parser_rejects_unresolvable_edge():
    payload = {
        "nodes": [{"name": "Alice"}],
        "edges": [{"source_name": "Alice", "target_name": "Missing"}],
    }

    with pytest.raises(ValueError, match="unresolvable endpoints"):
        GraphImportParser.normalize_payload(payload)


def test_kuzu_import_graph_data_round_trip_and_search(tmp_path):
    storage = _create_storage(tmp_path / "structured_import.kuzu")
    graph_id = storage.create_graph("Structured Import")

    payload = GraphImportParser.normalize_payload(
        {
            "ontology": {
                "entity_types": [{"name": "Person"}, {"name": "Company"}],
                "edge_types": [{"name": "WORKS_AT"}],
            },
            "nodes": [
                {"name": "Alice", "labels": ["Person"], "summary": "Lead analyst"},
                {"name": "Acme", "labels": ["Company"], "summary": "Manufacturing firm"},
            ],
            "edges": [
                {
                    "source_name": "Alice",
                    "target_name": "Acme",
                    "name": "WORKS_AT",
                    "fact": "Alice works at Acme.",
                }
            ],
        }
    )

    storage.set_ontology(graph_id, payload["ontology"])
    import_result = storage.import_graph_data(graph_id, payload)
    assert import_result == {"node_count": 2, "edge_count": 1}

    graph_data = storage.get_graph_data(graph_id)
    assert graph_data["node_count"] == 2
    assert graph_data["edge_count"] == 1

    search_result = storage.search(graph_id=graph_id, query="works at acme", scope="edges")
    assert search_result["edges"]
    assert "Acme" in search_result["edges"][0]["fact"]
