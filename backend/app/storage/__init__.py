"""
MiroFish-Offline Storage Layer

Local graph storage replacing Zep Cloud:
- Kuzu for embedded graph persistence
- Ollama for embeddings (nomic-embed-text)
- LLM-based NER/RE extraction
- Hybrid search (vector + keyword)
"""

from .graph_storage import GraphStorage
from .kuzu_storage import KuzuStorage
from .embedding_service import EmbeddingService, EmbeddingError
from .ner_extractor import NERExtractor

# Backward-compatible alias for older imports.
Neo4jStorage = KuzuStorage

__all__ = [
    "GraphStorage",
    "KuzuStorage",
    "Neo4jStorage",
    "EmbeddingService",
    "EmbeddingError",
    "NERExtractor",
]
