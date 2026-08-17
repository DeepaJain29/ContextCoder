"""Embedding + FAISS vector index construction stage.

Pipeline position::

    summarizer -> [embeddings] -> retrieval

Public API:
    EmbeddingBackend           -- protocol any embedding model must implement
    OfflineHashingBackend       -- free, offline, deterministic fallback backend
    SentenceTransformerBackend  -- real backend (default: BAAI/bge-large-en-v1.5)
    FaissIndexBuilder            -- builds/saves/loads/searches a FAISS index
    EmbeddingConfig              -- configuration (model, batch size, device)
"""

from .backends import EmbeddingBackend, OfflineHashingBackend, SentenceTransformerBackend
from .config import EmbeddingConfig, load_embedding_config
from .index_builder import FaissIndexBuilder, SearchResult

__all__ = [
    "EmbeddingBackend",
    "OfflineHashingBackend",
    "SentenceTransformerBackend",
    "EmbeddingConfig",
    "load_embedding_config",
    "FaissIndexBuilder",
    "SearchResult",
]
