"""Pluggable text-embedding backends for the embeddings stage.

Mirrors the design of ``contextcoder.summarizer.backends``: the rest
of this module talks to any backend through a small protocol so that
``FaissIndexBuilder`` is fully unit-testable without downloading a
~1.3GB BGE-large checkpoint.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import List, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Anything that can turn a batch of texts into vectors."""

    name: str
    dim: int

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of texts.

        Args:
            texts: Batch of input strings.

        Returns:
            A ``(len(texts), self.dim)`` float32 array.
        """
        ...


class OfflineHashingBackend:
    """Free, offline, deterministic backend using the hashing trick.

    Produces vectors by hashing word n-grams into fixed-size buckets
    (a simplified feature-hashing / "hashing vectorizer" scheme,
    signed to reduce collision bias) and L2-normalizing the result.

    This is **not** a semantically meaningful embedding — two
    sentences about the same concept phrased differently will *not*
    reliably land close together. Its only job is to let
    ``FaissIndexBuilder`` be tested deterministically and offline:
    identical or near-identical text must embed near-identically
    (which it does, since it's a deterministic function of tokens),
    which is sufficient to test index construction, save/load, and
    top-k ranking mechanics without needing real semantic quality.

    For real retrieval quality, use ``SentenceTransformerBackend``.
    """

    name = "OfflineHashingBackend"

    _TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = self._TOKEN_RE.findall(text.lower())
            for tok in tokens:
                digest = hashlib.md5(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[i, bucket] += sign
            norm = np.linalg.norm(vectors[i])
            if norm > 0:
                vectors[i] /= norm
        return vectors


class SentenceTransformerBackend:
    """``sentence-transformers``-backed backend (default model: BGE-large).

    Lazily imports ``sentence_transformers`` so this module has no
    hard dependency on it for users who only need
    ``OfflineHashingBackend`` for tests/dry-runs.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: str = "auto",
        normalize: bool = True,
        batch_size: int = 32,
    ) -> None:
        """Load the embedding model.

        Args:
            model_name: HuggingFace/SentenceTransformers model id.
            device: ``"cuda"``, ``"cpu"``, or ``"auto"``.
            normalize: Whether to L2-normalize output embeddings.
            batch_size: Batch size used internally by ``.encode()``.

        Raises:
            ImportError: If ``sentence-transformers`` is not installed.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerBackend requires `sentence-transformers`. "
                "Install with `pip install sentence-transformers`, or use "
                "OfflineHashingBackend for a dependency-free dry run."
            ) from exc

        import torch

        resolved_device = device
        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading embedding model %s on %s", model_name, resolved_device)
        self.model_name = model_name
        self.name = f"SentenceTransformerBackend:{model_name}"
        self.normalize = normalize
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=resolved_device)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of texts, returning a float32 array."""
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)
