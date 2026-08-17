"""Builds, persists, and queries a FAISS index over API summaries.

Pipeline position::

    summarizer -> embed each FunctionSummary.summary -> [FaissIndexBuilder] -> retrieval

Design notes:
    * Vectors are L2-normalized (by the embedding backend) and stored
      in a ``faiss.IndexFlatIP`` (inner product), which is exactly
      cosine similarity for unit-norm vectors. Flat/exact search is
      used deliberately over an approximate index (HNSW/IVF): repo
      API counts are small enough (thousands, not millions) that exact
      search is fast and removes a whole class of recall bugs from an
      approximate index for a research pipeline.
    * Metadata (qualified_name, kind, file_path, summary text) is kept
      in a parallel Python list, saved as JSON alongside the FAISS
      binary index file, since FAISS itself only stores vectors + an
      integer row id.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence, Union

import numpy as np

from contextcoder.summarizer.models import FunctionSummary

from .backends import EmbeddingBackend
from .config import EmbeddingConfig

logger = logging.getLogger(__name__)

_INDEX_FILENAME = "index.faiss"
_METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class SearchResult:
    """One retrieved hit from a FAISS query.

    Attributes:
        qualified_name: Dotted path of the matched function/class.
        kind: ``"function"`` or ``"class"``.
        file_path: Source file, relative to the repo root.
        summary: The summary text that was embedded and matched.
        score: Cosine similarity in ``[-1, 1]`` (higher = more similar).
    """

    qualified_name: str
    kind: str
    file_path: str
    summary: str
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


class FaissIndexBuilder:
    """Embeds ``FunctionSummary`` records and builds a searchable FAISS index.

    Example:
        >>> builder = FaissIndexBuilder(OfflineHashingBackend(dim=256), EmbeddingConfig(embedding_dim=256))
        >>> builder.build(summaries)
        >>> builder.save("data/index")
        >>> hits = builder.search("parse a URL into components", top_k=5)
    """

    def __init__(self, backend: EmbeddingBackend, config: EmbeddingConfig) -> None:
        """Initialize the builder.

        Args:
            backend: Any object satisfying ``EmbeddingBackend``.
            config: Embedding options; ``config.embedding_dim`` must
                match ``backend.dim`` or ``build()`` raises.

        Raises:
            ValueError: If ``config.embedding_dim`` != ``backend.dim``.
        """
        if config.embedding_dim != backend.dim:
            raise ValueError(
                f"EmbeddingConfig.embedding_dim ({config.embedding_dim}) does not "
                f"match backend dimensionality ({backend.dim}) for backend "
                f"'{backend.name}'. Set embedding_dim={backend.dim}."
            )
        self.backend = backend
        self.config = config
        self._index = None  # type: ignore[assignment]
        self._metadata: List[SearchResult] = []

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, summaries: Sequence[FunctionSummary]) -> None:
        """Embed every summary and build the FAISS index in memory.

        Args:
            summaries: Output of
                ``FunctionSummarizer.summarize_parsed_files(...)``.

        Raises:
            ValueError: If ``summaries`` is empty.
        """
        import faiss

        if not summaries:
            raise ValueError("Cannot build an index from an empty summaries list.")

        texts = [s.summary for s in summaries]
        vectors = np.zeros((0, self.config.embedding_dim), dtype=np.float32)
        chunks = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            embedded = self.backend.embed(batch)
            self._validate_vectors(embedded, expected_rows=len(batch))
            chunks.append(embedded)
        vectors = np.concatenate(chunks, axis=0) if chunks else vectors

        index = faiss.IndexFlatIP(self.config.embedding_dim)
        index.add(vectors)
        self._index = index
        self._metadata = [
            SearchResult(
                qualified_name=s.qualified_name,
                kind=s.kind,
                file_path=s.file_path,
                summary=s.summary,
                score=0.0,
            )
            for s in summaries
        ]
        logger.info(
            "Built FAISS index: %d vectors, dim=%d, backend=%s",
            index.ntotal,
            self.config.embedding_dim,
            self.backend.name,
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Embed ``query`` and return the top-k most similar summaries.

        Args:
            query: Natural-language description of a desired API
                (e.g. an API-need prediction from the ``planner`` stage).
            top_k: Maximum number of results to return.

        Returns:
            Up to ``top_k`` ``SearchResult`` objects, ordered by
            descending cosine similarity.

        Raises:
            RuntimeError: If ``build()`` or ``load()`` has not been
                called yet.
        """
        if self._index is None:
            raise RuntimeError("Index is empty. Call build() or load() first.")

        prefixed = f"{self.config.query_prefix}{query}"
        query_vec = self.backend.embed([prefixed])
        self._validate_vectors(query_vec, expected_rows=1)

        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, k)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            base = self._metadata[idx]
            results.append(
                SearchResult(
                    qualified_name=base.qualified_name,
                    kind=base.kind,
                    file_path=base.file_path,
                    summary=base.summary,
                    score=float(score),
                )
            )
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, dir_path: Union[str, Path]) -> None:
        """Persist the FAISS index and metadata sidecar to disk.

        Args:
            dir_path: Destination directory (created if missing).

        Raises:
            RuntimeError: If no index has been built yet.
        """
        import faiss

        if self._index is None:
            raise RuntimeError("Nothing to save; call build() first.")

        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(dir_path / _INDEX_FILENAME))
        metadata_payload = {
            "embedding_dim": self.config.embedding_dim,
            "backend_name": self.backend.name,
            "entries": [m.to_dict() for m in self._metadata],
        }
        (dir_path / _METADATA_FILENAME).write_text(
            json.dumps(metadata_payload, indent=2), encoding="utf-8"
        )
        logger.info("Saved FAISS index (%d vectors) to %s", self._index.ntotal, dir_path)

    def load(self, dir_path: Union[str, Path]) -> None:
        """Load a previously saved FAISS index and metadata into this builder.

        Args:
            dir_path: Directory previously written by ``save()``.

        Raises:
            FileNotFoundError: If the expected index/metadata files
                are missing.
            ValueError: If the saved index dimensionality does not
                match ``self.config.embedding_dim``.
        """
        import faiss

        dir_path = Path(dir_path)
        index_path = dir_path / _INDEX_FILENAME
        metadata_path = dir_path / _METADATA_FILENAME
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(f"No saved index found at {dir_path}")

        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if payload["embedding_dim"] != self.config.embedding_dim:
            raise ValueError(
                f"Saved index dim ({payload['embedding_dim']}) does not match "
                f"this builder's config.embedding_dim ({self.config.embedding_dim})."
            )

        self._index = faiss.read_index(str(index_path))
        self._metadata = [
            SearchResult(
                qualified_name=e["qualified_name"],
                kind=e["kind"],
                file_path=e["file_path"],
                summary=e["summary"],
                score=0.0,
            )
            for e in payload["entries"]
        ]
        logger.info("Loaded FAISS index (%d vectors) from %s", self._index.ntotal, dir_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_vectors(self, vectors: np.ndarray, expected_rows: int) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != self.config.embedding_dim:
            raise ValueError(
                f"Backend '{self.backend.name}' returned vectors of shape "
                f"{vectors.shape}, expected (*, {self.config.embedding_dim})."
            )
        if vectors.shape[0] != expected_rows:
            raise ValueError(
                f"Backend '{self.backend.name}' returned {vectors.shape[0]} vectors "
                f"for {expected_rows} input texts."
            )
