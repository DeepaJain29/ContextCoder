"""Configuration for the embedding + FAISS index stage."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Options controlling embedding computation and index construction.

    Attributes:
        model_name: SentenceTransformers/HF model id used by
            ``SentenceTransformerBackend``. Defaults to BGE-large,
            chosen for strong retrieval performance on short technical
            text (API summaries) at a manageable model size.
        embedding_dim: Expected output dimensionality. BGE-large-en-v1.5
            produces 1024-dim vectors; must match the backend actually
            used or ``FaissIndexBuilder`` will raise on the first batch.
        batch_size: Number of summaries embedded per backend call.
        device: ``"cuda"``, ``"cpu"``, or ``"auto"``.
        normalize: If True, L2-normalize embeddings so that FAISS
            inner-product search is equivalent to cosine similarity.
        query_prefix: Optional prefix prepended to *query* text only
            (not to indexed documents) — BGE models are trained with
            an instruction prefix for queries ("Represent this
            sentence for searching relevant passages: ") which
            measurably improves retrieval quality.
    """

    model_name: str = "BAAI/bge-large-en-v1.5"
    embedding_dim: int = 1024
    batch_size: int = 32
    device: str = "auto"
    normalize: bool = True
    query_prefix: str = "Represent this sentence for searching relevant passages: "


def load_embedding_config(path: Union[str, Path]) -> EmbeddingConfig:
    """Load an ``EmbeddingConfig`` from a YAML file.

    Args:
        path: Path to a YAML config file. Missing keys fall back to
            ``EmbeddingConfig`` defaults.

    Returns:
        A populated ``EmbeddingConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If PyYAML is not installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding config not found: {path}")

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "PyYAML is required to load config files. Install with "
            "`pip install pyyaml`."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("embeddings", raw)
    logger.debug("Loaded embedding config from %s: %s", path, section)
    defaults = EmbeddingConfig()
    return EmbeddingConfig(
        model_name=section.get("model_name", defaults.model_name),
        embedding_dim=section.get("embedding_dim", defaults.embedding_dim),
        batch_size=section.get("batch_size", defaults.batch_size),
        device=section.get("device", defaults.device),
        normalize=section.get("normalize", defaults.normalize),
        query_prefix=section.get("query_prefix", defaults.query_prefix),
    )
