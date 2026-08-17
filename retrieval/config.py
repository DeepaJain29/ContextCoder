"""Configuration for the retrieval stage."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    """Options controlling aggregation across a task's predicted API-need queries.

    Attributes:
        top_k_per_query: How many FAISS hits to pull per individual
            predicted-API query string.
        max_total_results: Cap on the final deduplicated result list
            per task, after merging hits across all queries.
        exclude_target: If True, drop a hit whose ``qualified_name``
            equals the target function's own qualified name (mirrors
            AllianceCoder's "exclude same function name as target when
            available" — a function should not retrieve itself as a
            dependency).
        score_threshold: Hits scoring below this cosine similarity are
            dropped entirely, regardless of rank. ``None`` disables
            thresholding.
    """

    top_k_per_query: int = 5
    max_total_results: int = 8
    exclude_target: bool = True
    score_threshold: Optional[float] = None


def load_retrieval_config(path: Union[str, Path]) -> RetrievalConfig:
    """Load a ``RetrievalConfig`` from a YAML file.

    Args:
        path: Path to a YAML config file. Missing keys fall back to
            ``RetrievalConfig`` defaults.

    Returns:
        A populated ``RetrievalConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If PyYAML is not installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Retrieval config not found: {path}")

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "PyYAML is required to load config files. Install with "
            "`pip install pyyaml`."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("retrieval", raw)
    logger.debug("Loaded retrieval config from %s: %s", path, section)
    defaults = RetrievalConfig()
    return RetrievalConfig(
        top_k_per_query=section.get("top_k_per_query", defaults.top_k_per_query),
        max_total_results=section.get("max_total_results", defaults.max_total_results),
        exclude_target=section.get("exclude_target", defaults.exclude_target),
        score_threshold=section.get("score_threshold", defaults.score_threshold),
    )
