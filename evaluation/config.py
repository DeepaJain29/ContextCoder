"""Configuration for the evaluation stage."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Options controlling metric computation.

    Attributes:
        k_values: Which Pass@k values to compute (e.g. ``[1, 3, 5]``).
            Any k greater than the number of candidates available for
            a task is silently skipped for that task.
        execution_timeout_seconds: Wall-clock timeout per candidate
            when executing it against test cases. Guards against
            generated code that hangs (infinite loops, blocking I/O).
    """

    k_values: List[int] = field(default_factory=lambda: [1, 3, 5])
    execution_timeout_seconds: float = 5.0


def load_evaluation_config(path: Union[str, Path]) -> EvaluationConfig:
    """Load an ``EvaluationConfig`` from a YAML file.

    Args:
        path: Path to a YAML config file. Missing keys fall back to
            ``EvaluationConfig`` defaults.

    Returns:
        A populated ``EvaluationConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If PyYAML is not installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation config not found: {path}")

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "PyYAML is required to load config files. Install with "
            "`pip install pyyaml`."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("evaluation", raw)
    logger.debug("Loaded evaluation config from %s: %s", path, section)
    defaults = EvaluationConfig()
    return EvaluationConfig(
        k_values=section.get("k_values", defaults.k_values),
        execution_timeout_seconds=section.get(
            "execution_timeout_seconds", defaults.execution_timeout_seconds
        ),
    )
