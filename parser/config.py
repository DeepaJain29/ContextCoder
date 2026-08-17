"""Configuration for the repository parsing stage.

Configuration can be constructed directly in Python or loaded from a
YAML file (see ``configs/parser_config.yaml`` for the canonical
example shipped with this project).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

logger = logging.getLogger(__name__)

_DEFAULT_EXCLUDE_DIRS = (
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".mypy_cache",
    ".pytest_cache",
    "site-packages",
)


@dataclass
class ParserConfig:
    """Options controlling how a repository is walked and parsed.

    Attributes:
        include_extensions: File suffixes to parse (only ``.py`` is
            supported by the current AST backend).
        exclude_dirs: Directory names to skip entirely while walking
            the repository tree (matched against each path component).
        max_file_size_bytes: Files larger than this are skipped and
            recorded with a ``parse_error`` rather than read into
            memory; guards against accidentally parsing huge generated
            files or data dumps.
        include_private: Whether to include functions/methods whose
            name starts with a single underscore. Dunder methods
            (``__init__`` etc.) are always included since they carry
            API-relevant signatures.
        min_docstring_len_for_summary: Functions with a docstring
            shorter than this are still summarized by the LLM stage
            (kept here for downstream consumption/filtering decisions),
            not enforced by the parser itself.
    """

    include_extensions: List[str] = field(default_factory=lambda: [".py"])
    exclude_dirs: List[str] = field(default_factory=lambda: list(_DEFAULT_EXCLUDE_DIRS))
    max_file_size_bytes: int = 1_000_000
    include_private: bool = True
    min_docstring_len_for_summary: int = 0

    def should_skip_dir(self, dir_name: str) -> bool:
        """Return True if a directory (by name) should not be walked."""
        return dir_name in self.exclude_dirs


def load_parser_config(path: Union[str, Path]) -> ParserConfig:
    """Load a ``ParserConfig`` from a YAML file.

    Args:
        path: Path to a YAML config file. Missing keys fall back to
            ``ParserConfig`` defaults.

    Returns:
        A populated ``ParserConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If PyYAML is not installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parser config not found: {path}")

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "PyYAML is required to load config files. Install with "
            "`pip install pyyaml`."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("parser", raw)
    logger.debug("Loaded parser config from %s: %s", path, section)
    return ParserConfig(
        include_extensions=section.get("include_extensions", [".py"]),
        exclude_dirs=section.get("exclude_dirs", list(_DEFAULT_EXCLUDE_DIRS)),
        max_file_size_bytes=section.get("max_file_size_bytes", 1_000_000),
        include_private=section.get("include_private", True),
        min_docstring_len_for_summary=section.get(
            "min_docstring_len_for_summary", 0
        ),
    )
