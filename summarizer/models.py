"""Typed output records produced by the summarization stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class FunctionSummary:
    """A natural-language summary of one function/method or class.

    This is the unit of data the ``embeddings`` stage consumes next:
    each ``FunctionSummary.summary`` gets embedded and stored in FAISS,
    keyed by ``qualified_name``.

    Attributes:
        qualified_name: Dotted path matching
            :class:`contextcoder.parser.models.FunctionInfo.qualified_name`
            (or ``ClassInfo.qualified_name`` for class-level summaries).
        kind: Either ``"function"`` or ``"class"``.
        summary: The generated (or docstring-derived) natural-language
            description of what the entity does.
        source_hash: SHA-256 hex digest of the source text that was
            summarized. Used by :class:`~contextcoder.summarizer.summarizer.FunctionSummarizer`
            to detect when a cached summary is stale and must be
            regenerated.
        file_path: Path to the source file, relative to the repo root.
        backend_name: Name of the backend that produced this summary
            (e.g. ``"HFSummarizerBackend:SmolLM2-360M-Instruct"`` or
            ``"RuleBasedBackend"``), kept for provenance/debugging.
        from_cache: Whether this summary was served from the on-disk
            cache rather than freshly generated in the current run.
    """

    qualified_name: str
    kind: str
    summary: str
    source_hash: str
    file_path: str
    backend_name: str
    from_cache: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "FunctionSummary":
        return FunctionSummary(
            qualified_name=d["qualified_name"],
            kind=d["kind"],
            summary=d["summary"],
            source_hash=d["source_hash"],
            file_path=d["file_path"],
            backend_name=d.get("backend_name", "unknown"),
            from_cache=d.get("from_cache", False),
        )
