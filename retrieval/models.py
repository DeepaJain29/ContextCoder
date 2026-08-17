"""Typed output records for the retrieval stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class RetrievedFunction:
    """One retained retrieval hit for a task.

    Attributes:
        qualified_name: Dotted path of the matched function/class.
        kind: ``"function"`` or ``"class"``.
        file_path: Source file, relative to the repo root.
        summary: The summary text that was matched.
        score: Best cosine similarity across all queries that matched it.
        matched_query: The predicted API-need string that produced the
            best-scoring hit (provenance for debugging/evaluation).
    """

    qualified_name: str
    kind: str
    file_path: str
    summary: str
    score: float
    matched_query: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalResult:
    """All retained hits for one task.

    Attributes:
        task_id: Matches the originating ``TargetTask.task_id`` /
            ``PlanningResult.task_id``.
        retrieved: Deduplicated, filtered, ranked hits.
    """

    task_id: str
    retrieved: List[RetrievedFunction] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"task_id": self.task_id, "retrieved": [r.to_dict() for r in self.retrieved]}
