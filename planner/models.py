"""Typed input/output records for the planning stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class TargetTask:
    """A single code-generation task to plan for.

    Attributes:
        task_id: Caller-assigned identifier for this task (e.g. a
            benchmark item id, or a qualified function name).
        prompt: The target function's signature/docstring/stub — what
            the user wants implemented. This mirrors the ``prompt``
            field of CoderEval/RepoExec-style benchmark inputs.
        current_file: Surrounding file context (imports, other
            functions already in the file above the target). Optional
            but improves plan relevance when available.
        metadata: Opaque pass-through data (ground truth, benchmark
            fields, etc.) the caller may want preserved alongside
            results; unused by the planner itself.
    """

    task_id: str
    prompt: str
    current_file: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlanningResult:
    """Output of planning a single ``TargetTask``.

    Attributes:
        task_id: Matches the input ``TargetTask.task_id``.
        implementation_plan: Free-text description of the likely
            implementation steps for the target function.
        predicted_apis: Short natural-language descriptions of helper
            APIs the plan implies are needed (e.g. "a function that
            validates an email address"). These strings are the
            *queries* fed into the ``retrieval`` stage's FAISS search.
        backend_name: Name of the backend that produced this result,
            kept for provenance/debugging.
    """

    task_id: str
    implementation_plan: str
    predicted_apis: List[str]
    backend_name: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "PlanningResult":
        return PlanningResult(
            task_id=d["task_id"],
            implementation_plan=d["implementation_plan"],
            predicted_apis=list(d["predicted_apis"]),
            backend_name=d.get("backend_name", "unknown"),
        )
