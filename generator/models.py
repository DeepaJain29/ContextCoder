"""Typed output records for the final code generation stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class GenerationCandidate:
    """One sampled candidate completion for a task.

    Attributes:
        code: The generated code text.
        candidate_index: Position among the ``num_candidates`` samples
            drawn for this task (0-indexed).
    """

    code: str
    candidate_index: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    """All candidates generated for one task.

    Attributes:
        task_id: Matches the originating ``TargetTask.task_id``.
        prompt: The final assembled prompt sent to the backend (kept
            for debugging/reproducibility/token-usage analysis).
        candidates: Sampled completions, ``len == num_candidates``
            (unless the backend produced fewer).
        backend_name: Name of the backend that produced these candidates.
    """

    task_id: str
    prompt: str
    candidates: List[GenerationCandidate] = field(default_factory=list)
    backend_name: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "candidates": [c.to_dict() for c in self.candidates],
            "backend_name": self.backend_name,
        }
