"""Typed input/output records for the evaluation stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class TestCase:
    """A benchmark test case used to check a generated candidate's correctness.

    Attributes:
        task_id: Matches the originating ``GenerationResult.task_id``.
        test_code: Python source containing ``assert`` statements (or
            more elaborate checks) that reference the target function
            by name. Executed *after* the candidate code in the same
            namespace, mirroring HumanEval/CoderEval-style harnesses.
        entry_point: Name of the function the candidate is expected to
            define (informational; the test_code is responsible for
            actually calling it).
    """

    __test__ = False  # tell pytest this is not a test class to collect

    task_id: str
    test_code: str
    entry_point: str = ""


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregate metrics for one task.

    Attributes:
        task_id: Matches the originating task.
        num_candidates: Number of candidates evaluated (``n`` in Pass@k).
        num_correct: Number of candidates that passed all test cases (``c``).
        pass_at_k: Mapping of k -> Pass@k score, for each k in
            ``EvaluationConfig.k_values`` that is <= ``num_candidates``.
        api_precision: Precision of retrieved APIs vs. ground truth, or
            ``None`` if no ground truth was supplied.
        api_recall: Recall of retrieved APIs vs. ground truth, or
            ``None`` if no ground truth was supplied.
        token_usage: Approximate total token count for the task's
            prompt + candidates, or ``None`` if not measured.
        latency_seconds: Wall-clock time for the task's generation
            call, or ``None`` if not measured.
    """

    task_id: str
    num_candidates: int
    num_correct: int
    pass_at_k: Dict[int, float] = field(default_factory=dict)
    api_precision: Optional[float] = None
    api_recall: Optional[float] = None
    token_usage: Optional[int] = None
    latency_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["pass_at_k"] = {str(k): v for k, v in self.pass_at_k.items()}
        return d
