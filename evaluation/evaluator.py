"""Orchestrates scoring of generated candidates against benchmark data.

Pipeline position::

    generator (GenerationResult) -> [Evaluator] -> EvaluationResult
"""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional, Sequence

from contextcoder.generator.models import GenerationResult

from .config import EvaluationConfig
from .execution import CodeExecutor
from .metrics import api_precision_recall, pass_at_k
from .models import EvaluationResult, TestCase

logger = logging.getLogger(__name__)


class Evaluator:
    """Scores one or more tasks' generated candidates.

    Example:
        >>> evaluator = Evaluator(EvaluationConfig())
        >>> result = evaluator.evaluate_task(generation_result, test_case)
        >>> result.pass_at_k
        {1: 0.0, 3: 0.0, 5: 0.2}
    """

    def __init__(self, config: Optional[EvaluationConfig] = None) -> None:
        """Initialize the evaluator.

        Args:
            config: Evaluation options. Defaults to
                ``EvaluationConfig()`` if not provided.
        """
        self.config = config or EvaluationConfig()
        self.executor = CodeExecutor(timeout_seconds=self.config.execution_timeout_seconds)

    def evaluate_task(
        self,
        generation_result: GenerationResult,
        test_case: Optional[TestCase] = None,
        retrieved_apis: Optional[Iterable[str]] = None,
        ground_truth_apis: Optional[Iterable[str]] = None,
        token_usage: Optional[int] = None,
        latency_seconds: Optional[float] = None,
    ) -> EvaluationResult:
        """Score one task's generated candidates.

        Args:
            generation_result: Output of ``CodeGenerator.generate(...)``.
            test_case: If given, every candidate is executed against
                it via ``CodeExecutor``; Pass@k is computed from the
                pass/fail count. If omitted, ``num_correct`` is 0 and
                ``pass_at_k`` is empty (no correctness signal available).
            retrieved_apis: Qualified names actually retrieved for
                this task (for API precision/recall). Omit to skip.
            ground_truth_apis: Qualified names the task actually
                depends on (for API precision/recall). Omit to skip.
            token_usage: Pre-computed token count to attach, if available.
            latency_seconds: Pre-computed latency to attach, if available.

        Returns:
            A populated ``EvaluationResult``.
        """
        n = len(generation_result.candidates)
        c = 0
        if test_case is not None:
            for candidate in generation_result.candidates:
                if self.executor.run(candidate.code, test_case.test_code):
                    c += 1

        scores = {}
        if test_case is not None:
            for k in self.config.k_values:
                if k <= n:
                    scores[k] = pass_at_k(n, c, k)

        precision = recall = None
        if retrieved_apis is not None and ground_truth_apis is not None:
            precision, recall = api_precision_recall(retrieved_apis, ground_truth_apis)

        return EvaluationResult(
            task_id=generation_result.task_id,
            num_candidates=n,
            num_correct=c,
            pass_at_k=scores,
            api_precision=precision,
            api_recall=recall,
            token_usage=token_usage,
            latency_seconds=latency_seconds,
        )

    def evaluate_batch(
        self,
        generation_results: Sequence[GenerationResult],
        test_cases_by_task_id: Optional[dict] = None,
        retrieved_apis_by_task_id: Optional[dict] = None,
        ground_truth_apis_by_task_id: Optional[dict] = None,
    ) -> List[EvaluationResult]:
        """Score a batch of tasks.

        Args:
            generation_results: One ``GenerationResult`` per task.
            test_cases_by_task_id: ``{task_id: TestCase}``; tasks
                missing an entry get no correctness scoring.
            retrieved_apis_by_task_id: ``{task_id: Iterable[str]}``.
            ground_truth_apis_by_task_id: ``{task_id: Iterable[str]}``.

        Returns:
            One ``EvaluationResult`` per input task, in order.
        """
        test_cases_by_task_id = test_cases_by_task_id or {}
        retrieved_apis_by_task_id = retrieved_apis_by_task_id or {}
        ground_truth_apis_by_task_id = ground_truth_apis_by_task_id or {}

        return [
            self.evaluate_task(
                gr,
                test_case=test_cases_by_task_id.get(gr.task_id),
                retrieved_apis=retrieved_apis_by_task_id.get(gr.task_id),
                ground_truth_apis=ground_truth_apis_by_task_id.get(gr.task_id),
            )
            for gr in generation_results
        ]

    @staticmethod
    def aggregate_pass_at_k(results: Sequence[EvaluationResult]) -> dict:
        """Average Pass@k across tasks, per k (only over tasks that have that k).

        Args:
            results: Per-task evaluation results.

        Returns:
            ``{k: mean_pass_at_k}`` for every k present in at least one result.
        """
        totals: dict = {}
        counts: dict = {}
        for r in results:
            for k, v in r.pass_at_k.items():
                totals[k] = totals.get(k, 0.0) + v
                counts[k] = counts.get(k, 0) + 1
        return {k: totals[k] / counts[k] for k in totals}
