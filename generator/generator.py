"""Assembles the final generation prompt and samples candidate completions.

Pipeline position::

    retrieval (RetrievalResult) -> [CodeGenerator] -> ACR_result.json

This is the last stage of the ContextCoder pipeline. It combines:

    1. current-file context (from the target task)
    2. retrieved repository APIs (Module 5's ``RetrievalResult`` —
       rendered as ``qualified_name: summary`` lines, ranked by score)
    3. the implementation plan (Module 4, optional)
    4. the target function stub (the task prompt)

into one final prompt, then samples ``config.num_candidates``
completions from a ``GeneratorBackend``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Sequence, Union

from contextcoder.planner.models import TargetTask
from contextcoder.retrieval.models import RetrievalResult

from .backends import GeneratorBackend
from .config import GeneratorConfig
from .models import GenerationCandidate, GenerationResult

logger = logging.getLogger(__name__)


class CodeGenerator:
    """Builds final prompts and generates candidate completions.

    Example:
        >>> generator = CodeGenerator(RuleBasedGeneratorBackend(), GeneratorConfig())
        >>> result = generator.generate(task, retrieval_result, implementation_plan="...")
        >>> len(result.candidates)
        5
    """

    def __init__(self, backend: GeneratorBackend, config: Optional[GeneratorConfig] = None) -> None:
        """Initialize the generator.

        Args:
            backend: Any object satisfying ``GeneratorBackend`` (e.g.
                ``RuleBasedGeneratorBackend`` or ``HFGeneratorBackend``).
            config: Generation options. Defaults to
                ``GeneratorConfig()`` if not provided.
        """
        self.backend = backend
        self.config = config or GeneratorConfig()

    def generate(
        self,
        task: TargetTask,
        retrieval_result: Optional[RetrievalResult] = None,
        implementation_plan: str = "",
    ) -> GenerationResult:
        """Generate candidate completions for one task.

        Args:
            task: The target task (prompt + current file context).
            retrieval_result: Retrieved APIs from Module 5, rendered
                into the prompt. ``None`` or empty is handled
                gracefully (prompt notes no APIs were retrieved).
            implementation_plan: Free text from Module 4, included in
                the prompt as additional guidance. Optional.

        Returns:
            A ``GenerationResult`` with up to ``config.num_candidates``
            candidates.
        """
        prompt = self._build_prompt(task, retrieval_result, implementation_plan)
        raw_candidates = self.backend.generate(prompt, self.config.num_candidates)

        candidates = [
            GenerationCandidate(code=code, candidate_index=i)
            for i, code in enumerate(raw_candidates)
        ]
        return GenerationResult(
            task_id=task.task_id,
            prompt=prompt,
            candidates=candidates,
            backend_name=self.backend.name,
        )

    def generate_batch(
        self,
        tasks: Sequence[TargetTask],
        retrieval_results: Optional[Sequence[Optional[RetrievalResult]]] = None,
        implementation_plans: Optional[Sequence[str]] = None,
    ) -> List[GenerationResult]:
        """Generate candidates for a batch of tasks (one call per task).

        Args:
            tasks: Tasks to generate for.
            retrieval_results: Parallel list of ``RetrievalResult`` (or
                ``None``) per task. Defaults to ``None`` for every task.
            implementation_plans: Parallel list of plan strings per
                task. Defaults to ``""`` for every task.

        Returns:
            One ``GenerationResult`` per task, in order.
        """
        retrieval_results = retrieval_results or [None] * len(tasks)
        implementation_plans = implementation_plans or [""] * len(tasks)
        return [
            self.generate(task, rr, plan)
            for task, rr, plan in zip(tasks, retrieval_results, implementation_plans)
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        task: TargetTask,
        retrieval_result: Optional[RetrievalResult],
        implementation_plan: str,
    ) -> str:
        current_file = task.current_file
        if len(current_file) > self.config.max_current_file_chars:
            current_file = "# ... (truncated)\n" + current_file[-self.config.max_current_file_chars :]

        retrieved_apis_text = self._render_retrieved_apis(retrieval_result)

        return self.config.prompt_template.format(
            current_file=current_file or "(no additional file context)",
            retrieved_apis=retrieved_apis_text,
            implementation_plan=implementation_plan or "(no plan provided)",
            prompt=task.prompt,
        )

    def _render_retrieved_apis(self, retrieval_result: Optional[RetrievalResult]) -> str:
        if not retrieval_result or not retrieval_result.retrieved:
            return "(no relevant repository APIs were retrieved)"

        lines = []
        for hit in retrieval_result.retrieved[: self.config.max_retrieved_apis]:
            lines.append(f"- {hit.qualified_name}: {hit.summary}")
        return "\n".join(lines)


def save_results(results: Sequence[GenerationResult], path: Union[str, Path]) -> None:
    """Write generation results to a JSON file (mirrors AllianceCoder's ``ACR_result.json``).

    Args:
        results: Results to serialize, typically the output of
            ``CodeGenerator.generate_batch(...)``.
        path: Destination file path. Parent directories are created
            if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [r.to_dict() for r in results]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote %d generation results to %s", len(results), path)
