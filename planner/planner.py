"""Orchestrates two-stage implementation planning and API-need prediction.

Pipeline position::

    (user prompt + current file) -> [Planner] -> retrieval

For each ``TargetTask`` this module:

    1. Renders a plan prompt and calls the backend to get an
       implementation plan (free text, bullet-style).
    2. Renders an API-needs prompt (using the plan + task prompt) and
       calls the backend again to get a line-per-need list of short
       natural-language API descriptions.
    3. Parses the raw API-needs text into a clean ``List[str]``,
       capped at ``config.max_api_needs``.

Both stages are batched independently across tasks (all plan prompts
in a batch, then all API-needs prompts in a batch) so the backend
processes same-shaped prompts together.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Sequence

from .backends import PlannerBackend
from .config import PlannerConfig
from .models import PlanningResult, TargetTask

logger = logging.getLogger(__name__)

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


class Planner:
    """Predicts implementation plans and required repository APIs for tasks.

    Example:
        >>> from contextcoder.planner import Planner, PlannerConfig, RuleBasedPlannerBackend, TargetTask
        >>> planner = Planner(RuleBasedPlannerBackend(), PlannerConfig())
        >>> task = TargetTask(task_id="t1", prompt="def send_request(url, method):\\n    pass")
        >>> result = planner.plan(task)
        >>> result.predicted_apis
        [...]
    """

    def __init__(self, backend: PlannerBackend, config: Optional[PlannerConfig] = None) -> None:
        """Initialize the planner.

        Args:
            backend: Any object satisfying ``PlannerBackend`` (e.g.
                ``RuleBasedPlannerBackend`` or ``HFPlannerBackend``).
            config: Planning options. Defaults to ``PlannerConfig()``
                if not provided.
        """
        self.backend = backend
        self.config = config or PlannerConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(self, task: TargetTask) -> PlanningResult:
        """Plan a single task. Convenience wrapper around ``plan_batch``."""
        return self.plan_batch([task])[0]

    def plan_batch(self, tasks: Sequence[TargetTask]) -> List[PlanningResult]:
        """Plan a batch of tasks.

        Args:
            tasks: Tasks to plan, in order.

        Returns:
            One ``PlanningResult`` per task, in the same order.
        """
        if not tasks:
            return []

        plans = self._generate_plans(tasks)
        api_needs_raw = self._generate_api_needs(tasks, plans)

        results: List[PlanningResult] = []
        for task, plan_text, raw_needs in zip(tasks, plans, api_needs_raw):
            parsed = self._parse_api_needs(raw_needs)
            results.append(
                PlanningResult(
                    task_id=task.task_id,
                    implementation_plan=plan_text.strip(),
                    predicted_apis=parsed,
                    backend_name=self.backend.name,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_plans(self, tasks: Sequence[TargetTask]) -> List[str]:
        prompts = [self._build_plan_prompt(t) for t in tasks]
        return self._batched_generate(prompts)

    def _generate_api_needs(
        self, tasks: Sequence[TargetTask], plans: Sequence[str]
    ) -> List[str]:
        prompts = [
            self.config.api_needs_prompt_template.format(
                prompt=task.prompt,
                implementation_plan=plan_text,
                max_api_needs=self.config.max_api_needs,
            )
            for task, plan_text in zip(tasks, plans)
        ]
        return self._batched_generate(prompts)

    def _batched_generate(self, prompts: List[str]) -> List[str]:
        outputs: List[str] = []
        for start in range(0, len(prompts), self.config.batch_size):
            batch = prompts[start : start + self.config.batch_size]
            outputs.extend(self.backend.generate(batch))
        return outputs

    def _build_plan_prompt(self, task: TargetTask) -> str:
        current_file = task.current_file
        if len(current_file) > self.config.max_current_file_chars:
            # Keep the tail: lines nearest the target function are
            # usually the most relevant context.
            current_file = "# ... (truncated)\n" + current_file[-self.config.max_current_file_chars :]

        return self.config.plan_prompt_template.format(
            current_file=current_file or "(no additional file context)",
            prompt=task.prompt,
        )

    def _parse_api_needs(self, raw_text: str) -> List[str]:
        needs: List[str] = []
        for line in raw_text.splitlines():
            cleaned = _BULLET_RE.sub("", line).strip()
            if cleaned:
                needs.append(cleaned)
            if len(needs) >= self.config.max_api_needs:
                break
        return needs
