"""Configuration for the implementation-planning stage."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

DEFAULT_PLAN_PROMPT_TEMPLATE = (
    "You are an expert software engineer. Given the target function "
    "below and the surrounding file context, describe the likely "
    "implementation steps in 3-5 short bullet points. Do not write "
    "code, only describe the steps.\n\n"
    "File context:\n{current_file}\n\n"
    "Target function to implement:\n{prompt}\n\n"
    "Implementation steps:"
)

DEFAULT_API_NEEDS_PROMPT_TEMPLATE = (
    "Given the implementation plan below for a target function, list "
    "the helper functions or repository APIs likely needed to "
    "implement it. Output one short natural-language description per "
    "line, each describing what the helper does (not its name). "
    "Output at most {max_api_needs} lines.\n\n"
    "Target function:\n{prompt}\n\n"
    "Implementation plan:\n{implementation_plan}\n\n"
    "Needed helper functions:"
)


@dataclass
class PlannerConfig:
    """Options controlling implementation planning and API-need prediction.

    Attributes:
        model_name: HuggingFace model id used by ``HFPlannerBackend``.
            Defaults to Phi-3 Mini, chosen as a small-but-capable
            instruction-tuned model for the reasoning-heavy planning
            step (versus the lighter-weight summarization step).
        max_new_tokens_plan: Generation cap for the implementation-plan call.
        max_new_tokens_apis: Generation cap for the API-needs call.
        temperature: Sampling temperature (0.0 = greedy/deterministic).
        batch_size: Number of tasks planned per backend batch call.
        device: ``"cuda"``, ``"cpu"``, or ``"auto"``.
        plan_prompt_template: Template with ``{current_file}``,
            ``{prompt}`` placeholders.
        api_needs_prompt_template: Template with ``{prompt}``,
            ``{implementation_plan}``, ``{max_api_needs}`` placeholders.
        max_api_needs: Maximum number of predicted API-need strings
            kept per task (extra lines from the backend are dropped).
        max_current_file_chars: ``current_file`` text longer than this
            is truncated (kept from the end, since the lines nearest
            the target function are usually most relevant) before
            being placed in the plan prompt.
    """

    model_name: str = "microsoft/Phi-3-mini-4k-instruct"
    max_new_tokens_plan: int = 150
    max_new_tokens_apis: int = 100
    temperature: float = 0.0
    batch_size: int = 4
    device: str = "auto"
    plan_prompt_template: str = DEFAULT_PLAN_PROMPT_TEMPLATE
    api_needs_prompt_template: str = DEFAULT_API_NEEDS_PROMPT_TEMPLATE
    max_api_needs: int = 5
    max_current_file_chars: int = 3000


def load_planner_config(path: Union[str, Path]) -> PlannerConfig:
    """Load a ``PlannerConfig`` from a YAML file.

    Args:
        path: Path to a YAML config file. Missing keys fall back to
            ``PlannerConfig`` defaults.

    Returns:
        A populated ``PlannerConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If PyYAML is not installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Planner config not found: {path}")

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "PyYAML is required to load config files. Install with "
            "`pip install pyyaml`."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("planner", raw)
    logger.debug("Loaded planner config from %s: %s", path, section)
    defaults = PlannerConfig()
    return PlannerConfig(
        model_name=section.get("model_name", defaults.model_name),
        max_new_tokens_plan=section.get("max_new_tokens_plan", defaults.max_new_tokens_plan),
        max_new_tokens_apis=section.get("max_new_tokens_apis", defaults.max_new_tokens_apis),
        temperature=section.get("temperature", defaults.temperature),
        batch_size=section.get("batch_size", defaults.batch_size),
        device=section.get("device", defaults.device),
        plan_prompt_template=section.get("plan_prompt_template", defaults.plan_prompt_template),
        api_needs_prompt_template=section.get(
            "api_needs_prompt_template", defaults.api_needs_prompt_template
        ),
        max_api_needs=section.get("max_api_needs", defaults.max_api_needs),
        max_current_file_chars=section.get(
            "max_current_file_chars", defaults.max_current_file_chars
        ),
    )
