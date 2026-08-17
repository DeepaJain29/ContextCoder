"""Configuration for the final code generation stage."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

DEFAULT_GENERATION_PROMPT_TEMPLATE = (
    "You are an expert Python developer. Implement the target function "
    "below. Use the retrieved repository APIs where relevant instead of "
    "reinventing them. Output only the function code, no explanation.\n\n"
    "File context:\n{current_file}\n\n"
    "Relevant repository APIs you may call:\n{retrieved_apis}\n\n"
    "Implementation plan:\n{implementation_plan}\n\n"
    "Target function to implement:\n{prompt}\n\n"
    "Completed function:"
)


@dataclass
class GeneratorConfig:
    """Options controlling final prompt assembly and sampling.

    Attributes:
        model_name: HuggingFace model id used by ``HFGeneratorBackend``.
            Defaults to Qwen2.5-Coder-7B-Instruct, a strong open-weight
            code model appropriate for the highest-stakes call in the
            pipeline (final generation, unlike the lighter
            summarization/planning stages).
        num_candidates: How many completions to sample per task
            (mirrors AllianceCoder calling the LLM 5x per task).
        max_new_tokens: Generation cap per candidate.
        temperature: Sampling temperature. Should be > 0 when
            ``num_candidates`` > 1, or every candidate will be identical.
        max_retrieved_apis: Cap on how many retrieved APIs are rendered
            into the prompt (``RetrievalResult.retrieved`` is already
            ranked, so this just truncates the tail).
        max_current_file_chars: ``current_file`` text longer than this
            is truncated (tail-preserving).
        prompt_template: Template with ``{current_file}``,
            ``{retrieved_apis}``, ``{implementation_plan}``, ``{prompt}``
            placeholders.
    """

    model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    num_candidates: int = 5
    max_new_tokens: int = 512
    temperature: float = 0.7
    device: str = "auto"
    max_retrieved_apis: int = 8
    max_current_file_chars: int = 3000
    prompt_template: str = DEFAULT_GENERATION_PROMPT_TEMPLATE


def load_generator_config(path: Union[str, Path]) -> GeneratorConfig:
    """Load a ``GeneratorConfig`` from a YAML file.

    Args:
        path: Path to a YAML config file. Missing keys fall back to
            ``GeneratorConfig`` defaults.

    Returns:
        A populated ``GeneratorConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If PyYAML is not installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Generator config not found: {path}")

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "PyYAML is required to load config files. Install with "
            "`pip install pyyaml`."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("generator", raw)
    logger.debug("Loaded generator config from %s: %s", path, section)
    defaults = GeneratorConfig()
    return GeneratorConfig(
        model_name=section.get("model_name", defaults.model_name),
        num_candidates=section.get("num_candidates", defaults.num_candidates),
        max_new_tokens=section.get("max_new_tokens", defaults.max_new_tokens),
        temperature=section.get("temperature", defaults.temperature),
        device=section.get("device", defaults.device),
        max_retrieved_apis=section.get("max_retrieved_apis", defaults.max_retrieved_apis),
        max_current_file_chars=section.get(
            "max_current_file_chars", defaults.max_current_file_chars
        ),
        prompt_template=section.get("prompt_template", defaults.prompt_template),
    )
