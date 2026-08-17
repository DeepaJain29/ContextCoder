"""Configuration for the LLM summarization stage."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

DEFAULT_FUNCTION_PROMPT_TEMPLATE = (
    "You are documenting a codebase. Summarize what the following Python "
    "{kind} does in 1-2 concise sentences. Focus on its purpose and "
    "behavior, as if writing a one-line API reference entry. Do not "
    "restate the code line-by-line.\n\n"
    "Name: {qualified_name}\n"
    "Existing docstring: {docstring}\n"
    "Source:\n{source}\n\n"
    "Summary:"
)


@dataclass
class SummarizerConfig:
    """Options controlling LLM-based summarization.

    Attributes:
        model_name: HuggingFace model id used by ``HFSummarizerBackend``.
            Defaults to a small SmolLM2 instruction-tuned checkpoint,
            chosen because summarization is a low-difficulty task that
            does not need a large model, keeping the pipeline cheap to
            run end-to-end.
        max_new_tokens: Generation cap per summary.
        temperature: Sampling temperature (0.0 = greedy/deterministic).
        batch_size: Number of prompts sent to the backend per call.
        device: ``"cuda"``, ``"cpu"``, or ``"auto"`` (auto-detect).
        prompt_template: Template string with ``{kind}``,
            ``{qualified_name}``, ``{docstring}``, ``{source}``
            placeholders.
        max_source_chars: Source text longer than this is truncated
            before being placed in the prompt, to bound prompt length
            for very large functions.
        skip_if_no_change: If True, and a cached summary exists whose
            recorded source hash matches the current source, the
            backend is not called again (see ``FunctionSummarizer``).
    """

    model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    max_new_tokens: int = 80
    temperature: float = 0.0
    batch_size: int = 8
    device: str = "auto"
    prompt_template: str = DEFAULT_FUNCTION_PROMPT_TEMPLATE
    max_source_chars: int = 4000
    skip_if_no_change: bool = True


def load_summarizer_config(path: Union[str, Path]) -> SummarizerConfig:
    """Load a ``SummarizerConfig`` from a YAML file.

    Args:
        path: Path to a YAML config file. Missing keys fall back to
            ``SummarizerConfig`` defaults.

    Returns:
        A populated ``SummarizerConfig``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If PyYAML is not installed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Summarizer config not found: {path}")

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "PyYAML is required to load config files. Install with "
            "`pip install pyyaml`."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section = raw.get("summarizer", raw)
    logger.debug("Loaded summarizer config from %s: %s", path, section)
    defaults = SummarizerConfig()
    return SummarizerConfig(
        model_name=section.get("model_name", defaults.model_name),
        max_new_tokens=section.get("max_new_tokens", defaults.max_new_tokens),
        temperature=section.get("temperature", defaults.temperature),
        batch_size=section.get("batch_size", defaults.batch_size),
        device=section.get("device", defaults.device),
        prompt_template=section.get("prompt_template", defaults.prompt_template),
        max_source_chars=section.get("max_source_chars", defaults.max_source_chars),
        skip_if_no_change=section.get("skip_if_no_change", defaults.skip_if_no_change),
    )
