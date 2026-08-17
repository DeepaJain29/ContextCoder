"""Pluggable text-generation backends for the planner stage.

Mirrors the design of ``contextcoder.summarizer.backends``: orchestration
logic in ``planner.py`` never talks to a specific model, only to the
``PlannerBackend`` protocol, so it is fully unit-testable without
downloading Phi-3 Mini's weights.
"""

from __future__ import annotations

import logging
import re
from typing import List, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class PlannerBackend(Protocol):
    """Anything that can turn a batch of prompts into generated text."""

    name: str

    def generate(self, prompts: List[str]) -> List[str]:
        """Generate one completion per prompt.

        Args:
            prompts: Batch of fully-rendered prompt strings.

        Returns:
            A list of generated text, same length and order as ``prompts``.
        """
        ...


class RuleBasedPlannerBackend:
    """Free, offline, deterministic backend requiring no model weights.

    Produces a templated implementation plan and templated API-need
    descriptions derived purely from the target function's name and
    signature (extracted back out of the rendered prompt via regex).
    Exists for the same reasons as
    ``contextcoder.summarizer.backends.RuleBasedBackend``: fast,
    deterministic unit tests and zero-dependency dry runs — it is a
    scaffold for exercising the pipeline shape, not a substitute for
    ``HFPlannerBackend``'s actual reasoning.
    """

    name = "RuleBasedPlannerBackend"

    _DEF_RE = re.compile(r"def\s+(\w+)\s*\(([^)]*)\)")

    def generate(self, prompts: List[str]) -> List[str]:
        return [self._respond_to(p) for p in prompts]

    def _respond_to(self, prompt: str) -> str:
        if "Implementation steps:" in prompt and "Needed helper functions:" not in prompt:
            return self._fake_plan(prompt)
        return self._fake_api_needs(prompt)

    def _fake_plan(self, prompt: str) -> str:
        name, args = self._extract_signature(prompt)
        arg_list = ", ".join(args) if args else "its inputs"
        return (
            f"- Validate {arg_list}\n"
            f"- Perform the core logic implied by the name '{name}'\n"
            f"- Handle edge cases and errors\n"
            f"- Return the computed result"
        )

    def _fake_api_needs(self, prompt: str) -> str:
        name, args = self._extract_signature(prompt)
        words = [w for w in re.split(r"[_\W]+", name) if w]
        lines = [f"a helper function related to '{w}'" for w in words[:3]]
        if args:
            lines.append(f"a validation helper for input '{args[0]}'")
        if not lines:
            lines.append("no specific helper functions identified")
        return "\n".join(f"- {line}" for line in lines)

    def _extract_signature(self, prompt: str):
        # Prompts interpolate file context *before* the actual target
        # (see PlannerConfig's default templates), so a naive search
        # over the whole prompt would match a helper function defined
        # in the file context instead of the target itself. Anchor the
        # search to whatever comes after the relevant marker line.
        target_section = prompt
        for marker in ("Target function to implement:", "Target function:"):
            idx = prompt.rfind(marker)
            if idx != -1:
                target_section = prompt[idx + len(marker):]
                break

        match = self._DEF_RE.search(target_section)
        if not match:
            return "target_function", []
        name = match.group(1)
        raw_args = match.group(2)
        args = [a.split(":")[0].split("=")[0].strip() for a in raw_args.split(",") if a.strip()]
        args = [a for a in args if a not in ("self", "cls")]
        return name, args


class HFPlannerBackend:
    """HuggingFace ``transformers``-backed backend (default model: Phi-3 Mini).

    Lazily imports ``transformers``/``torch`` so installing this module
    does not force a heavy dependency on users who only need the
    rule-based fallback.

    Attributes:
        name: Human-readable backend identifier, e.g.
            ``"HFPlannerBackend:microsoft/Phi-3-mini-4k-instruct"``.
    """

    def __init__(
        self,
        model_name: str = "microsoft/Phi-3-mini-4k-instruct",
        device: str = "auto",
        temperature: float = 0.0,
    ) -> None:
        """Load the tokenizer and model.

        Args:
            model_name: HuggingFace model id.
            device: ``"cuda"``, ``"cpu"``, or ``"auto"``.
            temperature: Sampling temperature; 0.0 forces greedy decoding.

        Raises:
            ImportError: If ``transformers``/``torch`` are not installed.
        """
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HFPlannerBackend requires `transformers` and `torch`. "
                "Install with `pip install transformers torch`, or use "
                "RuleBasedPlannerBackend for a dependency-free dry run."
            ) from exc

        self._torch = torch
        self.model_name = model_name
        self.name = f"HFPlannerBackend:{model_name}"
        self.temperature = temperature

        resolved_device = device
        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = resolved_device

        logger.info("Loading planner model %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, trust_remote_code=True
        ).to(self.device)
        self.model.eval()

    def generate(self, prompts: List[str], max_new_tokens: int = 150) -> List[str]:
        """Generate one completion per prompt using greedy/low-temperature decoding.

        Args:
            prompts: Batch of fully-rendered prompt strings.
            max_new_tokens: Generation cap; callers (``Planner``) pass
                the appropriate value for the plan vs. API-needs call.
        """
        torch = self._torch
        outputs: List[str] = []

        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            inputs = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                generated = self.model.generate(
                    inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=self.temperature > 0.0,
                    temperature=max(self.temperature, 1e-5),
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            new_tokens = generated[0][inputs.shape[-1]:]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            outputs.append(text)

        return outputs
