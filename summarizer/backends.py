"""Pluggable text-generation backends for the summarizer stage.

The rest of the module talks to any backend through the small
``SummarizerBackend`` protocol (just ``generate(prompts) -> texts``).
This keeps ``FunctionSummarizer`` fully unit-testable without ever
downloading model weights, and lets ContextCoder swap SmolLM2 for a
different local model, or an API-backed model, without touching
orchestration/caching logic.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class SummarizerBackend(Protocol):
    """Anything that can turn a batch of prompts into generated text."""

    name: str

    def generate(self, prompts: List[str]) -> List[str]:
        """Generate one completion per prompt.

        Args:
            prompts: Batch of fully-rendered prompt strings.

        Returns:
            A list of generated text, same length and order as
            ``prompts``.
        """
        ...


class RuleBasedBackend:
    """Free, offline, deterministic backend requiring no model weights.

    Produces a summary directly from static signals already available
    from the parser stage (docstring first sentence, else a templated
    sentence built from the function name and arguments). This exists
    for three reasons:

        1. Unit tests run in milliseconds with no network/model download.
        2. A "dry run" mode to sanity-check the pipeline before paying
           for real LLM calls on a large repository.
        3. A zero-dependency fallback if no local/hosted LLM is set up.

    It intentionally does *not* try to be a good summarizer — it is a
    scaffold, not a substitute for ``HFSummarizerBackend``.
    """

    name = "RuleBasedBackend"

    _SENTENCE_END = re.compile(r"(?<=[.!?])\s")

    def generate(self, prompts: List[str]) -> List[str]:
        """Extract a summary heuristically from each rendered prompt.

        The prompt is expected to have been built by
        :data:`contextcoder.summarizer.config.DEFAULT_FUNCTION_PROMPT_TEMPLATE`
        (or a compatible template) containing a ``Name:`` line and an
        ``Existing docstring:`` line, which this backend parses back
        out rather than truly "generating".
        """
        return [self._summarize_one(p) for p in prompts]

    def _summarize_one(self, prompt: str) -> str:
        name_match = re.search(r"^Name:\s*(.+)$", prompt, re.MULTILINE)
        doc_match = re.search(r"^Existing docstring:\s*(.*)$", prompt, re.MULTILINE)

        qualified_name = name_match.group(1).strip() if name_match else "this entity"
        short_name = qualified_name.rsplit(".", 1)[-1]
        docstring = doc_match.group(1).strip() if doc_match else ""

        if docstring and docstring.lower() != "none":
            first_sentence = self._SENTENCE_END.split(docstring.strip())[0].strip()
            if first_sentence:
                return first_sentence.rstrip(".") + "."

        readable = re.sub(r"(?<!^)(?=[A-Z])", " ", short_name.replace("_", " ")).strip()
        readable = readable[0].upper() + readable[1:] if readable else short_name
        return f"{readable} — implementation-derived summary unavailable (no docstring)."


class HFSummarizerBackend:
    """HuggingFace ``transformers``-backed backend (default model: SmolLM2).

    Lazily imports ``transformers``/``torch`` so that installing this
    module does not force a heavy dependency on users who only want
    the rule-based fallback.

    Attributes:
        name: Human-readable backend identifier, e.g.
            ``"HFSummarizerBackend:HuggingFaceTB/SmolLM2-360M-Instruct"``.
    """

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct",
        device: str = "auto",
        max_new_tokens: int = 80,
        temperature: float = 0.0,
    ) -> None:
        """Load the tokenizer and model.

        Args:
            model_name: HuggingFace model id.
            device: ``"cuda"``, ``"cpu"``, or ``"auto"``.
            max_new_tokens: Generation cap per prompt.
            temperature: Sampling temperature; 0.0 forces greedy decoding.

        Raises:
            ImportError: If ``transformers``/``torch`` are not installed.
        """
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HFSummarizerBackend requires `transformers` and `torch`. "
                "Install with `pip install transformers torch`, or use "
                "RuleBasedBackend for a dependency-free dry run."
            ) from exc

        self._torch = torch
        self.model_name = model_name
        self.name = f"HFSummarizerBackend:{model_name}"
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        resolved_device = device
        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = resolved_device

        logger.info("Loading summarizer model %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def generate(self, prompts: List[str]) -> List[str]:
        """Generate one summary per prompt using greedy/low-temperature decoding."""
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
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0.0,
                    temperature=max(self.temperature, 1e-5),
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            new_tokens = generated[0][inputs.shape[-1]:]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            outputs.append(text)

        return outputs
