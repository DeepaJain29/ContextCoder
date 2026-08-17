"""Final prompt assembly and code generation stage.

Pipeline position::

    retrieval (RetrievalResult) -> [generator] -> ACR_result.json

Combines the target task's stub/current-file context with retrieved
repository APIs (Module 5) into a final prompt, then samples multiple
candidate completions from a code-generation model.

Public API:
    CodeGenerator            -- orchestrates prompt assembly + generation
    GeneratorConfig           -- configuration (model, sampling, template)
    GenerationCandidate        -- one generated candidate for a task
    GenerationResult            -- all candidates for one task
    RuleBasedGeneratorBackend    -- free, offline, deterministic fallback (unit tests only,
                                    NOT used as real generated code by the UI)
    HFGeneratorBackend           -- transformers-based backend (default: Qwen2.5-Coder)
    NullGeneratorBackend          -- explicit "no real generator configured" backend (UI default)
    AnthropicGeneratorBackend     -- Anthropic-API-backed backend, opt-in, no local model download
    load_generator_backend         -- string-spec factory used by the local UI
"""

from .models import GenerationCandidate, GenerationResult
from .config import GeneratorConfig, load_generator_config
from .backends import (
    AnthropicGeneratorBackend,
    GeneratorBackend,
    HFGeneratorBackend,
    HuggingFaceInferenceGeneratorBackend,
    NullGeneratorBackend,
    RuleBasedGeneratorBackend,
    load_generator_backend,
)
from .generator import CodeGenerator, save_results

__all__ = [
    "GenerationCandidate",
    "GenerationResult",
    "GeneratorConfig",
    "load_generator_config",
    "GeneratorBackend",
    "RuleBasedGeneratorBackend",
    "HFGeneratorBackend",
    "HuggingFaceInferenceGeneratorBackend",
    "NullGeneratorBackend",
    "AnthropicGeneratorBackend",
    "load_generator_backend",
    "CodeGenerator",
    "save_results",
]
