"""LLM-based natural-language summarization of parsed repository APIs.

Pipeline position::

    parser -> [summarizer] -> embeddings -> retrieval

Public API:
    FunctionSummarizer  -- orchestrates summarization with caching
    FunctionSummary      -- typed record: qualified_name -> summary text
    SummarizerConfig     -- configuration (model, prompts, batching)
    SummarizerBackend     -- protocol any LLM backend must implement
    RuleBasedBackend      -- free, offline, deterministic fallback backend
    HFSummarizerBackend   -- transformers-based backend (default: SmolLM2)
"""

from .models import FunctionSummary
from .config import SummarizerConfig, load_summarizer_config
from .backends import RuleBasedBackend, SummarizerBackend, HFSummarizerBackend
from .summarizer import FunctionSummarizer

__all__ = [
    "FunctionSummary",
    "SummarizerConfig",
    "load_summarizer_config",
    "SummarizerBackend",
    "RuleBasedBackend",
    "HFSummarizerBackend",
    "FunctionSummarizer",
]
