"""Evaluation stage: Pass@k, API precision/recall, token usage, latency.

Pipeline position::

    generator (GenerationResult) -> [evaluation] -> metrics report

Public API:
    Evaluator          -- orchestrates scoring for a task or batch
    EvaluationConfig     -- configuration (k values, execution timeout)
    EvaluationResult      -- typed metrics for one task
    TestCase               -- a benchmark test case (entry point + assertions)
    CodeExecutor             -- sandboxed-by-subprocess test execution
    pass_at_k                 -- unbiased Pass@k estimator (Codex/HumanEval formula)
    api_precision_recall       -- retrieval quality vs. ground truth
    estimate_token_count        -- approximate token counting (no tokenizer dependency)
    measure                       -- timing helper for latency tracking
"""

from .models import EvaluationResult, TestCase
from .config import EvaluationConfig, load_evaluation_config
from .metrics import api_precision_recall, estimate_token_count, measure, pass_at_k
from .execution import CodeExecutor
from .evaluator import Evaluator

__all__ = [
    "EvaluationResult",
    "TestCase",
    "EvaluationConfig",
    "load_evaluation_config",
    "api_precision_recall",
    "estimate_token_count",
    "measure",
    "pass_at_k",
    "CodeExecutor",
    "Evaluator",
]
