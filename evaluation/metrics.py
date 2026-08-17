"""Standalone, dependency-free metric functions.

Kept separate from ``Evaluator`` orchestration so each metric can be
unit tested against known closed-form values independent of any code
execution or retrieval machinery.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Iterable, Optional, Tuple, TypeVar

T = TypeVar("T")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the unbiased Pass@k estimator (Codex/HumanEval formula).

    ``pass@k = 1 - C(n-c, k) / C(n, k)`` — the probability that at
    least one of k randomly-chosen samples (from n total, of which c
    are correct) passes, computed without the bias of a naive
    "did any of the first k pass" estimate.

    Args:
        n: Total number of candidates generated for the task.
        c: Number of those candidates that passed all test cases.
        k: The k in Pass@k. Must satisfy ``k <= n``.

    Returns:
        A float in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``k > n``, or if ``n``/``c``/``k`` are negative,
            or if ``c > n``.
    """
    if n < 0 or c < 0 or k < 0:
        raise ValueError("n, c, k must be non-negative.")
    if c > n:
        raise ValueError(f"c ({c}) cannot exceed n ({n}).")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n}).")

    if n - c < k:
        # Fewer than k candidates are wrong, so any k-sample draw
        # necessarily contains at least one correct candidate.
        return 1.0

    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def api_precision_recall(
    predicted: Iterable[str], ground_truth: Iterable[str]
) -> Tuple[Optional[float], Optional[float]]:
    """Compute precision and recall of retrieved APIs against ground truth.

    Args:
        predicted: Qualified names retrieved by Module 5 for a task.
        ground_truth: Qualified names the task actually depends on
            (e.g. from benchmark metadata).

    Returns:
        A ``(precision, recall)`` tuple. Either element is ``None``
        when its denominator is zero (no predictions -> precision is
        undefined; no ground truth -> recall is undefined) rather than
        silently reporting a misleading 0.0 or 1.0.
    """
    predicted_set = set(predicted)
    truth_set = set(ground_truth)

    if not predicted_set:
        precision = None
    else:
        precision = len(predicted_set & truth_set) / len(predicted_set)

    if not truth_set:
        recall = None
    else:
        recall = len(predicted_set & truth_set) / len(truth_set)

    return precision, recall


def estimate_token_count(text: str) -> int:
    """Approximate a token count for ``text`` without a real tokenizer.

    Uses whitespace-splitting, which undercounts relative to a BPE
    tokenizer (real tokenizers often split further on punctuation and
    subwords) but requires no model-specific dependency and is stable
    across backends. Suitable for relative comparisons (which prompt
    is bigger) rather than exact billing-accurate counts.

    Args:
        text: Text to approximate the token count of.

    Returns:
        A non-negative integer.
    """
    return len(text.split())


def measure(fn: Callable[..., T], *args, **kwargs) -> Tuple[T, float]:
    """Call ``fn`` and return ``(result, elapsed_seconds)``.

    A tiny helper so callers can record latency around any pipeline
    stage call (planner, retriever, generator, ...) without every
    module needing to implement its own timing.

    Args:
        fn: Callable to invoke.
        *args: Positional arguments forwarded to ``fn``.
        **kwargs: Keyword arguments forwarded to ``fn``.

    Returns:
        A tuple of ``fn``'s return value and the elapsed wall-clock
        time in seconds.
    """
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed
