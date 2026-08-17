"""Executes generated code against test cases to check correctness.

This is standard methodology for code-generation benchmarks
(HumanEval, CoderEval, etc.): the candidate's code and a test snippet
are concatenated and run, and the candidate is "correct" if execution
completes without an uncaught exception (typically an ``AssertionError``
from a failing check).

Safety note:
    This executes model-generated Python code. Isolation here is via
    a **separate subprocess with a wall-clock timeout** — this bounds
    hangs (infinite loops) and keeps a crash from taking down the
    calling process, but it is *not* a security sandbox (no seccomp,
    no container, no filesystem/network restriction). Run this only
    against your own generated candidates in a disposable/local
    environment, the same way you would run any HumanEval-style
    harness — never against untrusted third-party code.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class CodeExecutor:
    """Runs one candidate + one test case in a subprocess with a timeout."""

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        """Initialize the executor.

        Args:
            timeout_seconds: Wall-clock limit per execution. A
                candidate that exceeds this is treated as failing.
        """
        self.timeout_seconds = timeout_seconds

    def run(self, candidate_code: str, test_code: str) -> bool:
        """Execute ``candidate_code`` followed by ``test_code``.

        Args:
            candidate_code: The generated function definition(s).
            test_code: Assertions/checks that call into the candidate
                code, executed in the same namespace immediately after it.

        Returns:
            True if the combined script ran to completion with exit
            code 0 (i.e. no uncaught exception, including no failed
            ``assert``). False on any error or on timeout.
        """
        script = f"{candidate_code}\n\n{test_code}\n"

        with tempfile.TemporaryDirectory() as tmp_dir:
            script_path = Path(tmp_dir) / "candidate_check.py"
            script_path.write_text(script, encoding="utf-8")

            try:
                completed = subprocess.run(
                    [sys.executable, str(script_path)],
                    capture_output=True,
                    timeout=self.timeout_seconds,
                    text=True,
                )
            except subprocess.TimeoutExpired:
                logger.debug("Execution timed out after %.1fs", self.timeout_seconds)
                return False

            if completed.returncode != 0:
                logger.debug("Execution failed (exit %d): %s", completed.returncode, completed.stderr[-500:])
                return False
            return True
