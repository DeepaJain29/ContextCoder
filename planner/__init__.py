"""LLM-based implementation planning and API-need prediction stage.

Pipeline position::

    (user prompt + current file) -> [planner] -> retrieval

Given a target function's prompt/stub and its surrounding file
context, this stage runs two chained LLM calls (mirroring the
"implementation plan" -> "predicted API needs" flow described in the
project architecture):

    1. Implementation plan: "what will this function need to do?"
    2. Predicted API needs: short natural-language descriptions of
       helper functions the plan implies are needed, which become the
       *queries* the ``retrieval`` stage runs against the FAISS index
       built in Module 3.

Public API:
    Planner              -- orchestrates the two-stage planning flow
    TargetTask            -- typed input: task id, prompt, file context
    PlanningResult         -- typed output: plan text + predicted API needs
    PlannerConfig          -- configuration (model, prompts, batching)
    RuleBasedPlannerBackend -- free, offline, deterministic fallback backend
    HFPlannerBackend        -- transformers-based backend (default: Phi-3 Mini)
"""

from .models import PlanningResult, TargetTask
from .config import PlannerConfig, load_planner_config
from .backends import HFPlannerBackend, PlannerBackend, RuleBasedPlannerBackend
from .planner import Planner

__all__ = [
    "PlanningResult",
    "TargetTask",
    "PlannerConfig",
    "load_planner_config",
    "PlannerBackend",
    "RuleBasedPlannerBackend",
    "HFPlannerBackend",
    "Planner",
]
