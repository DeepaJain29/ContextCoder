"""Example: the FULL ContextCoder pipeline, Modules 1-7, chained end to end,
including Pass@k and API precision/recall scoring against a hand-written
test case (standing in for a real CoderEval/RepoExec benchmark item).

Usage:
    python examples/example_full_pipeline_with_eval.py data/requests
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent))

from contextcoder.parser import ParserConfig, RepositoryParser
from contextcoder.summarizer import FunctionSummarizer, RuleBasedBackend, SummarizerConfig
from contextcoder.embeddings import EmbeddingConfig, FaissIndexBuilder, OfflineHashingBackend
from contextcoder.planner import Planner, PlannerConfig, RuleBasedPlannerBackend, TargetTask
from contextcoder.retrieval import Retriever, RetrievalConfig
from contextcoder.generator import CodeGenerator, GeneratorConfig
from contextcoder.generator.models import GenerationCandidate, GenerationResult
from contextcoder.evaluation import EvaluationConfig, Evaluator, TestCase


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("repo_path", help="Path to the repository (e.g. data/requests)")
    argp.add_argument("--dim", type=int, default=128)
    args = argp.parse_args()

    print("[1/7] Parsing repository...")
    parsed_files = RepositoryParser(ParserConfig()).parse_repository(args.repo_path)

    print("[2/7] Summarizing functions/classes...")
    summaries = FunctionSummarizer(RuleBasedBackend(), SummarizerConfig()).summarize_parsed_files(parsed_files)

    print("[3/7] Building FAISS index...")
    index = FaissIndexBuilder(OfflineHashingBackend(dim=args.dim), EmbeddingConfig(embedding_dim=args.dim))
    index.build(summaries)

    print("[4/7] Planning...")
    task = TargetTask(
        task_id="demo_add",
        prompt='def add(a: int, b: int) -> int:\n    """Add two integers."""\n    pass',
    )
    plan_result = Planner(RuleBasedPlannerBackend(), PlannerConfig()).plan(task)

    print("[5/7] Retrieving...")
    retrieval_result = Retriever(index, RetrievalConfig(top_k_per_query=3)).retrieve(plan_result)

    print("[6/7] Generating (using hand-written 'correct' + 'wrong' candidates")
    print("       here instead of RuleBasedGeneratorBackend's stub, so Pass@k")
    print("       has something meaningful to measure)...")
    candidates = [
        GenerationCandidate(code="def add(a: int, b: int) -> int:\n    return a + b\n", candidate_index=0),
        GenerationCandidate(code="def add(a: int, b: int) -> int:\n    return a - b\n", candidate_index=1),
        GenerationCandidate(code="def add(a: int, b: int) -> int:\n    return a + b\n", candidate_index=2),
    ]
    generation_result = GenerationResult(
        task_id=task.task_id, prompt="(demo prompt)", candidates=candidates, backend_name="demo"
    )

    print("[7/7] Evaluating (Pass@k + API precision/recall)...")
    test_case = TestCase(task_id=task.task_id, test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0\n")
    ground_truth_apis = [retrieval_result.retrieved[0].qualified_name] if retrieval_result.retrieved else []

    evaluator = Evaluator(EvaluationConfig(k_values=[1, 2, 3]))
    eval_result = evaluator.evaluate_task(
        generation_result,
        test_case=test_case,
        retrieved_apis=[r.qualified_name for r in retrieval_result.retrieved],
        ground_truth_apis=ground_truth_apis,
    )

    print(f"\nnum_candidates: {eval_result.num_candidates}")
    print(f"num_correct:    {eval_result.num_correct}")
    print(f"pass@k:         {eval_result.pass_at_k}")
    print(f"api_precision:  {eval_result.api_precision}")
    print(f"api_recall:     {eval_result.api_recall}")


if __name__ == "__main__":
    main()
