"""Example: the FULL ContextCoder pipeline, Modules 1-6, chained end to end.

Free/offline backends throughout by default, so this runs with zero
model downloads. Swap any --backend flag pattern shown in the other
example scripts to use real models module-by-module.

Usage:
    python examples/example_full_pipeline.py data/requests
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
from contextcoder.generator import CodeGenerator, GeneratorConfig, RuleBasedGeneratorBackend, save_results


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("repo_path", help="Path to the repository (e.g. data/requests)")
    argp.add_argument("--dim", type=int, default=128)
    argp.add_argument("--out", default="data/ACR_result.json")
    args = argp.parse_args()

    print("[1/6] Parsing repository...")
    parsed_files = RepositoryParser(ParserConfig()).parse_repository(args.repo_path)

    print("[2/6] Summarizing functions/classes...")
    summarizer = FunctionSummarizer(RuleBasedBackend(), SummarizerConfig())
    summaries = summarizer.summarize_parsed_files(parsed_files)

    print("[3/6] Building FAISS index...")
    embed_backend = OfflineHashingBackend(dim=args.dim)
    embed_config = EmbeddingConfig(embedding_dim=args.dim)
    index = FaissIndexBuilder(embed_backend, embed_config)
    index.build(summaries)

    print("[4/6] Planning implementation + predicting API needs...")
    task = TargetTask(
        task_id="demo_send_get_request",
        prompt=(
            "def send_get_request(url: str, headers: dict = None) -> dict:\n"
            '    """Send a GET request to url and return the parsed JSON response."""\n'
            "    pass"
        ),
    )
    planner = Planner(RuleBasedPlannerBackend(), PlannerConfig())
    plan_result = planner.plan(task)

    print("[5/6] Retrieving matching repository APIs...")
    retriever = Retriever(index, RetrievalConfig(top_k_per_query=3, max_total_results=5))
    retrieval_result = retriever.retrieve(plan_result)

    print("[6/6] Generating candidate implementations...")
    generator = CodeGenerator(RuleBasedGeneratorBackend(), GeneratorConfig(num_candidates=3))
    generation_result = generator.generate(
        task, retrieval_result=retrieval_result, implementation_plan=plan_result.implementation_plan
    )

    save_results([generation_result], args.out)

    print(f"\nDone. {len(generation_result.candidates)} candidates written to {args.out}")
    print("\n--- Candidate 0 ---")
    print(generation_result.candidates[0].code)


if __name__ == "__main__":
    main()
