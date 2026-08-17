"""Aggregates FAISS search results across a task's predicted API needs.

Pipeline position::

    planner (PlanningResult.predicted_apis) -> [Retriever] -> generator

For one task, ``planner`` may produce several predicted API-need
strings (e.g. "a function that validates a URL", "a function that
sends an HTTP request"). This module runs each as a separate FAISS
query, then merges the results into one ranked, deduplicated,
filtered list — the actual repository context handed to the
``generator`` stage.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from contextcoder.embeddings.index_builder import FaissIndexBuilder
from contextcoder.planner.models import PlanningResult

from .config import RetrievalConfig
from .models import RetrievalResult, RetrievedFunction

logger = logging.getLogger(__name__)


class Retriever:
    """Runs a task's predicted API-need queries against a FAISS index.

    Example:
        >>> retriever = Retriever(faiss_index_builder, RetrievalConfig())
        >>> result = retriever.retrieve(planning_result, target_qualified_name="pkg.mod.send_get_request")
    """

    def __init__(self, index: FaissIndexBuilder, config: Optional[RetrievalConfig] = None) -> None:
        """Initialize the retriever.

        Args:
            index: A ``FaissIndexBuilder`` that has already had
                ``build()`` or ``load()`` called on it.
            config: Retrieval options. Defaults to
                ``RetrievalConfig()`` if not provided.
        """
        self.index = index
        self.config = config or RetrievalConfig()

    def retrieve(
        self, planning_result: PlanningResult, target_qualified_name: Optional[str] = None
    ) -> RetrievalResult:
        """Retrieve and merge results for every predicted API need in a task.

        Args:
            planning_result: Output of ``Planner.plan(...)``, whose
                ``predicted_apis`` become the FAISS queries.
            target_qualified_name: If given and
                ``config.exclude_target`` is True, any hit with this
                exact qualified name is dropped (a function should not
                retrieve itself as a dependency).

        Returns:
            A ``RetrievalResult`` with deduplicated hits, best score
            kept per qualified name, sorted descending by score and
            capped at ``config.max_total_results``.
        """
        if not planning_result.predicted_apis:
            logger.info("Task %s has no predicted API needs; nothing to retrieve.", planning_result.task_id)
            return RetrievalResult(task_id=planning_result.task_id, retrieved=[])

        best_by_name: Dict[str, RetrievedFunction] = {}

        for query in planning_result.predicted_apis:
            hits = self.index.search(query, top_k=self.config.top_k_per_query)
            for hit in hits:
                if self.config.exclude_target and target_qualified_name and hit.qualified_name == target_qualified_name:
                    continue
                if self.config.score_threshold is not None and hit.score < self.config.score_threshold:
                    continue

                existing = best_by_name.get(hit.qualified_name)
                if existing is None or hit.score > existing.score:
                    best_by_name[hit.qualified_name] = RetrievedFunction(
                        qualified_name=hit.qualified_name,
                        kind=hit.kind,
                        file_path=hit.file_path,
                        summary=hit.summary,
                        score=hit.score,
                        matched_query=query,
                    )

        ranked = sorted(best_by_name.values(), key=lambda r: r.score, reverse=True)
        ranked = ranked[: self.config.max_total_results]

        logger.info(
            "Task %s: %d queries -> %d unique hits -> %d kept",
            planning_result.task_id,
            len(planning_result.predicted_apis),
            len(best_by_name),
            len(ranked),
        )
        return RetrievalResult(task_id=planning_result.task_id, retrieved=ranked)
