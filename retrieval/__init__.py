"""Query-time retrieval stage: runs planner API-needs against the FAISS index.

Pipeline position::

    planner (predicted_apis) -> [retrieval] -> generator

Public API:
    Retriever         -- aggregates/dedupes/filters top-k across queries
    RetrievalConfig     -- configuration (top_k, dedupe, exclusion)
    RetrievedFunction    -- one retained hit, with provenance
    RetrievalResult       -- all retained hits for one task
"""

from .models import RetrievalResult, RetrievedFunction
from .config import RetrievalConfig, load_retrieval_config
from .retriever import Retriever

__all__ = [
    "RetrievalResult",
    "RetrievedFunction",
    "RetrievalConfig",
    "load_retrieval_config",
    "Retriever",
]
