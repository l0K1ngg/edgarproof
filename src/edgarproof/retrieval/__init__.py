"""Hybrid retrieval with fusion, optional reranking and citations."""

from __future__ import annotations

from edgarproof.retrieval.filters import SearchFilters
from edgarproof.retrieval.fusion import reciprocal_rank_fusion
from edgarproof.retrieval.hybrid import HybridRetriever, RetrievalMode, SearchHit
from edgarproof.retrieval.rerank import CrossEncoderRerank, fastembed_scorer

__all__ = [
    "CrossEncoderRerank",
    "HybridRetriever",
    "RetrievalMode",
    "SearchFilters",
    "SearchHit",
    "fastembed_scorer",
    "reciprocal_rank_fusion",
]
