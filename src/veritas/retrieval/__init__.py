"""Hybrid retrieval with fusion, optional reranking and citations."""

from __future__ import annotations

from veritas.retrieval.filters import SearchFilters
from veritas.retrieval.fusion import reciprocal_rank_fusion
from veritas.retrieval.hybrid import HybridRetriever, RetrievalMode, SearchHit
from veritas.retrieval.rerank import CrossEncoderRerank, fastembed_scorer

__all__ = [
    "CrossEncoderRerank",
    "HybridRetriever",
    "RetrievalMode",
    "SearchFilters",
    "SearchHit",
    "fastembed_scorer",
    "reciprocal_rank_fusion",
]
