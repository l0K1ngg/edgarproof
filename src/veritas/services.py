"""Wire settings into ready-to-use components (shared by CLI, API and agents)."""

from __future__ import annotations

from veritas.config import Settings
from veritas.indexing.store import IndexStore
from veritas.ingestion.edgar import EdgarClient
from veritas.ingestion.pipeline import Ingestor
from veritas.models import build_embed_model
from veritas.retrieval.hybrid import HybridRetriever, RetrievalMode
from veritas.retrieval.rerank import CrossEncoderRerank, fastembed_scorer


def open_store(settings: Settings) -> IndexStore:
    return IndexStore(settings.index_dir, settings.embed_id)


def make_ingestor(settings: Settings, store: IndexStore) -> Ingestor:
    return Ingestor(
        store=store,
        embed_model=build_embed_model(settings),
        filings_dir=settings.filings_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def make_edgar_client(settings: Settings) -> EdgarClient:
    return EdgarClient(
        user_agent=settings.require_sec_user_agent(),
        cache_dir=settings.http_cache_dir,
        max_requests_per_second=settings.sec_max_requests_per_second,
    )


def make_retriever(
    settings: Settings,
    store: IndexStore,
    *,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
) -> HybridRetriever:
    reranker = (
        CrossEncoderRerank(
            fastembed_scorer(settings.rerank_model, settings.model_cache_dir), top_n=top_k
        )
        if rerank
        else None
    )
    return HybridRetriever(
        store,
        build_embed_model(settings),
        mode=mode,
        top_k=top_k,
        candidate_k=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        reranker=reranker,
    )
