"""Wire settings into ready-to-use components (shared by CLI, API and agents)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver

from edgarproof.agent.graph import AgentConfig, ResearchAgent, ReviewPolicy
from edgarproof.config import Settings
from edgarproof.facts import FactsStore
from edgarproof.indexing.store import IndexStore
from edgarproof.ingestion.edgar import EdgarClient
from edgarproof.ingestion.pipeline import Ingestor
from edgarproof.models import build_embed_model, build_llm
from edgarproof.observability import tracing_callbacks
from edgarproof.retrieval.hybrid import HybridRetriever, RetrievalMode
from edgarproof.retrieval.rerank import CrossEncoderRerank, fastembed_scorer


def open_store(settings: Settings) -> IndexStore:
    return IndexStore(settings.index_dir, settings.embed_id, settings.vector_backend)


def open_facts(settings: Settings) -> FactsStore:
    """The XBRL facts store (created empty if 'edgarproof facts sync' never ran)."""
    return FactsStore(settings.facts_path)


def make_ingestor(settings: Settings, store: IndexStore) -> Ingestor:
    return Ingestor(
        store=store,
        embed_model=build_embed_model(settings),
        filings_dir=settings.filings_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        table_mode=settings.table_mode,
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


def make_agent(
    settings: Settings,
    store: IndexStore,
    *,
    review_policy: ReviewPolicy | None = None,
    rerank: bool = False,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    facts: FactsStore | None = None,
) -> ResearchAgent:
    """Agent over the hybrid retriever; raises ConfigError when no LLM is configured."""
    llm = build_llm(settings)
    retriever = make_retriever(settings, store, top_k=settings.agent_per_query_k, rerank=rerank)
    config = AgentConfig(
        max_attempts=settings.agent_max_attempts,
        per_query_k=settings.agent_per_query_k,
        max_evidence=settings.agent_max_evidence,
        review_policy=review_policy or settings.agent_review_policy,
        input_cost_per_mtok=settings.llm_input_cost_per_mtok,
        output_cost_per_mtok=settings.llm_output_cost_per_mtok,
    )
    return ResearchAgent(
        llm,
        retriever,
        config,
        corpus=store.corpus(),
        corpus_companies=store.corpus_companies(),
        checkpointer=checkpointer,
        facts=facts,
        callbacks=tracing_callbacks(settings),
    )
