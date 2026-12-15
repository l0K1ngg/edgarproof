"""Hybrid (BM25 + dense) retrieval with RRF fusion, reranking and citations."""

from __future__ import annotations

from typing import Literal

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from pydantic import BaseModel

from edgarproof.indexing.store import IndexStore
from edgarproof.retrieval.filters import SearchFilters
from edgarproof.retrieval.fusion import reciprocal_rank_fusion

RetrievalMode = Literal["hybrid", "vector", "bm25"]


class SearchHit(BaseModel):
    """A retrieved chunk with everything needed to cite and audit it."""

    rank: int
    score: float
    node_id: str
    text: str
    ticker: str
    company: str
    form: str
    fiscal_year: int
    item: str
    item_title: str
    accession: str
    source_url: str
    #: Character span of ``text`` in the normalised filing text
    #: (``data/filings/<accession>.txt``), or None if unknown.
    char_start: int | None = None
    char_end: int | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None

    @property
    def citation(self) -> str:
        span = f", chars {self.char_start}-{self.char_end}" if self.char_start is not None else ""
        return f"[{self.ticker} {self.form} FY{self.fiscal_year} Item {self.item}{span}]"

    @classmethod
    def from_node(cls, node: TextNode, rank: int, score: float, **extra: object) -> SearchHit:
        m = node.metadata
        start = end = None
        if node.start_char_idx is not None and "section_start" in m:
            start = int(m["section_start"]) + node.start_char_idx
            end = start + len(node.text)
        return cls(
            rank=rank,
            score=score,
            node_id=node.node_id,
            text=node.text,
            ticker=str(m.get("ticker", "")),
            company=str(m.get("company", "")),
            form=str(m.get("form", "")),
            fiscal_year=int(m.get("fiscal_year", 0)),
            item=str(m.get("item", "")),
            item_title=str(m.get("item_title", "")),
            accession=str(m.get("accession", "")),
            source_url=str(m.get("source_url", "")),
            char_start=start,
            char_end=end,
            **extra,
        )


class HybridRetriever(BaseRetriever):
    """BM25 + dense retrieval fused with weighted RRF, then optional reranking.

    ``mode`` exists for ablations: ``vector`` and ``bm25`` disable the other leg.
    """

    def __init__(
        self,
        store: IndexStore,
        embed_model: BaseEmbedding,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        candidate_k: int = 30,
        rrf_k: int = 60,
        weights: tuple[float, float] = (1.0, 1.0),
        reranker: BaseNodePostprocessor | None = None,
        filters: SearchFilters | None = None,
    ) -> None:
        super().__init__()
        self.store = store
        self.embed_model = embed_model
        self.mode = mode
        self.top_k = top_k
        self.candidate_k = max(candidate_k, top_k)
        self.rrf_k = rrf_k
        self.weights = weights
        self.reranker = reranker
        self.filters = filters

    def search(
        self, query: str, filters: SearchFilters | None = None, top_k: int | None = None
    ) -> list[SearchHit]:
        top_k = top_k or self.top_k
        filters = filters if filters is not None else self.filters
        mf = filters.to_metadata_filters() if filters else None
        k = self.candidate_k

        vec: list[str] = []
        if self.mode in ("hybrid", "vector"):
            emb = self.embed_model.get_query_embedding(query)
            vec = [nid for nid, _ in self.store.vector_search(emb, k, mf)]
        lex: list[str] = []
        if self.mode in ("hybrid", "bm25"):
            lex = [nid for nid, _ in self.store.bm25_search(query, k, mf)]

        fused = reciprocal_rank_fusion([vec, lex], self.weights, self.rrf_k)[:k]
        fused_score = dict(fused)
        nodes = {n.node_id: n for n in self.store.get_nodes(nid for nid, _ in fused)}
        candidates = [NodeWithScore(node=nodes[nid], score=s) for nid, s in fused if nid in nodes]

        rerank_scores: dict[str, float] = {}
        if self.reranker is not None and candidates:
            candidates = self.reranker.postprocess_nodes(candidates, query_str=query)
            rerank_scores = {c.node.node_id: float(c.score or 0.0) for c in candidates}

        vec_rank = {nid: i for i, nid in enumerate(vec, start=1)}
        lex_rank = {nid: i for i, nid in enumerate(lex, start=1)}
        hits: list[SearchHit] = []
        for rank, cand in enumerate(candidates[:top_k], start=1):
            node = cand.node
            if not isinstance(node, TextNode):  # the docstore only holds TextNodes
                continue
            nid = node.node_id
            hits.append(
                SearchHit.from_node(
                    node,
                    rank=rank,
                    score=float(cand.score or 0.0),
                    vector_rank=vec_rank.get(nid),
                    bm25_rank=lex_rank.get(nid),
                    fused_score=fused_score.get(nid),
                    rerank_score=rerank_scores.get(nid),
                )
            )
        return hits

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        hits = self.search(query_bundle.query_str)
        nodes = {n.node_id: n for n in self.store.get_nodes(h.node_id for h in hits)}
        return [NodeWithScore(node=nodes[h.node_id], score=h.score) for h in hits]
