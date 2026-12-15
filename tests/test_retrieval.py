from __future__ import annotations

from collections.abc import Sequence

import pytest

from edgarproof.ingestion.pipeline import FilingSource, Ingestor
from edgarproof.models import HashEmbedding
from edgarproof.retrieval import (
    CrossEncoderRerank,
    HybridRetriever,
    SearchFilters,
    reciprocal_rank_fusion,
)


def test_rrf_basic() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [d for d, _ in fused] == ["b", "c", "a", "d"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_weights_and_ties() -> None:
    assert [d for d, _ in reciprocal_rank_fusion([["a"], ["b"]])] == ["a", "b"]
    assert [d for d, _ in reciprocal_rank_fusion([["a"], ["b"]], weights=[1, 2])] == ["b", "a"]
    with pytest.raises(ValueError, match="same length"):
        reciprocal_rank_fusion([["a"]], weights=[1, 2])


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_search_finds_relevant_item(populated: Ingestor, embed: HashEmbedding, mode: str) -> None:
    r = HybridRetriever(populated.store, embed, mode=mode, top_k=3)  # type: ignore[arg-type]
    hits = r.search("Taiwan contract manufacturer supply chain concentration")
    assert hits
    assert hits[0].item == "1A"
    assert hits[0].ticker == "EXRB"
    if mode == "bm25":
        assert hits[0].vector_rank is None and hits[0].bm25_rank == 1


def test_citation_spans_match_saved_text(
    populated: Ingestor, embed: HashEmbedding, sample_source: FilingSource
) -> None:
    text = populated.text_path(sample_source.accession).read_text()
    hits = HybridRetriever(populated.store, embed, top_k=10).search("revenue gross margin")
    assert hits
    for h in hits:
        assert h.char_start is not None and h.char_end is not None
        assert text[h.char_start : h.char_end] == h.text
        assert h.citation.startswith("[EXRB 10-K FY2025 Item ")


def test_metadata_filters(populated: Ingestor, embed: HashEmbedding) -> None:
    r = HybridRetriever(populated.store, embed, top_k=5)
    hits = r.search("revenue", filters=SearchFilters(items=["7"]))
    assert hits and {h.item for h in hits} == {"7"}
    hits = r.search("revenue", filters=SearchFilters(items=["Item 7A", "8"]))
    assert hits and {h.item for h in hits} <= {"7A", "8"}
    assert r.search("revenue", filters=SearchFilters(tickers=["MSFT"])) == []
    assert r.search("revenue", filters=SearchFilters(fiscal_years=[2025], tickers=["exrb"]))


def test_reranker_reorders(populated: Ingestor, embed: HashEmbedding) -> None:
    def scorer(query: str, passages: Sequence[str]) -> list[float]:
        return [1.0 if "Pittsburgh" in p else 0.0 for p in passages]

    r = HybridRetriever(
        populated.store, embed, top_k=2, reranker=CrossEncoderRerank(scorer, top_n=2)
    )
    hits = r.search("company facilities and headquarters location")
    assert "Pittsburgh" in hits[0].text
    assert hits[0].rerank_score == 1.0


def test_llamaindex_retriever_interface(populated: Ingestor, embed: HashEmbedding) -> None:
    r = HybridRetriever(populated.store, embed, top_k=2)
    nodes = r.retrieve("cybersecurity program")
    assert len(nodes) == 2
    assert nodes[0].node.metadata["ticker"] == "EXRB"


def test_empty_store(store: object, embed: HashEmbedding) -> None:
    from edgarproof.indexing.store import IndexStore

    assert isinstance(store, IndexStore)
    assert HybridRetriever(store, embed).search("anything") == []
