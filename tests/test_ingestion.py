from __future__ import annotations

import pytest
from llama_index.core.schema import MetadataMode

from veritas.errors import IndexMismatchError
from veritas.indexing.store import IndexStore
from veritas.ingestion.html import html_to_text
from veritas.ingestion.pipeline import FilingSource, Ingestor, build_section_documents
from veritas.models import HashEmbedding


def test_documents_carry_provenance(sample_html: str, sample_source: FilingSource) -> None:
    docs = build_section_documents(html_to_text(sample_html), sample_source)
    assert len(docs) == 23
    d = next(d for d in docs if d.metadata["item"] == "1A")
    assert d.id_ == "0009999999-26-000001::item-1A"
    assert d.metadata["ticker"] == "EXRB"
    assert d.metadata["fiscal_year"] == 2025
    # audit metadata is not fed to the embedder
    embed_text = d.get_metadata_str(mode=MetadataMode.EMBED)
    assert "source_url" not in embed_text
    assert "Risk Factors" in embed_text


def test_incremental_ingest_only_reindexes_changes(
    ingestor: Ingestor, sample_html: str, sample_source: FilingSource
) -> None:
    first = ingestor.ingest_html(sample_html, sample_source)
    ingestor.finalize()
    assert first.changed_sections == 23
    total = len(ingestor.store)
    assert first.nodes_written == total > 23

    again = ingestor.ingest_html(sample_html, sample_source)
    assert again.changed_sections == 0
    assert again.nodes_written == 0

    edited = sample_html.replace("approximately 4,200 full-time", "approximately 5,000 full-time")
    third = ingestor.ingest_html(edited, sample_source)
    ingestor.finalize()
    assert third.changed_sections == 1
    assert len(ingestor.store) == total  # old chunks replaced, not duplicated
    texts = " ".join(n.get_content() for n in ingestor.store.nodes.docs.values())
    assert "5,000 full-time" in texts
    assert "4,200 full-time" not in texts


def test_index_persists_and_reloads(populated: Ingestor, embed: HashEmbedding) -> None:
    store = populated.store
    reloaded = IndexStore(store.path, store.embed_id)
    assert len(reloaded) == len(store)
    assert reloaded.bm25_search("Taiwan contract manufacturer", 3)
    q = embed.get_query_embedding("Taiwan contract manufacturer")
    assert reloaded.vector_search(q, 3)


def test_embedding_mismatch_is_detected(populated: Ingestor) -> None:
    with pytest.raises(IndexMismatchError):
        IndexStore(populated.store.path, "fastembed:other-model")


def test_normalised_text_is_saved_for_audit(
    populated: Ingestor, sample_source: FilingSource
) -> None:
    path = populated.text_path(sample_source.accession)
    assert path.exists()
    assert "Item 1A. Risk Factors" in path.read_text()
