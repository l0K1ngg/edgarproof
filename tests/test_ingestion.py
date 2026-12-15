from __future__ import annotations

import pytest
from llama_index.core.schema import MetadataMode

from edgarproof.errors import IndexMismatchError
from edgarproof.indexing.store import IndexStore
from edgarproof.ingestion.html import html_to_text
from edgarproof.ingestion.pipeline import (
    FilingSource,
    Ingestor,
    build_section_documents,
    fiscal_year_focus,
)
from edgarproof.models import HashEmbedding


def test_documents_carry_provenance(sample_html: str, sample_source: FilingSource) -> None:
    docs = build_section_documents(html_to_text(sample_html), sample_source)
    assert len(docs) == 24  # 23 Items + cover page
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
    assert first.changed_sections == 24
    total = len(ingestor.store)
    assert first.nodes_written == total > 24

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


def test_cover_page_and_full_document_fallback(sample_source: FilingSource) -> None:
    text = "Cover page text\nItem 1. Business\n" + "We sell robots. " * 20
    items = [d.metadata["item"] for d in build_section_documents(text, sample_source)]
    assert items == ["COVER", "1"]
    # Items cover < 50% of the text (e.g. Intel's cross-reference index): index everything
    odd = "Risk Factors\n" + "Many risks. " * 200 + "\nItem 1. Business\nsee page 3"
    (doc,) = build_section_documents(odd, sample_source)
    assert doc.metadata["item"] == "FULL"
    assert doc.text == odd


@pytest.mark.parametrize(
    ("html", "year"),
    [
        (
            '<ix:nonNumeric name="dei:DocumentFiscalYearFocus" contextRef="c">2026</ix:nonNumeric>',
            2026,
        ),
        (
            "<ix:nonNumeric name='dei:DocumentFiscalYearFocus'><span>2024</span></ix:nonNumeric>",
            2024,
        ),
        ("<html>no xbrl</html>", None),
    ],
)
def test_fiscal_year_focus(html: str, year: int | None) -> None:
    assert fiscal_year_focus(html) == year


def test_reparse_removes_stale_sections(
    ingestor: Ingestor, sample_html: str, sample_source: FilingSource
) -> None:
    ingestor.ingest_html(sample_html, sample_source)
    before = len(ingestor.store)
    # Item 16 disappears from the filing (e.g. after a parser change)
    trimmed = sample_html.split("Item&#160;16.", maxsplit=1)[0]
    stats = ingestor.ingest_html(trimmed, sample_source)
    ingestor.finalize()
    assert stats.removed_sections == 1
    assert len(ingestor.store) < before
    assert not any(n.metadata["item"] == "16" for n in ingestor.store.nodes.docs.values())
    assert f"{sample_source.accession}::item-16" not in ingestor.store.docs.docs


def test_reindexing_an_intel_style_filing_adds_the_item_8_sections(
    ingestor: Ingestor, sample_source: FilingSource
) -> None:
    prose = "Business and results narrative. " * 300 + "\n"
    body = (
        "Report of Independent Registered Public Accounting Firm\nWe audited total assets.\n"
        "Consolidated Balance Sheets\nTotal assets 196\n" + "Notes. " * 3000
    )
    index = "\nForm 10-K Cross-Reference Index\nItem 1. Business:\nPages 3-4\n"
    old = prose + body.replace("Consolidated Balance Sheets", "Statements")  # no statements found
    ingestor.ingest_html(f"<html><body><p>{old}</p></body></html>", sample_source)
    assert {n.metadata["item"] for n in ingestor.store.nodes.docs.values()} == {"FULL"}
    new = prose + body + index
    stats = ingestor.ingest_html(f"<html><body><p>{new}</p></body></html>", sample_source)
    ingestor.finalize()
    items = {n.metadata["item"] for n in ingestor.store.nodes.docs.values()}
    assert "8" in items and stats.changed_sections >= 1
