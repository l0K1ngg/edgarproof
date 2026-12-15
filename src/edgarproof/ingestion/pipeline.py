"""Incremental ingestion of filings into the local index (LlamaIndex IngestionPipeline).

Each 10-K Item becomes one LlamaIndex ``Document`` whose id is
``<accession>::item-<key>``. The pipeline's docstore stores a content hash per
document (``DocstoreStrategy.UPSERTS``), so re-running ingestion only re-chunks and
re-embeds documents whose text or metadata changed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from llama_index.core import Document
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter

from edgarproof.indexing.store import IndexStore
from edgarproof.ingestion.edgar import FilingRef
from edgarproof.ingestion.html import TableMode, html_to_text
from edgarproof.ingestion.sections import (
    Section,
    split_10k_sections,
    split_off_statements_without_items,
)

#: Metadata shown to the embedder/LLM (a "contextual chunk header").
CONTEXT_KEYS = ("ticker", "company", "form", "fiscal_year", "item", "item_title")
#: Metadata kept for filtering and citations only.
AUDIT_KEYS = ("cik", "accession", "filing_date", "period_of_report", "source_url", "section_start")


@dataclass(frozen=True)
class FilingSource:
    """Provenance of a filing, independent of how it was obtained."""

    ticker: str
    company: str
    form: str
    fiscal_year: int
    accession: str
    source_url: str
    cik: int = 0
    filing_date: str = ""
    period_of_report: str = ""

    @classmethod
    def from_ref(cls, ref: FilingRef, html: str | None = None) -> FilingSource:
        """Build provenance from an EDGAR reference.

        When the filing's inline XBRL declares dei:DocumentFiscalYearFocus, that
        company-reported label wins over the period-end heuristic (NVIDIA calls the
        year ending January 2026 "fiscal 2026"; other January filers do not).
        """
        declared = fiscal_year_focus(html) if html else None
        return cls(
            ticker=ref.ticker,
            company=ref.company,
            form=ref.form,
            fiscal_year=declared or ref.fiscal_year,
            accession=ref.accession,
            source_url=ref.url,
            cik=ref.cik,
            filing_date=ref.filing_date,
            period_of_report=ref.report_date,
        )


_FY_FOCUS = re.compile(
    r"""name=["']dei:DocumentFiscalYearFocus["'][^>]*>\s*(?:<[^>]+>\s*)*(\d{4})""",
    re.IGNORECASE,
)


def fiscal_year_focus(html: str) -> int | None:
    """Fiscal year declared in the filing's inline XBRL cover page, if any."""
    m = _FY_FOCUS.search(html)
    return int(m.group(1)) if m else None


@dataclass
class IngestStats:
    filings: int = 0
    sections: int = 0
    changed_sections: int = 0
    nodes_written: int = 0
    removed_sections: int = 0
    skipped: list[str] = field(default_factory=list)

    def merge(self, other: IngestStats) -> None:
        self.filings += other.filings
        self.sections += other.sections
        self.changed_sections += other.changed_sections
        self.nodes_written += other.nodes_written
        self.removed_sections += other.removed_sections
        self.skipped.extend(other.skipped)


#: If the detected Items cover less than this share of the filing, the layout is
#: non-standard (e.g. Intel's cross-reference index) and the whole text is indexed.
MIN_ITEM_COVERAGE = 0.5


def sections_with_fallback(text: str) -> list[Section]:
    """10-K Items plus the cover page; whole document if Items are not detectable."""
    sections = split_10k_sections(text)
    covered = sum(s.end - s.start for s in sections)
    if not sections or covered < MIN_ITEM_COVERAGE * len(text):
        split = split_off_statements_without_items(text)
        if split is not None:
            return split
        return [
            Section(
                item="FULL",
                title="Full document (Item layout not detected)",
                start=0,
                end=len(text),
                text=text,
            )
        ]
    first = sections[0].start
    cover = text[:first].rstrip()
    if cover:
        sections.insert(
            0,
            Section(
                item="COVER",
                title="Cover page and table of contents",
                start=0,
                end=len(cover),
                text=cover,
            ),
        )
    return sections


def build_section_documents(text: str, source: FilingSource) -> list[Document]:
    """One Document per 10-K Item, with provenance metadata."""
    docs: list[Document] = []
    excluded = list(AUDIT_KEYS)
    seen: dict[str, int] = {}
    for sec in sections_with_fallback(text):
        n = seen[sec.item] = seen.get(sec.item, 0) + 1
        suffix = "" if n == 1 else f"-{n}"  # Item 8 may have a stub and F-pages
        meta: dict[str, str | int] = {
            "ticker": source.ticker,
            "company": source.company,
            "form": source.form,
            "fiscal_year": source.fiscal_year,
            "item": sec.item,
            "item_title": sec.title,
            "cik": source.cik,
            "accession": source.accession,
            "filing_date": source.filing_date,
            "period_of_report": source.period_of_report,
            "source_url": source.source_url,
            "section_start": sec.start,
        }
        docs.append(
            Document(
                id_=f"{source.accession}::item-{sec.item}{suffix}",
                text=sec.text,
                metadata=meta,
                excluded_embed_metadata_keys=excluded,
                excluded_llm_metadata_keys=excluded,
            )
        )
    return docs


class Ingestor:
    """Parse filings and upsert their chunks into an :class:`IndexStore`."""

    def __init__(
        self,
        store: IndexStore,
        embed_model: BaseEmbedding,
        filings_dir: Path,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        table_mode: TableMode = "flat",
    ) -> None:
        self.store = store
        self.filings_dir = filings_dir
        self.table_mode: TableMode = table_mode
        self.pipeline = IngestionPipeline(
            transformations=[
                SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
                embed_model,
            ],
            docstore=store.docs,
            vector_store=store.vectors,
            docstore_strategy=DocstoreStrategy.UPSERTS,
        )

    def text_path(self, accession: str) -> Path:
        return self.filings_dir / f"{accession}.txt"

    def ingest_html(self, html: str, source: FilingSource) -> IngestStats:
        """Ingest one filing's HTML. Persists the normalised text for audits."""
        text = html_to_text(html, self.table_mode)
        self.filings_dir.mkdir(parents=True, exist_ok=True)
        self.text_path(source.accession).write_text(text, encoding="utf-8")
        docs = build_section_documents(text, source)
        stats = IngestStats(filings=1, sections=len(docs))
        if not docs:
            stats.skipped.append(source.accession)
            return stats
        stats.removed_sections = self.store.remove_stale_documents(
            source.accession, {d.doc_id for d in docs}
        )
        nodes = self.pipeline.run(documents=docs)
        stats.changed_sections = len({n.ref_doc_id for n in nodes})
        stats.nodes_written = self.store.upsert_nodes(nodes)
        return stats

    def finalize(self) -> None:
        """Rebuild the lexical index and persist everything."""
        self.store.rebuild_bm25()
        self.store.persist()
