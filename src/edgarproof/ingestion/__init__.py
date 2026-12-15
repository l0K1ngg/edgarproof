"""Ingestion: fetch, parse and incrementally index source documents."""

from __future__ import annotations

from edgarproof.ingestion.edgar import EdgarClient, FilingRef
from edgarproof.ingestion.html import html_to_text
from edgarproof.ingestion.pipeline import FilingSource, Ingestor, IngestStats
from edgarproof.ingestion.sections import Section, split_10k_sections

__all__ = [
    "EdgarClient",
    "FilingRef",
    "FilingSource",
    "IngestStats",
    "Ingestor",
    "Section",
    "html_to_text",
    "split_10k_sections",
]
