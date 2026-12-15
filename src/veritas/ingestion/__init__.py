"""Ingestion: fetch, parse and incrementally index source documents."""

from __future__ import annotations

from veritas.ingestion.edgar import EdgarClient, FilingRef
from veritas.ingestion.html import html_to_text
from veritas.ingestion.pipeline import FilingSource, Ingestor, IngestStats
from veritas.ingestion.sections import Section, split_10k_sections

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
