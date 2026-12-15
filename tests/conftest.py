"""Shared fixtures. Tests never touch the network."""

from __future__ import annotations

import importlib.util
import os
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from edgarproof.config import Settings
from edgarproof.indexing.store import IndexStore
from edgarproof.ingestion.pipeline import FilingSource, Ingestor
from edgarproof.models import HashEmbedding

from .helpers import close_checkpointers

FIXTURES = Path(__file__).parent / "fixtures"

# Modules that need optional extras are skipped on a lean (core-only) install.
_EXTRA_MODULES = {"test_api.py": "fastapi", "test_mcp.py": "mcp", "test_vectors.py": "lancedb"}
collect_ignore = [f for f, mod in _EXTRA_MODULES.items() if importlib.util.find_spec(mod) is None]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def guard(*_: object, **__: object) -> None:
        raise RuntimeError("Network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in ("EDGARPROOF_LLM_BASE_URL", "EDGARPROOF_LLM_API_KEY", "EDGARPROOF_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    for var in [v for v in os.environ if v.startswith("VERITAS_")]:  # legacy prefix
        monkeypatch.delenv(var)
    monkeypatch.chdir(tmp_path)  # ignore any developer .env


@pytest.fixture(autouse=True)
def _close_checkpointers() -> Iterator[None]:
    yield
    close_checkpointers()


@pytest.fixture
def sample_html() -> str:
    return (FIXTURES / "sample_10k.htm").read_text(encoding="utf-8")


@pytest.fixture
def sample_source() -> FilingSource:
    return FilingSource(
        ticker="EXRB",
        company="Example Robotics Corp.",
        form="10-K",
        fiscal_year=2025,
        accession="0009999999-26-000001",
        source_url="https://www.sec.gov/Archives/edgar/data/9999999/000999999926000001/exrb-20251231.htm",
        cik=9999999,
        filing_date="2026-02-20",
        period_of_report="2025-12-31",
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data", embed_provider="hash", chunk_size=128, chunk_overlap=16
    )


@pytest.fixture
def embed() -> HashEmbedding:
    return HashEmbedding(dim=256)


@pytest.fixture
def store(settings: Settings) -> IndexStore:
    return IndexStore(settings.index_dir, settings.embed_id)


@pytest.fixture
def ingestor(settings: Settings, store: IndexStore, embed: HashEmbedding) -> Ingestor:
    return Ingestor(
        store, embed, settings.filings_dir, chunk_size=settings.chunk_size, chunk_overlap=16
    )


@pytest.fixture
def populated(ingestor: Ingestor, sample_html: str, sample_source: FilingSource) -> Ingestor:
    ingestor.ingest_html(sample_html, sample_source)
    ingestor.finalize()
    return ingestor
