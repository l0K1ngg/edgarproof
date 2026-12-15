from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from veritas.cli import app

FIXTURE = Path(__file__).parent / "fixtures" / "sample_10k.htm"
runner = CliRunner()


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERITAS_EMBED_PROVIDER", "hash")


def test_ingest_file_then_search_json(tmp_path: Path, env: None) -> None:
    data = str(tmp_path / "d")
    res = runner.invoke(
        app,
        [
            "--data-dir",
            data,
            "ingest-file",
            str(FIXTURE),
            "--ticker",
            "exrb",
            "--fiscal-year",
            "2025",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "sections new/changed" in res.output

    res = runner.invoke(
        app,
        [
            "--data-dir",
            data,
            "search",
            "Taiwan contract manufacturer",
            "--json",
            "-k",
            "2",
            "-i",
            "1A",
        ],
    )
    assert res.exit_code == 0, res.output
    hits = json.loads(res.output)
    assert hits and {h["item"] for h in hits} == {"1A"}
    assert hits[0]["ticker"] == "EXRB"
    assert hits[0]["source_url"].startswith("file://")

    res = runner.invoke(app, ["--data-dir", data, "search", "Taiwan"])
    assert res.exit_code == 0 and "EXRB 10-K FY2025" in res.output

    res = runner.invoke(app, ["--data-dir", data, "stats"])
    assert json.loads(res.output)["source_documents"] == 24


def test_search_empty_index_fails_cleanly(tmp_path: Path, env: None) -> None:
    res = runner.invoke(app, ["--data-dir", str(tmp_path), "search", "x"])
    assert res.exit_code == 1
    assert "Index is empty" in res.output


def test_ingest_requires_user_agent(
    tmp_path: Path, env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VERITAS_SEC_USER_AGENT", raising=False)
    res = runner.invoke(app, ["--data-dir", str(tmp_path), "ingest", "AAPL"])
    assert res.exit_code == 1
    assert "User-Agent" in res.output


def test_config_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERITAS_LLM_API_KEY", "sk-very-secret")
    res = runner.invoke(app, ["config"])
    assert res.exit_code == 0
    assert "sk-very-secret" not in res.output
    assert json.loads(res.output)["llm_api_key"] == "***"
