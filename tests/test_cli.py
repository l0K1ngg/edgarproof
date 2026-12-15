from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from edgarproof.cli import app

FIXTURE = Path(__file__).parent / "fixtures" / "sample_10k.htm"
runner = CliRunner()


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGARPROOF_EMBED_PROVIDER", "hash")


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
    monkeypatch.delenv("EDGARPROOF_SEC_USER_AGENT", raising=False)
    res = runner.invoke(app, ["--data-dir", str(tmp_path), "ingest", "AAPL"])
    assert res.exit_code == 1
    assert "User-Agent" in res.output


def test_config_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGARPROOF_LLM_API_KEY", "sk-very-secret")
    res = runner.invoke(app, ["config"])
    assert res.exit_code == 0
    assert "sk-very-secret" not in res.output
    assert json.loads(res.output)["llm_api_key"] == "***"


def test_serve_wires_uvicorn(tmp_path: Path, env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("uvicorn")
    calls: dict[str, object] = {}

    def fake_run(app_: object, **kwargs: object) -> None:
        calls.update(kwargs, app=app_)

    monkeypatch.setattr("uvicorn.run", fake_run)
    res = runner.invoke(app, ["--data-dir", str(tmp_path), "serve", "--host", "0.0.0.0"])
    assert res.exit_code == 0, res.output
    assert calls["host"] == "0.0.0.0"
    assert calls["port"] == 8000
    assert type(calls["app"]).__name__ == "FastAPI"
    assert "without EDGARPROOF_API_KEY" in res.output


def test_mcp_command_runs_stdio(tmp_path: Path, env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mcp")
    transports: list[str] = []
    monkeypatch.setattr(
        "mcp.server.mcpserver.MCPServer.run",
        lambda self, transport="stdio", **kw: transports.append(transport),
    )
    res = runner.invoke(app, ["--data-dir", str(tmp_path), "mcp"])
    assert res.exit_code == 0, res.output
    assert transports == ["stdio"]


def test_serve_without_extra_prints_install_hint(
    tmp_path: Path, env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "uvicorn" else real(name, *a)
    )
    res = runner.invoke(app, ["--data-dir", str(tmp_path), "serve"])
    assert res.exit_code == 1
    assert "edgarproof[serve]" in "".join(res.output.split())


def test_facts_cli(tmp_path: Path, env: None) -> None:
    import json as _json

    from edgarproof.facts import FactsStore, parse_companyfacts

    payload = _json.loads(
        (Path(__file__).parent / "fixtures" / "companyfacts_exrb.json").read_text()
    )
    with FactsStore(tmp_path / "facts.sqlite") as store:
        store.replace_company("EXRB", "Example Robotics Corp.", parse_companyfacts(payload, "EXRB"))
    base = ["--data-dir", str(tmp_path), "facts"]
    res = runner.invoke(app, [*base, "get", "EXRB", "revenue", "--year", "2025", "--json"])
    assert res.exit_code == 0, res.output
    assert _json.loads(res.output)[0]["value"] == 1.2505e9
    table = runner.invoke(app, [*base, "get", "EXRB", "net_income"])
    assert table.exit_code == 0
    assert "2024" in table.output
    assert runner.invoke(app, [*base, "get", "EXRB", "nope"]).exit_code == 1
    assert "revenue:" in runner.invoke(app, [*base, "metrics"]).output
    assert "us-gaap:Assets" in runner.invoke(app, [*base, "concepts", "EXRB", "assets"]).output
