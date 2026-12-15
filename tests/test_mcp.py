"""MCP server tests: an in-process client talks to the server (no subprocess, no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anyio
from mcp import Client

from edgarproof.api import AppServices
from edgarproof.api.mcp_server import build_mcp_server
from edgarproof.config import Settings
from edgarproof.ingestion.pipeline import Ingestor
from edgarproof.models import FakeLLM, HashEmbedding
from edgarproof.retrieval import HybridRetriever


def _call(services: AppServices, tool: str, args: dict[str, Any]) -> Any:
    server = build_mcp_server(lambda: services)

    async def run() -> Any:
        async with Client(server, raise_exceptions=False) as client:
            return await client.call_tool(tool, args)

    return anyio.run(run)


def _svc(settings: Settings, populated: Ingestor, embed: HashEmbedding) -> AppServices:
    retriever = HybridRetriever(populated.store, embed, top_k=5)
    return AppServices(settings, populated.store, retriever, None, "No LLM configured")


def test_lists_tools(settings: Settings, populated: Ingestor, embed: HashEmbedding) -> None:
    server = build_mcp_server(lambda: _svc(settings, populated, embed))

    async def run() -> list[str]:
        async with Client(server) as client:
            return [t.name for t in (await client.list_tools()).tools]

    assert set(anyio.run(run)) == {
        "list_sources",
        "search_filings",
        "financial_facts",
        "ask",
        "review_run",
    }


def test_search_and_sources(settings: Settings, populated: Ingestor, embed: HashEmbedding) -> None:
    svc = _svc(settings, populated, embed)
    res = _call(svc, "search_filings", {"query": "Taiwan contract manufacturer", "items": ["1A"]})
    assert not res.is_error
    hits = res.structured_content["hits"]
    assert hits
    assert hits[0]["ticker"] == "EXRB"
    assert hits[0]["item"] == "1A"
    sources = _call(svc, "list_sources", {})
    assert sources.structured_content in ({"result": {"EXRB": [2025]}}, {"EXRB": [2025]})


def test_ask_without_llm_is_a_tool_error(
    settings: Settings, populated: Ingestor, embed: HashEmbedding
) -> None:
    res = _call(_svc(settings, populated, embed), "ask", {"question": "q"})
    assert res.is_error
    assert "No LLM configured" in json.dumps([c.model_dump() for c in res.content])


def test_ask_with_agent(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    from edgarproof.agent import AgentConfig, ResearchAgent

    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True})],
        "TASK: SYNTHESIZE": [
            json.dumps({"answerable": True, "claims": [{"text": "Taiwan.", "citations": ["E1"]}]})
        ],
        "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": True}]})],
    }
    svc = _svc(settings, populated, embed)
    svc.agent = ResearchAgent(FakeLLM(script=script), svc.retriever, AgentConfig())
    res = _call(svc, "ask", {"question": "Who makes the chassis?"})
    assert not res.is_error
    assert res.structured_content["status"] == "answered"
    assert res.structured_content["answer"] == "Taiwan. [E1]"


def test_financial_facts_tool(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    from edgarproof.facts import FactsStore, parse_companyfacts

    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "companyfacts_exrb.json").read_text()
    )
    svc = _svc(settings, populated, embed)
    with FactsStore(tmp_path / "facts.sqlite") as store:
        store.replace_company("EXRB", "Example Robotics Corp.", parse_companyfacts(payload, "EXRB"))
        svc.facts = store
        res = _call(svc, "financial_facts", {"ticker": "EXRB", "metric": "eps_diluted"})
        assert not res.is_error
        (fact,) = res.structured_content["facts"]
        assert fact["display"] == "$0.85 per share"
        assert fact["fiscal_year"] == 2025
        missing = _call(svc, "financial_facts", {"ticker": "EXRB", "metric": "nope"})
        assert missing.is_error
        svc.facts = None
        assert _call(svc, "financial_facts", {"ticker": "EXRB", "metric": "revenue"}).is_error
