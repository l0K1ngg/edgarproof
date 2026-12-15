"""MCP server (official ``mcp`` SDK, v2 ``MCPServer``) exposing EdgarProof as agent tools.

Tools: ``list_sources``, ``search_filings``, ``financial_facts`` (no LLM needed),
``ask`` and ``review_run`` (need EDGARPROOF_LLM_*). The index is hot-reloaded when
``edgarproof ingest`` adds filings, so a running MCP client sees them without a restart.
Start with ``edgarproof mcp`` (stdio) and register it in any MCP
client, e.g. Claude Desktop / Cursor::

    {"mcpServers": {"edgarproof": {"command": "edgarproof", "args": ["mcp"]}}}
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from edgarproof import __version__
from edgarproof.agent.graph import ResearchAgent
from edgarproof.agent.result import RunResult
from edgarproof.api.schemas import FactOut, FactsResponse, SearchResponse
from edgarproof.api.services import AppServices, ServicesHolder
from edgarproof.errors import EdgarProofError
from edgarproof.retrieval.filters import SearchFilters

INSTRUCTIONS = (
    "EdgarProof answers questions about SEC 10-K filings with verified, span-level citations. "
    "Call list_sources first to see which companies and fiscal years are indexed. Use "
    "search_filings for raw passages, financial_facts for exact reported numbers "
    "(revenue, net_income, eps_diluted, ...), ask for a verified multi-step answer."
)


def build_mcp_server(
    services: Callable[[], AppServices], *, reload_interval_s: float = 2.0
) -> MCPServer:
    """Create the server; ``services`` is called lazily on the first tool call."""
    holder = ServicesHolder(services, interval_s=reload_interval_s)
    svc = holder.get

    def agent() -> ResearchAgent:
        s = svc()
        if s.agent is None:
            raise ToolError(s.agent_error or "No LLM configured")
        return s.agent

    server = MCPServer(name="edgarproof", version=__version__, instructions=INSTRUCTIONS)

    @server.tool(title="List indexed filings")
    def list_sources() -> dict[str, list[int]]:
        """Indexed tickers mapped to the fiscal years of their 10-K filings."""
        return svc().store.corpus()

    @server.tool(title="Search filings")
    def search_filings(
        query: str,
        tickers: list[str] | None = None,
        fiscal_years: list[int] | None = None,
        items: list[str] | None = None,
        top_k: int = 5,
    ) -> SearchResponse:
        """Hybrid BM25+vector search over 10-K sections.

        Each hit has ticker, fiscal_year, item (e.g. "7" = MD&A), source_url and a
        character span into the filing text. Filters are optional.
        """
        filters = SearchFilters(
            tickers=tickers or (), fiscal_years=fiscal_years or (), items=items or ()
        )
        hits = svc().retriever.search(query, filters=filters, top_k=max(1, min(top_k, 20)))
        return SearchResponse(query=query, hits=hits)

    @server.tool(title="Financial facts (XBRL)")
    def financial_facts(
        ticker: str, metric: str, fiscal_years: list[int] | None = None
    ) -> FactsResponse:
        """Exact annual values a company reported in its 10-K XBRL data, with provenance.

        metric is a friendly name (revenue, net_income, operating_income, eps_diluted,
        total_assets, operating_cash_flow, capital_expenditures, ...) or an XBRL
        concept such as "us-gaap:MarketableSecuritiesCurrent". Each fact carries the
        accession number and filing URL of the 10-K that first reported it.
        """
        store = svc().facts
        if store is None:
            raise ToolError("facts store not configured")
        found = store.lookup(ticker, metric, fiscal_years or [])
        if not found:
            raise ToolError(
                f"No {metric!r} facts for {ticker.upper()} (unknown metric, or run "
                "'edgarproof facts sync')."
            )
        return FactsResponse(
            ticker=ticker.upper(),
            metric=metric,
            facts=[FactOut.model_validate(f.to_dict()) for f in found],
        )

    @server.tool(title="Ask (verified answer)")
    def ask(question: str) -> RunResult:
        """Plan, retrieve, verify and answer with per-claim citations [E1].. into evidence.

        status is answered, abstained (not enough evidence) or pending_review (call
        review_run with the thread_id).
        """
        research = agent()
        try:
            return research.invoke(
                question[: svc().settings.api_max_question_chars], uuid.uuid4().hex[:12]
            )
        except EdgarProofError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(title="Review a paused run")
    def review_run(
        thread_id: str, action: Literal["approve", "reject", "edit"], answer: str | None = None
    ) -> RunResult:
        """Approve, reject or edit (with a replacement answer) a run awaiting review."""
        research = agent()
        decision: dict[str, str] = {"action": action}
        if answer is not None:
            decision["answer"] = answer
        try:
            return research.resume(thread_id, decision)
        except EdgarProofError as exc:
            raise ToolError(str(exc)) from exc

    return server
