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
        """List which companies and fiscal years are indexed and searchable.

        Call this first, before search_filings, financial_facts or ask, to check
        coverage: only the returned tickers/years can be answered about, and an
        empty result means no filings have been ingested yet. Read-only, no
        arguments, no LLM or network access needed.

        Returns a mapping of ticker symbol to the sorted fiscal years of its
        indexed 10-K filings, e.g. {"AAPL": [2023, 2024, 2025]}.
        """
        return svc().store.corpus()

    @server.tool(title="Search filings")
    def search_filings(
        query: str,
        tickers: list[str] | None = None,
        fiscal_years: list[int] | None = None,
        items: list[str] | None = None,
        top_k: int = 5,
    ) -> SearchResponse:
        """Search indexed 10-K text for passages matching a query (hybrid BM25+vector).

        Use for raw evidence: quotes, risk factors, segment descriptions, or to
        locate where a topic is discussed. Prefer financial_facts for exact
        reported numbers and ask for a verified, cited answer instead of
        synthesizing one from hits yourself. Read-only; no LLM needed.

        Args:
            query: Natural-language or keyword query, e.g. "supply chain risks".
            tickers: Optional ticker filter, e.g. ["AAPL", "MSFT"]; omit to
                search every indexed company.
            fiscal_years: Optional fiscal-year filter, e.g. [2024, 2025];
                omit for all indexed years.
            items: Optional 10-K item filter as strings, e.g. ["1A"] for Risk
                Factors or ["7"] for MD&A; omit for all sections.
            top_k: Number of hits to return, 1-20 (clamped), default 5.

        Returns the query and ranked hits; each hit carries ticker,
        fiscal_year, item, the passage text, source_url, and the character
        span (start/end offsets) of the passage in the filing text, so every
        quote can be checked against the original filing.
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
        """Get exact annual financial values a company reported in 10-K XBRL data.

        Use whenever a question needs a precise reported number (revenue,
        profit, EPS, assets, cash flow): values come straight from XBRL tags,
        never from LLM estimation or text extraction. Do not use for narrative
        content (use search_filings) or multi-part analysis (use ask).
        Read-only; no LLM needed. Raises an error if the metric is unknown or
        no facts are synced for the ticker.

        Args:
            ticker: Company ticker symbol, e.g. "AAPL" (case-insensitive).
            metric: Friendly name — revenue, net_income, operating_income,
                eps_diluted, total_assets, operating_cash_flow,
                capital_expenditures, etc. — or a raw XBRL concept such as
                "us-gaap:MarketableSecuritiesCurrent".
            fiscal_years: Optional years to return, e.g. [2023, 2024]; omit
                for every synced year.

        Returns the ticker, metric, and one fact per fiscal year with its
        value, unit, and provenance: the accession number and filing URL of
        the 10-K that first reported it.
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
        """Answer a question about indexed 10-K filings with verified citations.

        Runs a multi-step agent: plans, retrieves passages and XBRL facts,
        verifies every claim against its source span, then answers with
        per-claim citations [E1], [E2], ... into the evidence list. Use for
        analytical or multi-part questions ("How did margins change and why?");
        prefer financial_facts for a single exact number and search_filings
        for raw passages. Requires an LLM configured via EDGARPROOF_LLM_*;
        slower and costlier than the other tools. The question is truncated
        to the configured maximum length.

        Args:
            question: The full question in natural language, naming the
                company/ticker and period when relevant.

        Returns a run result whose status is "answered" (answer plus cited
        evidence), "abstained" (insufficient evidence in the index — do not
        fill the gap from general knowledge), or "pending_review" (paused
        for human approval; call review_run with the returned thread_id).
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
        """Resume an ask run that paused for human review (status pending_review).

        Only call this with a thread_id returned by ask; it has no effect on
        completed or unknown runs. This is the one mutating tool: it finalizes
        or discards the paused answer, so confirm the decision with the user
        before calling. Requires the same LLM configuration as ask.

        Args:
            thread_id: Identifier from the pending_review result of ask.
            action: "approve" to accept the drafted answer, "reject" to
                discard it, or "edit" to replace it with your own text.
            answer: Replacement answer text; required for "edit", ignored
                otherwise.

        Returns the finalized run result with its status and, when approved
        or edited, the final answer and its citations.
        """
        research = agent()
        decision: dict[str, str] = {"action": action}
        if answer is not None:
            decision["answer"] = answer
        try:
            return research.resume(thread_id, decision)
        except EdgarProofError as exc:
            raise ToolError(str(exc)) from exc

    return server
