"""MCP server (official ``mcp`` SDK, v2 ``MCPServer``) exposing Veritas as agent tools.

Tools: ``list_sources``, ``search_filings`` (no LLM needed), ``ask`` and ``review_run``
(need VERITAS_LLM_*). Start with ``veritas mcp`` (stdio) and register it in any MCP
client, e.g. Claude Desktop / Cursor::

    {"mcpServers": {"veritas": {"command": "veritas", "args": ["mcp"]}}}
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from veritas import __version__
from veritas.agent.graph import ResearchAgent
from veritas.agent.result import RunResult
from veritas.api.app import AppServices
from veritas.api.schemas import SearchResponse
from veritas.errors import VeritasError
from veritas.retrieval.filters import SearchFilters

INSTRUCTIONS = (
    "Veritas answers questions about SEC 10-K filings with verified, span-level citations. "
    "Call list_sources first to see which companies and fiscal years are indexed. Use "
    "search_filings for raw passages, ask for a verified multi-step answer."
)


def build_mcp_server(services: Callable[[], AppServices]) -> MCPServer:
    """Create the server; ``services`` is called lazily on the first tool call."""
    lock = threading.Lock()
    cache: dict[str, AppServices] = {}

    def svc() -> AppServices:
        with lock:
            if "svc" not in cache:
                cache["svc"] = services()
            return cache["svc"]

    def agent() -> ResearchAgent:
        s = svc()
        if s.agent is None:
            raise ToolError(s.agent_error or "No LLM configured")
        return s.agent

    server = MCPServer(name="veritas", version=__version__, instructions=INSTRUCTIONS)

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
        except VeritasError as exc:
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
        except VeritasError as exc:
            raise ToolError(str(exc)) from exc

    return server
