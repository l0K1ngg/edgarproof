"""FastAPI app: search, ask (JSON or SSE stream), human review / resume, health.

Run with ``edgarproof serve`` (uvicorn). Heavy objects (index, models, agent) are built once
at startup and shared; endpoints are sync, so FastAPI runs them in its threadpool and the
event loop never blocks on retrieval or LLM calls.
"""

from __future__ import annotations

import secrets
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent

from edgarproof import __version__
from edgarproof.agent.graph import ResearchAgent
from edgarproof.agent.result import RunResult
from edgarproof.agent.structured import StructuredOutputError
from edgarproof.api.ratelimit import TokenBucketLimiter, retry_after_header
from edgarproof.api.schemas import (
    AskRequest,
    FactOut,
    FactsResponse,
    Health,
    ResumeRequest,
    SearchRequest,
    SearchResponse,
)
from edgarproof.api.services import AppServices, ServicesHolder
from edgarproof.config import Settings
from edgarproof.errors import EdgarProofError, RunNotPausedError, UnknownThreadError
from edgarproof.retrieval.hybrid import HybridRetriever

# --- dependencies ------------------------------------------------------------------------
_bearer = HTTPBearer(auto_error=False)


def get_services(request: Request) -> AppServices:
    holder: ServicesHolder = request.app.state.services
    return holder.get()


ServicesDep = Annotated[AppServices, Depends(get_services)]


def authorize(
    request: Request,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """Require ``Authorization: Bearer <EDGARPROOF_API_KEY>`` when a key is configured."""
    settings: Settings = request.app.state.settings
    expected = settings.api_key.get_secret_value() if settings.api_key else None
    if expected is None:
        return
    given = creds.credentials if creds else ""
    if not secrets.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def rate_limit(request: Request) -> None:
    """Token bucket per client IP; 429 with Retry-After when exhausted.

    Keyed by IP, not by the Authorization header: without EDGARPROOF_API_KEY any token
    is accepted, so per-token buckets could be bypassed by rotating tokens. Behind a
    reverse proxy all clients share the proxy's IP; rate-limit at the proxy instead.
    """
    limiter: TokenBucketLimiter | None = request.app.state.limiter
    if limiter is None:
        return
    wait = limiter.acquire(request.client.host if request.client else "unknown")
    if wait > 0:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "rate limit exceeded",
            headers={"Retry-After": retry_after_header(wait)},
        )


def _agent(s: AppServices) -> ResearchAgent:
    if s.agent is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, s.agent_error)
    return s.agent


def _check_question(s: AppServices, question: str) -> None:
    limit = s.settings.api_max_question_chars
    if len(question) > limit:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"question longer than {limit} characters"
        )


def _new_thread() -> str:
    return uuid.uuid4().hex[:12]


# --- routes ------------------------------------------------------------------------------
meta = APIRouter(tags=["meta"])
v1 = APIRouter(prefix="/v1", dependencies=[Depends(authorize), Depends(rate_limit)])


@meta.get("/health", response_model=Health)
def health(s: ServicesDep) -> Health:
    """Liveness and configuration (never requires the API key)."""
    return Health(
        version=__version__,
        chunks=len(s.store),
        vector_backend=s.store.backend.name,
        llm_configured=s.agent is not None,
        detail=s.agent_error,
        index_generation=s.generation,
        facts=s.facts.count() if s.facts is not None else 0,
    )


@v1.get("/sources", tags=["retrieval"])
def sources(s: ServicesDep) -> dict[str, list[int]]:
    """Indexed tickers and their fiscal years."""
    return s.store.corpus()


@v1.post("/search", response_model=SearchResponse, tags=["retrieval"])
def search(req: SearchRequest, s: ServicesDep) -> SearchResponse:
    """Hybrid (or BM25 / vector) search with metadata filters; no LLM needed."""
    retriever = s.retriever
    if req.mode != retriever.mode:
        retriever = HybridRetriever(
            s.store,
            retriever.embed_model,
            mode=req.mode,
            top_k=req.top_k,
            candidate_k=retriever.candidate_k,
            rrf_k=retriever.rrf_k,
        )
    hits = retriever.search(req.query, filters=req.to_search_filters(), top_k=req.top_k)
    return SearchResponse(query=req.query, hits=hits)


@v1.get("/facts", response_model=FactsResponse, tags=["retrieval"])
def facts(
    s: ServicesDep,
    ticker: Annotated[str, Query(min_length=1, max_length=10)],
    metric: Annotated[str, Query(min_length=1, max_length=200)],
    fiscal_year: Annotated[list[int] | None, Query()] = None,
) -> FactsResponse:
    """Annual XBRL facts (e.g. metric=revenue or us-gaap:Assets) with provenance; no LLM."""
    if s.facts is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "facts store not configured")
    found = s.facts.lookup(ticker, metric, fiscal_year or [])
    return FactsResponse(
        ticker=ticker.upper(),
        metric=metric,
        facts=[FactOut.model_validate(f.to_dict()) for f in found],
    )


@v1.post("/ask", response_model=RunResult, tags=["agent"])
def ask(req: AskRequest, s: ServicesDep) -> RunResult:
    """Run the agent to completion (or until it pauses for human review)."""
    _check_question(s, req.question)
    return _agent(s).invoke(req.question, thread_id=req.thread_id or _new_thread())


@v1.post("/ask/stream", response_class=EventSourceResponse, tags=["agent"])
def ask_stream(req: AskRequest, s: ServicesDep) -> Iterator[ServerSentEvent]:
    """Server-sent events: ``start``, one ``node`` per graph step, ``interrupt``, ``result``."""
    _check_question(s, req.question)
    agent = _agent(s)
    thread_id = req.thread_id or _new_thread()
    yield ServerSentEvent(event="start", data={"thread_id": thread_id})
    try:
        for event in agent.stream(req.question, thread_id=thread_id):
            yield _sse(event)
    except EdgarProofError as exc:
        yield ServerSentEvent(event="error", data={"detail": str(exc)})


@v1.get("/runs/{thread_id}", response_model=RunResult, tags=["agent"])
def get_run(thread_id: str, s: ServicesDep) -> RunResult:
    """Saved state of a run, including a pending review request."""
    run = _agent(s).get_run(thread_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"unknown thread {thread_id!r}")
    return run


@v1.post("/runs/{thread_id}/resume", response_model=RunResult, tags=["agent"])
def resume(thread_id: str, req: ResumeRequest, s: ServicesDep) -> RunResult:
    """Approve, reject or edit a run paused for human review."""
    return _agent(s).resume(thread_id, req.decision())


def _sse(event: dict[str, Any]) -> ServerSentEvent:
    kind = str(event["event"])
    payload = {k: v for k, v in event.items() if k != "event"}
    if isinstance(payload.get("result"), RunResult):
        payload = payload["result"].model_dump(mode="json")
    return ServerSentEvent(event=kind, data=payload)


async def _llm_error(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": f"LLM output error: {exc}"}, status_code=502)


async def _edgarproof_error(_: Request, exc: Exception) -> JSONResponse:
    code = 400
    if isinstance(exc, UnknownThreadError):
        code = 404
    elif isinstance(exc, RunNotPausedError):
        code = 409
    return JSONResponse({"detail": str(exc)}, status_code=code)


def create_app(settings: Settings | None = None, *, services: AppServices | None = None) -> FastAPI:
    """Build the app. Pass ``services`` to inject dependencies (tests, embedding)."""
    settings = settings or (services.settings if services else Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = services is None
        holder = ServicesHolder(
            (lambda: services) if services else (lambda: AppServices.from_settings(settings)),
            interval_s=settings.api_reload_interval_s,
        )
        holder.get()  # load eagerly so the first request is fast
        app.state.services = holder
        yield
        if owned:
            holder.close()
        del app.state.services

    app = FastAPI(
        title="EdgarProof",
        version=__version__,
        summary="Auditable agentic RAG over SEC filings: every claim cites a character span.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.limiter = (
        TokenBucketLimiter(settings.api_rate_limit_per_minute)
        if settings.api_rate_limit_per_minute
        else None
    )
    if settings.api_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api_cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )
    app.add_exception_handler(StructuredOutputError, _llm_error)
    app.add_exception_handler(EdgarProofError, _edgarproof_error)
    app.include_router(meta)
    app.include_router(v1)
    return app
