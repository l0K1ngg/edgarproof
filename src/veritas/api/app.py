"""FastAPI app: search, ask (JSON or SSE stream), human review / resume, health.

Run with ``veritas serve`` (uvicorn). Heavy objects (index, models, agent) are built once
at startup and shared; endpoints are sync, so FastAPI runs them in its threadpool and the
event loop never blocks on retrieval or LLM calls.
"""

from __future__ import annotations

import secrets
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langgraph.checkpoint.sqlite import SqliteSaver

from veritas import __version__
from veritas.agent.graph import ResearchAgent
from veritas.agent.result import RunResult
from veritas.agent.structured import StructuredOutputError
from veritas.api.schemas import AskRequest, Health, ResumeRequest, SearchRequest, SearchResponse
from veritas.config import Settings
from veritas.errors import ConfigError, RunNotPausedError, UnknownThreadError, VeritasError
from veritas.indexing.store import IndexStore
from veritas.retrieval.hybrid import HybridRetriever


@dataclass
class AppServices:
    """Everything the endpoints need; build with :meth:`from_settings` or inject in tests."""

    settings: Settings
    store: IndexStore
    retriever: HybridRetriever
    agent: ResearchAgent | None = None
    agent_error: str = ""
    checkpointer: SqliteSaver | None = None

    def close(self) -> None:
        if self.checkpointer is not None:
            self.checkpointer.conn.close()

    @classmethod
    def from_settings(cls, settings: Settings) -> AppServices:
        from veritas.agent.checkpoint import sqlite_checkpointer
        from veritas.services import make_agent, make_retriever, open_store

        store = open_store(settings)
        retriever = make_retriever(settings, store, top_k=5)
        checkpointer = sqlite_checkpointer(settings.checkpoint_path)
        try:
            agent = make_agent(settings, store, checkpointer=checkpointer)
            error = ""
        except ConfigError as exc:  # search still works without an LLM
            agent, error = None, str(exc)
        return cls(settings, store, retriever, agent, error, checkpointer)


# --- dependencies ------------------------------------------------------------------------
_bearer = HTTPBearer(auto_error=False)


def get_services(request: Request) -> AppServices:
    services: AppServices = request.app.state.services
    return services


ServicesDep = Annotated[AppServices, Depends(get_services)]


def authorize(
    request: Request,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    """Require ``Authorization: Bearer <VERITAS_API_KEY>`` when a key is configured."""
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
v1 = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])


@meta.get("/health", response_model=Health)
def health(s: ServicesDep) -> Health:
    """Liveness and configuration (never requires the API key)."""
    return Health(
        version=__version__,
        chunks=len(s.store),
        vector_backend=s.store.backend.name,
        llm_configured=s.agent is not None,
        detail=s.agent_error,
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
    except VeritasError as exc:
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


async def _veritas_error(_: Request, exc: Exception) -> JSONResponse:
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
        app.state.services = services or AppServices.from_settings(settings)
        yield
        if owned:
            app.state.services.close()
        del app.state.services

    app = FastAPI(
        title="Veritas",
        version=__version__,
        summary="Auditable agentic RAG over SEC filings: every claim cites a character span.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    if settings.api_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api_cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )
    app.add_exception_handler(StructuredOutputError, _llm_error)
    app.add_exception_handler(VeritasError, _veritas_error)
    app.include_router(meta)
    app.include_router(v1)
    return app
