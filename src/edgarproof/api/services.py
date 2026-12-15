"""Long-lived objects shared by the HTTP API and the MCP server, with hot reload.

Kept free of web-framework imports so the MCP server does not need FastAPI.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from langgraph.checkpoint.sqlite import SqliteSaver

from edgarproof.agent.graph import ResearchAgent
from edgarproof.config import Settings
from edgarproof.errors import ConfigError
from edgarproof.facts import FactsStore
from edgarproof.indexing.store import IndexStore, index_generation
from edgarproof.retrieval.hybrid import HybridRetriever


@dataclass
class AppServices:
    """Everything the endpoints need; build with :meth:`from_settings` or inject in tests."""

    settings: Settings
    store: IndexStore
    retriever: HybridRetriever
    agent: ResearchAgent | None = None
    agent_error: str = ""
    checkpointer: SqliteSaver | None = None
    facts: FactsStore | None = None
    #: Index generation these objects were loaded from (see index_generation).
    generation: str | None = None

    def close(self) -> None:
        if self.checkpointer is not None:
            self.checkpointer.conn.close()
        if self.facts is not None:
            self.facts.close()

    @classmethod
    def from_settings(cls, settings: Settings) -> AppServices:
        from edgarproof.agent.checkpoint import sqlite_checkpointer
        from edgarproof.services import open_facts

        return cls._load(
            settings, sqlite_checkpointer(settings.checkpoint_path), open_facts(settings)
        )

    @classmethod
    def _load(
        cls, settings: Settings, checkpointer: SqliteSaver | None, facts: FactsStore | None
    ) -> AppServices:
        from edgarproof.services import make_agent, make_retriever, open_store

        generation = index_generation(settings.index_dir)
        store = open_store(settings)
        retriever = make_retriever(settings, store, top_k=5)
        try:
            agent = make_agent(settings, store, checkpointer=checkpointer, facts=facts)
            error = ""
        except ConfigError as exc:  # search still works without an LLM
            agent, error = None, str(exc)
        return cls(settings, store, retriever, agent, error, checkpointer, facts, generation)

    def reloaded(self) -> AppServices:
        """Fresh index, retriever and agent; checkpointer and facts store are shared.

        (The facts store is SQLite, so it already sees new rows without reloading.)
        """
        return self._load(self.settings, self.checkpointer, self.facts)


log = logging.getLogger("edgarproof.api")


class ServicesHolder:
    """Serves the current AppServices and hot-swaps them when the index changes.

    'edgarproof ingest' bumps the index generation in manifest.json on every persist; at
    most every interval_s seconds a request compares it with the loaded one and, if
    it changed, builds new services and swaps them in. In-flight requests keep the
    old objects (they are only dropped, never closed, since they share connections).
    A failed reload (e.g. an ingest still writing) keeps the old services and retries.
    """

    def __init__(
        self,
        factory: Callable[[], AppServices],
        *,
        interval_s: float,
        reload: Callable[[AppServices], AppServices] = AppServices.reloaded,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._factory = factory
        self._reload = reload
        self._interval = interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._current: AppServices | None = None
        self._checked = 0.0
        self.reloads = 0

    def get(self) -> AppServices:
        with self._lock:
            if self._current is None:
                svc = self._factory()
                if svc.generation is None:
                    svc.generation = index_generation(svc.settings.index_dir)
                self._current, self._checked = svc, self._clock()
                return svc
            now = self._clock()
            if self._interval > 0 and now - self._checked >= self._interval:
                self._checked = now
                self._maybe_reload()
            return self._current

    def _maybe_reload(self) -> None:
        current = self._current
        assert current is not None
        generation = index_generation(current.settings.index_dir)
        if generation is None or generation == current.generation:
            return
        try:
            fresh = self._reload(current)
        except Exception:  # keep serving the old index
            log.warning(
                "index reload failed; keeping generation %s", current.generation, exc_info=True
            )
            return
        fresh.generation = generation
        self._current = fresh
        self.reloads += 1
        log.info("reloaded index generation %s (%d chunks)", generation, len(fresh.store))

    def close(self) -> None:
        with self._lock:
            if self._current is not None:
                self._current.close()
                self._current = None
