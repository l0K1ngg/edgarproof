"""HTTP API tests (in-process TestClient, FakeLLM, hash embeddings; no network)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from edgarproof.agent import AgentConfig, ResearchAgent
from edgarproof.api import AppServices, create_app
from edgarproof.config import Settings
from edgarproof.ingestion.pipeline import Ingestor
from edgarproof.models import FakeLLM, HashEmbedding
from edgarproof.retrieval import HybridRetriever
from tests.helpers import checkpointer as sqlite_checkpointer

PLAN = json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer", "tickers": ["EXRB"]}]})
SYNTH = json.dumps(
    {
        "answerable": True,
        "claims": [
            {"text": "A Taiwan contract manufacturer.", "citations": ["E1"]},
            {"text": "Invented claim.", "citations": ["E1"]},
        ],
    }
)


def _script(verify_ok: bool) -> dict[str, list[str]]:
    checks = [{"claim": 0, "supported": True}, {"claim": 1, "supported": verify_ok}]
    return {
        "TASK: PLAN": [PLAN],
        "TASK: GRADE": [json.dumps({"sufficient": True})],
        "TASK: SYNTHESIZE": [SYNTH],
        "TASK: VERIFY": [json.dumps({"checks": checks})],
    }


def _services(
    settings: Settings,
    populated: Ingestor,
    embed: HashEmbedding,
    tmp_path: Path,
    *,
    with_agent: bool = True,
    verify_ok: bool = True,
) -> AppServices:
    retriever = HybridRetriever(populated.store, embed, top_k=5)
    agent = None
    if with_agent:
        agent = ResearchAgent(
            FakeLLM(script=_script(verify_ok)),
            retriever,
            AgentConfig(review_policy="on_failure"),
            corpus=populated.store.corpus(),
            checkpointer=sqlite_checkpointer(tmp_path / "ckpt.sqlite"),
        )
    error = "" if with_agent else "No LLM configured. Set EDGARPROOF_LLM_BASE_URL ..."
    return AppServices(settings, populated.store, retriever, agent, error)


@pytest.fixture
def client(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> Iterator[TestClient]:
    app = create_app(settings, services=_services(settings, populated, embed, tmp_path))
    with TestClient(app) as c:
        yield c


def _sse(body: str) -> list[tuple[str, Any]]:
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_health_and_sources(client: TestClient) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["chunks"] > 0
    assert health["vector_backend"] == "lancedb"
    assert health["llm_configured"] is True
    assert client.get("/v1/sources").json() == {"EXRB": [2025]}


def test_search_with_filters(client: TestClient) -> None:
    res = client.post(
        "/v1/search", json={"query": "Taiwan contract manufacturer", "items": ["1A"], "top_k": 3}
    )
    assert res.status_code == 200, res.text
    hits = res.json()["hits"]
    assert 0 < len(hits) <= 3
    assert {h["item"] for h in hits} == {"1A"}
    assert client.post("/v1/search", json={"query": "x", "mode": "bm25"}).status_code == 200
    assert client.post("/v1/search", json={"query": "x", "top_k": 0}).status_code == 422
    assert client.post("/v1/search", json={"query": ""}).status_code == 422


def test_ask_returns_verified_answer_with_stats(client: TestClient) -> None:
    body = client.post("/v1/ask", json={"question": "Who makes the chassis?"}).json()
    assert body["status"] == "answered"
    assert body["answer"].count("[E1]") == 2
    assert body["evidence"][0]["char_start"] is not None
    assert body["stats"]["llm_calls"] == 4
    assert body["stats"]["latency_ms"] > 0


def test_ask_stream_emits_node_events_then_result(client: TestClient) -> None:
    with client.stream("POST", "/v1/ask/stream", json={"question": "q", "thread_id": "s-1"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = _sse(r.read().decode())
    kinds = [k for k, _ in events]
    assert kinds[0] == "start"
    assert events[0][1] == {"thread_id": "s-1"}
    nodes = [d["node"] for k, d in events if k == "node"]
    assert nodes[0] == "plan"
    assert "verify" in nodes
    assert kinds[-1] == "result"
    assert events[-1][1]["status"] == "answered"


def test_review_flow(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    svc = _services(settings, populated, embed, tmp_path, verify_ok=False)
    with TestClient(create_app(settings, services=svc)) as c:
        paused = c.post("/v1/ask", json={"question": "q", "thread_id": "r-1"}).json()
        assert paused["status"] == "pending_review"
        assert paused["pending_review"]["checks"][1]["supported"] is False
        assert c.get("/v1/runs/r-1").json()["status"] == "pending_review"
        done = c.post("/v1/runs/r-1/resume", json={"action": "edit", "answer": "Edited."})
        assert done.json()["status"] == "reviewed"
        assert done.json()["answer"] == "Edited."
        again = c.post("/v1/runs/r-1/resume", json={"action": "approve"})
        assert again.status_code == 409
        assert c.get("/v1/runs/nope").status_code == 404
        bad = c.post("/v1/runs/r-1/resume", json={"action": "delete"})
        assert bad.status_code == 422


def test_ask_without_llm_is_503_but_search_works(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    svc = _services(settings, populated, embed, tmp_path, with_agent=False)
    with TestClient(create_app(settings, services=svc)) as c:
        assert c.get("/health").json()["llm_configured"] is False
        res = c.post("/v1/ask", json={"question": "q"})
        assert res.status_code == 503
        assert "No LLM configured" in res.json()["detail"]
        assert c.post("/v1/search", json={"query": "Taiwan"}).status_code == 200


def test_api_key_and_limits(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    secured = settings.model_copy(
        update={"api_key": SecretStr("s3cret"), "api_max_question_chars": 10}
    )
    svc = _services(secured, populated, embed, tmp_path)
    with TestClient(create_app(secured, services=svc)) as c:
        assert c.get("/health").status_code == 200  # liveness stays open
        assert c.post("/v1/search", json={"query": "x"}).status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert c.post("/v1/search", json={"query": "x"}, headers=wrong).status_code == 401
        ok = {"Authorization": "Bearer s3cret"}
        assert c.post("/v1/search", json={"query": "x"}, headers=ok).status_code == 200
        long_q = c.post("/v1/ask", json={"question": "x" * 11}, headers=ok)
        assert long_q.status_code == 422
        bad_thread = c.post("/v1/ask", json={"question": "q", "thread_id": "../x"}, headers=ok)
        assert bad_thread.status_code == 422


def test_openapi_documents_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/v1/search", "/v1/ask", "/v1/ask/stream", "/v1/runs/{thread_id}"} <= set(
        paths
    )


def _with_facts(svc: AppServices, tmp_path: Path) -> AppServices:
    from edgarproof.facts import FactsStore, parse_companyfacts

    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "companyfacts_exrb.json").read_text()
    )
    svc.facts = FactsStore(tmp_path / "facts.sqlite")
    svc.facts.replace_company("EXRB", "Example Robotics Corp.", parse_companyfacts(payload, "EXRB"))
    return svc


def test_facts_endpoint(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    svc = _with_facts(_services(settings, populated, embed, tmp_path), tmp_path)
    with TestClient(create_app(settings, services=svc)) as c:
        assert c.get("/health").json()["facts"] == 8
        res = c.get(
            "/v1/facts", params={"ticker": "exrb", "metric": "revenue", "fiscal_year": 2025}
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ticker"] == "EXRB"
        (fact,) = body["facts"]
        assert fact["value"] == 1.2505e9
        assert fact["display"] == "$1,250 million"
        assert fact["accession"] == "0009999999-26-000001"
        assert fact["source_url"].endswith("-index.htm")
        assert c.get("/v1/facts", params={"ticker": "EXRB", "metric": "nope"}).json()["facts"] == []
        assert c.get("/v1/facts", params={"ticker": "EXRB"}).status_code == 422
    assert svc.facts is not None
    svc.facts.close()
    svc.facts = None
    with TestClient(create_app(settings, services=svc)) as c:
        assert c.get("/v1/facts", params={"ticker": "X", "metric": "revenue"}).status_code == 503


def test_rate_limit_returns_429_with_retry_after(
    settings: Settings, populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    limited = settings.model_copy(update={"api_rate_limit_per_minute": 2})
    svc = _services(limited, populated, embed, tmp_path, with_agent=False)
    with TestClient(create_app(limited, services=svc)) as c:
        assert c.get("/v1/sources").status_code == 200
        assert c.get("/v1/sources").status_code == 200
        blocked = c.get("/v1/sources")
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1
        assert c.get("/health").status_code == 200  # liveness is never limited
        rotated = c.get("/v1/sources", headers={"Authorization": "Bearer other"})
        assert rotated.status_code == 429  # rotating tokens does not bypass the limit


def test_token_bucket_refills() -> None:
    from edgarproof.api.ratelimit import TokenBucketLimiter, retry_after_header

    now = [0.0]
    limiter = TokenBucketLimiter(60, clock=lambda: now[0], max_keys=2)
    for _ in range(60):
        assert limiter.acquire("a") == 0
    wait = limiter.acquire("a")
    assert wait == pytest.approx(1.0)
    assert retry_after_header(wait) == "1"
    now[0] += 1.0
    assert limiter.acquire("a") == 0
    assert limiter.acquire("b") == 0
    assert limiter.acquire("c") == 0  # prunes to stay within max_keys
    assert len(limiter._buckets) <= 2
    with pytest.raises(ValueError, match="positive"):
        TokenBucketLimiter(0)


def test_hot_reload_picks_up_new_filings(
    settings: Settings, populated: Ingestor, sample_html: str, sample_source: Any
) -> None:
    from edgarproof.api.services import ServicesHolder
    from edgarproof.indexing.store import index_generation

    now = [0.0]
    holder = ServicesHolder(
        lambda: AppServices.from_settings(settings), interval_s=1.0, clock=lambda: now[0]
    )
    svc = holder.get()
    assert svc.store.corpus() == {"EXRB": [2025]}
    assert svc.generation == index_generation(settings.index_dir)
    # Another process ingests a second filing and persists the index.
    newer = dataclasses.replace(sample_source, fiscal_year=2026, accession="0009999999-27-000001")
    populated.ingest_html(sample_html, newer)
    populated.finalize()
    assert holder.get() is svc  # within the check interval: no reload
    now[0] += 1.5
    fresh = holder.get()
    assert fresh is not svc
    assert fresh.store.corpus() == {"EXRB": [2025, 2026]}
    assert fresh.checkpointer is svc.checkpointer
    assert holder.reloads == 1
    now[0] += 1.5
    assert holder.get() is fresh  # unchanged generation
    holder.close()


def test_failed_reload_keeps_serving(
    settings: Settings, populated: Ingestor, tmp_path: Path
) -> None:
    from edgarproof.api.services import ServicesHolder

    def boom(_: AppServices) -> AppServices:
        raise RuntimeError("half-written index")

    now = [0.0]
    holder = ServicesHolder(
        lambda: AppServices.from_settings(settings),
        interval_s=1.0,
        reload=boom,
        clock=lambda: now[0],
    )
    svc = holder.get()
    populated.store.persist()  # new generation
    now[0] += 2
    assert holder.get() is svc
    assert holder.reloads == 0
    holder.close()
