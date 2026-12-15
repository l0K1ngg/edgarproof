"""Graph-path tests for the LangGraph agent, fully offline (FakeLLM + hash embeddings)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from veritas.agent import AgentConfig, ResearchAgent
from veritas.agent.checkpoint import sqlite_checkpointer
from veritas.agent.graph import _Plan
from veritas.agent.state import Evidence, merge_evidence
from veritas.agent.structured import StructuredOutputError, complete_json, extract_json
from veritas.ingestion.pipeline import Ingestor
from veritas.models import FakeLLM, HashEmbedding
from veritas.retrieval import HybridRetriever

PLAN_1 = json.dumps(
    {"sub_queries": [{"query": "Taiwan contract manufacturer supply chain", "tickers": ["EXRB"]}]}
)
PLAN_2 = json.dumps(
    {
        "sub_queries": [
            {"query": "Taiwan contract manufacturer", "tickers": ["EXRB"], "items": ["1A"]},
            {"query": "total net revenue increased", "tickers": ["EXRB"], "items": ["7"]},
        ]
    }
)
SUFFICIENT = json.dumps({"sufficient": True, "reason": "ok"})
INSUFFICIENT = json.dumps(
    {"sufficient": False, "reason": "missing", "rewrites": [{"query": "gross margin revenue"}]}
)
SYNTH = json.dumps(
    {
        "answerable": True,
        "claims": [
            {
                "text": "EXRB depends on a single contract manufacturer in Taiwan.",
                "citations": ["E1"],
            }
        ],
    }
)
SYNTH_2 = json.dumps(
    {
        "answerable": True,
        "claims": [
            {"text": "Supported claim.", "citations": ["E1"]},
            {"text": "Unsupported claim.", "citations": ["E1"]},
        ],
    }
)
VERIFY_OK = json.dumps({"checks": [{"claim": 0, "supported": True, "reason": "entailed"}]})
VERIFY_MIXED = json.dumps(
    {
        "checks": [
            {"claim": 0, "supported": True, "reason": "entailed"},
            {"claim": 1, "supported": False, "reason": "not in evidence"},
        ]
    }
)


def make_agent(
    populated: Ingestor,
    embed: HashEmbedding,
    script: dict[str, list[str]],
    **kwargs: Any,
) -> tuple[ResearchAgent, FakeLLM]:
    llm = FakeLLM(script=script)
    retriever = HybridRetriever(populated.store, embed, top_k=5)
    checkpointer = kwargs.pop("checkpointer", None)
    agent = ResearchAgent(
        llm,
        retriever,
        AgentConfig(**kwargs),
        corpus={"EXRB": [2025]},
        checkpointer=checkpointer,
    )
    return agent, llm


def test_happy_path(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [SYNTH],
            "TASK: VERIFY": [VERIFY_OK],
        },
    )
    out = agent.invoke("Who makes EXRB's robot chassis?")
    assert out["status"] == "answered"
    assert out["answer"].endswith("[E1]")
    assert "1A" in {e["item"] for e in out["evidence"]}
    assert out["llm_calls"] == 4
    assert "EXRB" in llm.prompts[0]  # corpus is shown to the planner
    # retrieved text is fenced as untrusted data
    assert '<evidence id="E1"' in llm.prompts[1]


def test_parallel_fan_out_merges_evidence(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, _ = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_2],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [SYNTH],
            "TASK: VERIFY": [VERIFY_OK],
        },
    )
    out = agent.invoke("Supply risk and revenue growth?")
    assert sum(t.startswith("retrieve") for t in out["trace"]) == 2
    items = {e["item"] for e in out["evidence"]}
    assert {"1A", "7"} <= items
    ids = [e["node_id"] for e in out["evidence"]]
    assert len(ids) == len(set(ids))


def test_retry_path_rewrites_then_answers(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, _ = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [INSUFFICIENT, SUFFICIENT],
            "TASK: SYNTHESIZE": [SYNTH],
            "TASK: VERIFY": [VERIFY_OK],
        },
    )
    out = agent.invoke("question")
    assert out["status"] == "answered"
    assert out["attempts"] == 1
    assert any(t.startswith("rewrite #1") for t in out["trace"])
    assert any("gross margin revenue" in t for t in out["trace"])


def test_unanswerable_path_abstains_after_budget(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, llm = make_agent(
        populated,
        embed,
        {"TASK: PLAN": [PLAN_1], "TASK: GRADE": [INSUFFICIENT]},
        max_attempts=2,
    )
    out = agent.invoke("What was EXRB's revenue in 2031?")
    assert out["status"] == "abstained"
    assert out["attempts"] == 2
    assert "could not find sufficient evidence" in out["answer"]
    assert not any("TASK: SYNTHESIZE" in p for p in llm.prompts)


def test_unknown_company_abstains_without_llm_grading(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    plan = json.dumps({"sub_queries": [{"query": "revenue", "tickers": ["NOPE"]}]})
    agent, _ = make_agent(
        populated,
        embed,
        {"TASK: PLAN": [plan], "TASK: GRADE": [INSUFFICIENT]},
        max_attempts=1,
    )
    out = agent.invoke("What is NOPE Corp's revenue?")
    # first round: filter matches nothing -> rewrite retries unfiltered -> grader says no
    assert out["status"] == "abstained"


def test_synthesizer_can_decline_false_premise(populated: Ingestor, embed: HashEmbedding) -> None:
    decline = json.dumps({"answerable": False, "reason": "false premise", "claims": []})
    agent, _ = make_agent(
        populated,
        embed,
        {"TASK: PLAN": [PLAN_1], "TASK: GRADE": [SUFFICIENT], "TASK: SYNTHESIZE": [decline]},
    )
    out = agent.invoke("Why did EXRB close its Taiwan factory?")
    assert out["status"] == "abstained"
    assert "false premise" in out["answer"]


def test_unsupported_claims_are_dropped(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, _ = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [SYNTH_2],
            "TASK: VERIFY": [VERIFY_MIXED],
        },
    )
    out = agent.invoke("q")
    assert out["status"] == "answered"
    assert out["answer"] == "Supported claim. [E1]"
    assert [c["supported"] for c in out["checks"]] == [True, False]


def test_invalid_citations_fail_without_llm(populated: Ingestor, embed: HashEmbedding) -> None:
    bad = json.dumps({"answerable": True, "claims": [{"text": "x", "citations": ["E99"]}]})
    agent, llm = make_agent(
        populated,
        embed,
        {"TASK: PLAN": [PLAN_1], "TASK: GRADE": [SUFFICIENT], "TASK: SYNTHESIZE": [bad]},
    )
    out = agent.invoke("q")
    assert out["status"] == "abstained"
    assert out["checks"][0]["reason"] == "missing/invalid citation"
    assert not any("TASK: VERIFY" in p for p in llm.prompts)


@pytest.mark.parametrize(
    ("decision", "status", "answer"),
    [
        ({"action": "approve"}, "reviewed", "Supported claim. [E1] Unsupported claim. [E1]"),
        ({"action": "reject"}, "rejected", ""),
        ({"action": "edit", "answer": "Edited."}, "reviewed", "Edited."),
    ],
)
def test_interrupt_and_resume_from_sqlite(
    populated: Ingestor,
    embed: HashEmbedding,
    tmp_path: Path,
    decision: dict[str, str],
    status: str,
    answer: str,
) -> None:
    db = tmp_path / "ckpt.sqlite"
    script = {
        "TASK: PLAN": [PLAN_1],
        "TASK: GRADE": [SUFFICIENT],
        "TASK: SYNTHESIZE": [SYNTH_2],
        "TASK: VERIFY": [VERIFY_MIXED],
    }
    agent, _ = make_agent(
        populated, embed, script, review_policy="on_failure", checkpointer=sqlite_checkpointer(db)
    )
    paused = agent.invoke("q", thread_id="t1")
    assert "status" not in paused
    (pending,) = paused["__interrupt__"]
    assert pending.value["checks"][1]["supported"] is False

    # a brand-new process/agent can resume from the same SQLite file
    agent2, llm2 = make_agent(
        populated, embed, script, review_policy="on_failure", checkpointer=sqlite_checkpointer(db)
    )
    done = agent2.resume("t1", decision)
    assert done["status"] == status
    assert done["answer"] == answer
    assert llm2.prompts == ()  # resuming does not re-run earlier nodes


def test_review_always_interrupts_even_when_verified(
    populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    agent, _ = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [SYNTH],
            "TASK: VERIFY": [VERIFY_OK],
        },
        review_policy="always",
        checkpointer=sqlite_checkpointer(tmp_path / "c.sqlite"),
    )
    assert "__interrupt__" in agent.invoke("q", thread_id="x")
    assert agent.resume("x", {"action": "bogus"})["status"] == "rejected"


def test_structured_output_repair_and_failure() -> None:
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == '{"a": 1}'
    llm = FakeLLM(responses=["not json", '{"sub_queries": []}'])
    plan, calls = complete_json(llm, "p", _Plan)
    assert calls == 2
    assert plan.sub_queries == []
    assert "invalid" in llm.prompts[1]
    with pytest.raises(StructuredOutputError):
        complete_json(FakeLLM(responses=["nope"]), "p", _Plan)


def test_merge_evidence_dedupes_and_keeps_best_score() -> None:
    def ev(nid: str, score: float) -> Evidence:
        return Evidence(
            node_id=nid, query="q", score=score, ticker="X", fiscal_year=1, item="1",
            item_title="", accession="", source_url="", char_start=None, char_end=None, text="",
        )  # fmt: skip

    merged = merge_evidence([ev("a", 0.1), ev("b", 0.2)], [ev("a", 0.5), ev("c", 0.3)])
    assert [e["node_id"] for e in merged] == ["a", "b", "c"]
    assert merged[0]["score"] == 0.5
