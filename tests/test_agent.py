"""Graph-path tests for the LangGraph agent, fully offline (FakeLLM + hash embeddings)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from llama_index.core.base.llms.types import CompletionResponse

from edgarproof.agent import AgentConfig, ResearchAgent
from edgarproof.agent.graph import _Plan
from edgarproof.agent.state import AgentState, Claim, Evidence, SubQuery, merge_evidence
from edgarproof.agent.structured import (
    StructuredOutputError,
    complete_json,
    extract_json,
    metered,
    usage_from_response,
)
from edgarproof.errors import RunNotPausedError, UnknownThreadError
from edgarproof.ingestion.pipeline import Ingestor
from edgarproof.models import FakeLLM, HashEmbedding
from edgarproof.retrieval import HybridRetriever
from tests.helpers import checkpointer as sqlite_checkpointer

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
    callbacks = kwargs.pop("callbacks", ())
    agent = ResearchAgent(
        llm,
        retriever,
        AgentConfig(**kwargs),
        corpus={"EXRB": [2025]},
        checkpointer=checkpointer,
        callbacks=callbacks,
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
    assert out.status == "answered"
    assert out.answer.endswith("[E1]")
    assert "1A" in {e["item"] for e in out.evidence}
    assert out.stats.llm_calls == 4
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
    assert sum(t.startswith("retrieve") for t in out.trace) == 2
    items = {e["item"] for e in out.evidence}
    assert {"1A", "7"} <= items
    ids = [e["node_id"] for e in out.evidence]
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
    assert out.status == "answered"
    assert out.attempts == 1
    assert any(t.startswith("rewrite #1") for t in out.trace)
    assert any("gross margin revenue" in t for t in out.trace)


def test_unanswerable_path_abstains_after_budget(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, llm = make_agent(
        populated,
        embed,
        {"TASK: PLAN": [PLAN_1], "TASK: GRADE": [INSUFFICIENT]},
        max_attempts=2,
    )
    out = agent.invoke("What was EXRB's revenue in 2031?")
    assert out.status == "abstained"
    assert out.attempts == 2
    assert "could not find sufficient evidence" in out.answer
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
    assert out.status == "abstained"


def test_synthesizer_can_decline_false_premise(populated: Ingestor, embed: HashEmbedding) -> None:
    decline = json.dumps({"answerable": False, "reason": "false premise", "claims": []})
    agent, _ = make_agent(
        populated,
        embed,
        {"TASK: PLAN": [PLAN_1], "TASK: GRADE": [SUFFICIENT], "TASK: SYNTHESIZE": [decline]},
    )
    out = agent.invoke("Why did EXRB close its Taiwan factory?")
    assert out.status == "abstained"
    assert "false premise" in out.answer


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
    assert out.status == "answered"
    assert out.answer == "Supported claim. [E1]"
    assert [c["supported"] for c in out.checks] == [True, False]


def test_invalid_citations_fail_without_llm(populated: Ingestor, embed: HashEmbedding) -> None:
    bad = json.dumps({"answerable": True, "claims": [{"text": "x", "citations": ["E99"]}]})
    agent, llm = make_agent(
        populated,
        embed,
        {"TASK: PLAN": [PLAN_1], "TASK: GRADE": [SUFFICIENT], "TASK: SYNTHESIZE": [bad]},
    )
    out = agent.invoke("q")
    assert out.status == "abstained"
    assert out.checks[0]["reason"] == "missing/invalid citation"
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
    assert paused.status == "pending_review"
    assert paused.pending_review is not None
    assert paused.pending_review["checks"][1]["supported"] is False
    saved = agent.get_run("t1")
    assert saved is not None
    assert saved.status == "pending_review"
    assert saved.pending_review == paused.pending_review
    assert agent.get_run("unknown") is None

    # a brand-new process/agent can resume from the same SQLite file
    agent2, llm2 = make_agent(
        populated, embed, script, review_policy="on_failure", checkpointer=sqlite_checkpointer(db)
    )
    done = agent2.resume("t1", decision)
    assert done.status == status
    assert done.answer == answer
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
    assert agent.invoke("q", thread_id="x").status == "pending_review"
    assert agent.resume("x", {"action": "bogus"}).status == "rejected"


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


HAPPY = {
    "TASK: PLAN": [PLAN_1],
    "TASK: GRADE": [SUFFICIENT],
    "TASK: SYNTHESIZE": [SYNTH],
    "TASK: VERIFY": [VERIFY_OK],
}


def test_run_stats_account_calls_tokens_cost_and_latency(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    agent, llm = make_agent(
        populated, embed, HAPPY, input_cost_per_mtok=1.0, output_cost_per_mtok=2.0
    )
    stats = agent.invoke("Who makes EXRB's robot chassis?").stats
    assert stats.llm_calls == 4
    assert stats.tokens_estimated  # FakeLLM reports no usage -> chars/4 estimate
    assert stats.prompt_tokens >= sum(len(p) for p in llm.prompts) // 4
    assert stats.cost_usd == pytest.approx(
        (stats.prompt_tokens * 1.0 + stats.completion_tokens * 2.0) / 1e6
    )
    assert {"plan", "retrieve", "grade", "synthesize", "verify", "finalize"} <= set(stats.node_ms)
    assert stats.latency_ms >= max(stats.node_ms.values())


def test_cost_is_none_without_prices(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, _ = make_agent(populated, embed, HAPPY)
    assert agent.invoke("q").stats.cost_usd is None


def test_stream_yields_node_events_then_result(populated: Ingestor, embed: HashEmbedding) -> None:
    agent, _ = make_agent(populated, embed, HAPPY)
    events = list(agent.stream("q"))
    nodes = [e["node"] for e in events if e["event"] == "node"]
    assert nodes[0] == "plan"
    assert nodes[-1] == "finalize"
    assert events[-1]["event"] == "result"
    assert events[-1]["result"].status == "answered"
    assert all(isinstance(e["ms"], float) for e in events if e["event"] == "node")


def test_stream_reports_interrupt(
    populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    agent, _ = make_agent(
        populated,
        embed,
        HAPPY,
        review_policy="always",
        checkpointer=sqlite_checkpointer(tmp_path / "c.sqlite"),
    )
    events = list(agent.stream("q", thread_id="s1"))
    kinds = [e["event"] for e in events]
    assert "interrupt" in kinds
    assert events[-1]["result"].status == "pending_review"
    resumed = list(agent.stream_resume("s1", {"action": "approve"}))
    assert resumed[-1]["result"].status == "reviewed"


class _Recorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.chains: list[str] = []

    def on_chain_start(self, serialized: Any, inputs: Any, **kwargs: Any) -> None:
        self.chains.append(str(kwargs.get("name")))


def test_tracing_callbacks_see_every_node(populated: Ingestor, embed: HashEmbedding) -> None:
    recorder = _Recorder()
    agent, _ = make_agent(populated, embed, HAPPY, callbacks=[recorder])
    agent.invoke("q")
    assert "edgarproof.ask" in recorder.chains
    assert {"plan", "retrieve", "verify"} <= set(recorder.chains)


@pytest.mark.parametrize(
    ("raw", "kwargs", "expected"),
    [
        ({"usage": {"prompt_tokens": 11, "completion_tokens": 3}}, {}, (11, 3)),
        (None, {"prompt_tokens": 5, "completion_tokens": 2}, (5, 2)),
        (None, {}, None),
    ],
)
def test_usage_from_response(
    raw: Any, kwargs: dict[str, Any], expected: tuple[int, int] | None
) -> None:
    resp = CompletionResponse(text="x", raw=raw, additional_kwargs=kwargs)
    assert usage_from_response(resp) == expected


def test_metered_records_reported_usage() -> None:
    class _UsageLLM(FakeLLM):
        def complete(self, prompt: str, formatted: bool = False, **kw: Any) -> CompletionResponse:
            return CompletionResponse(
                text='{"sub_queries": []}',
                raw={"usage": {"prompt_tokens": 7, "completion_tokens": 1}},
            )

    with metered() as meter:
        complete_json(_UsageLLM(), "p", _Plan)
    assert (meter.calls, meter.prompt_tokens, meter.completion_tokens) == (1, 7, 1)
    assert not meter.estimated


def test_resume_rejects_unknown_and_finished_threads(
    populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    agent, _ = make_agent(
        populated, embed, HAPPY, checkpointer=sqlite_checkpointer(tmp_path / "c.sqlite")
    )
    with pytest.raises(UnknownThreadError):
        agent.resume("never-started", {"action": "approve"})
    assert agent.invoke("q", thread_id="done").status == "answered"
    with pytest.raises(RunNotPausedError):
        agent.resume("done", {"action": "approve"})


def _facts_store(tmp_path: Path) -> Any:
    from edgarproof.facts import FactsStore, parse_companyfacts

    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "companyfacts_exrb.json").read_text()
    )
    store = FactsStore(tmp_path / "facts.sqlite")
    store.replace_company("EXRB", "Example Robotics Corp.", parse_companyfacts(payload, "EXRB"))
    return store


def test_planner_routes_numeric_subquery_to_facts_tool(
    populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    plan = {
        "sub_queries": [
            {"tool": "facts", "tickers": ["EXRB"], "fiscal_years": [2025], "metrics": ["revenue"]},
            {"query": "Taiwan contract manufacturer", "tickers": ["EXRB"]},
        ]
    }
    synth = {
        "answerable": True,
        "claims": [{"text": "Revenue was $1,250 million.", "citations": ["E1"]}],
    }
    llm = FakeLLM(
        script={
            "TASK: PLAN": [json.dumps(plan)],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [json.dumps(synth)],
            "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": True}]})],
        }
    )
    with _facts_store(tmp_path) as facts:
        agent = ResearchAgent(llm, HybridRetriever(populated.store, embed), facts=facts)
        result = agent.invoke("What was EXRB revenue in FY2025?", thread_id="facts-1")
    assert result.status == "answered"
    fact = result.evidence[0]
    assert fact["kind"] == "fact"
    assert fact["item"] == "XBRL"
    assert fact["accession"] == "0009999999-26-000001"
    assert "$1,250 million" in fact["text"]
    assert any(e.get("kind", "text") == "text" for e in result.evidence[1:])
    synth_prompt = next(p for p in llm.prompts if p.startswith("TASK: SYNTHESIZE"))
    assert 'kind="fact"' in synth_prompt
    assert 'source="XBRL"' in synth_prompt
    plan_prompt = next(p for p in llm.prompts if p.startswith("TASK: PLAN"))
    assert "eps_diluted" in plan_prompt


def test_facts_tool_defaults_to_latest_years_and_falls_back_to_text(
    populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    from edgarproof.agent.state import SubQuery

    with _facts_store(tmp_path) as facts:
        agent = ResearchAgent(
            FakeLLM(),
            HybridRetriever(populated.store, embed),
            AgentConfig(facts_default_years=2),
            facts=facts,
        )
        sq = SubQuery(
            query="revenue",
            tickers=["EXRB"],
            fiscal_years=[],
            items=[],
            tool="facts",
            metrics=["revenue"],
        )
        years = [e["fiscal_year"] for e in agent.retrieve({"sub_query": sq})["evidence"]]
        assert years == [2024, 2025]
        unknown = SubQuery(
            query="Taiwan contract manufacturer",
            tickers=["EXRB"],
            fiscal_years=[],
            items=[],
            tool="facts",
            metrics=["no_such_metric"],
        )
        out = agent.retrieve({"sub_query": unknown})
        assert out["evidence"]
        assert all(e.get("kind", "text") == "text" for e in out["evidence"])
    # No facts store configured at all: also text.
    plain = ResearchAgent(FakeLLM(), HybridRetriever(populated.store, embed))
    assert plain.retrieve({"sub_query": sq})["trace"][0].startswith("retrieve")


def _ev(nid: str, query: str) -> Evidence:
    return Evidence(
        node_id=nid, query=query, score=1.0, ticker="X", fiscal_year=1, item="1",
        item_title="", accession="", source_url="", char_start=None, char_end=None, text=nid,
    )  # fmt: skip


def test_select_context_is_round_robin_across_sub_queries() -> None:
    from edgarproof.agent.graph import select_context

    evidence = [_ev(f"a{i}", "A") for i in range(4)] + [_ev(f"b{i}", "B") for i in range(4)]
    assert [e["node_id"] for e in select_context(evidence, 8)] == [e["node_id"] for e in evidence]
    picked = [e["node_id"] for e in select_context(evidence, 4)]
    assert picked == ["a0", "b0", "a1", "b1"]  # plain truncation would give a0..a3 only


def test_partial_answer_names_the_missing_parts(populated: Ingestor, embed: HashEmbedding) -> None:
    partial = json.dumps(
        {
            "answerable": True,
            "missing": ["employee headcount at year end"],
            "claims": [{"text": "EXRB uses a Taiwan contract manufacturer.", "citations": ["E1"]}],
        }
    )
    agent, _ = make_agent(populated, embed, {**HAPPY, "TASK: SYNTHESIZE": [partial]})
    out = agent.invoke("Who makes the chassis and how many employees are there?")
    assert out.status == "answered"
    assert out.answer.endswith("[E1] Not found in the evidence: employee headcount at year end.")
    assert len(out.claims) == 1


def test_prompts_ask_for_per_period_subqueries_and_partial_answers() -> None:
    from edgarproof.agent import prompts

    assert "one\n  sub-query per company and period" in prompts.PLAN
    assert "text" in prompts.PLAN and "headcount" in prompts.PLAN
    assert '"missing"' in prompts.SYNTHESIZE


def test_comparison_plan_with_per_year_filters_retrieves_each_period(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    plan = json.dumps(
        {
            "sub_queries": [
                {"query": "supplier risk", "tickers": ["EXRB"], "fiscal_years": [2025]},
                {"query": "supplier risk", "tickers": ["EXRB"], "fiscal_years": [2024]},
            ]
        }
    )
    agent, _ = make_agent(populated, embed, {**HAPPY, "TASK: PLAN": [plan]})
    out = agent.invoke("How did supplier risk change from 2024 to 2025?")
    assert sum(t.startswith("retrieve") for t in out.trace) == 2


def test_extract_json_takes_the_first_object_when_the_model_adds_a_second() -> None:
    assert extract_json('{"a": 1} {"b": 2}') == '{"a": 1}'
    assert extract_json('Sure: {"a": {"b": [1]}} done {') == '{"a": {"b": [1]}}'
    assert extract_json('{"a": 1,}') == '{"a": 1,}'  # invalid JSON is left for the repair retry


def test_normalize_plan_splits_comparisons_per_company_and_year_and_drops_guessed_items() -> None:
    from edgarproof.agent.graph import normalize_plan
    from edgarproof.agent.state import SubQuery

    wide = SubQuery(
        query="employee count", tickers=["NVDA"], fiscal_years=[2024, 2025, 2026], items=["5"]
    )
    facts = SubQuery(
        query="revenue", tickers=["NVDA", "AMD"], fiscal_years=[2025, 2026], items=[],
        tool="facts", metrics=["revenue"],
    )  # fmt: skip
    out = normalize_plan([wide, facts], "How did the employee count change?", max_sub=5)
    assert [(s["tickers"], s["fiscal_years"]) for s in out[:3]] == [
        (["NVDA"], [2024]),
        (["NVDA"], [2025]),
        (["NVDA"], [2026]),
    ]
    assert all(s["items"] == [] for s in out)
    assert out[3]["tool"] == "facts" and out[3]["tickers"] == ["NVDA", "AMD"]  # facts stay whole
    # an Item the question names is kept; too many combinations stay as one query
    named = normalize_plan([wide], "What does Item 1 say about headcount?", max_sub=2)
    assert len(named) == 1 and named[0]["items"] == ["5"]
    two = SubQuery(query="q", tickers=["A", "B"], fiscal_years=[2024, 2025], items=[])
    assert len(normalize_plan([two], "compare", max_sub=5)) == 4


def test_segment_questions_do_not_use_the_company_total_facts_tool(
    populated: Ingestor, embed: HashEmbedding, tmp_path: Path
) -> None:
    from edgarproof.agent.graph import asks_about_a_segment

    assert asks_about_a_segment(
        "By how much did Meta's Reality Labs loss from operations increase in 2024?"
    )
    assert asks_about_a_segment("What drove demand in AMD's Data Center segment in 2024?")
    assert asks_about_a_segment("How large was the operating profit of the Reality Labs segment?")
    for plain in (
        "What was Apple's total net sales in fiscal 2025?",
        "How much did NVIDIA spend on research and development in fiscal 2026?",
        "What were Disney's total revenues for fiscal 2024?",
        "What was Microsoft's net income for fiscal 2025?",
    ):
        assert not asks_about_a_segment(plain), plain

    plan = {
        "sub_queries": [
            {"tool": "facts", "tickers": ["EXRB"], "fiscal_years": [2025], "metrics": ["revenue"]}
        ]
    }
    script = {
        "TASK: PLAN": [json.dumps(plan)],
        "TASK: GRADE": [SUFFICIENT],
        "TASK: SYNTHESIZE": [SYNTH],
        "TASK: VERIFY": [VERIFY_OK],
    }
    with _facts_store(tmp_path) as facts:
        agent = ResearchAgent(
            FakeLLM(script=script), HybridRetriever(populated.store, embed), facts=facts
        )
        segment = agent.invoke("How much revenue did EXRB's Cloud segment make in FY2025?")
        total = agent.invoke("What was EXRB revenue in FY2025?")
    assert not any(e.get("kind") == "fact" for e in segment.evidence)
    assert any(e.get("kind") == "fact" for e in total.evidence)


# --- completeness check, calculator and partial answers -----------------------------------
def _evidence_item(i: int, ticker: str, text: str) -> Evidence:
    return Evidence(
        node_id=f"n{i}",
        query="q",
        score=1.0,
        ticker=ticker,
        fiscal_year=2025,
        item="8",
        item_title="Financial Statements",
        accession=f"acc-{ticker}",
        source_url="",
        char_start=0,
        char_end=len(text),
        text=text,
    )


def _complete_state(question: str, claims: list[Claim], tickers: list[str]) -> AgentState:
    evidence = [
        _evidence_item(
            0, "EXRB", "Net revenue 2,410 and 2,042 million dollars. Gross profit 1,075 and 841."
        ),
        _evidence_item(1, "ACME", "ACME net revenue 1,000; gross profit 600."),
    ]
    return AgentState(
        question=question,
        claims=claims,
        evidence=evidence,
        context_ids=["n0", "n1"],
        sub_queries=[
            SubQuery(query="q", tickers=[t], fiscal_years=[2025], items=[]) for t in tickers
        ],
    )


def test_complete_runs_requested_calculations_with_citations() -> None:
    reply = json.dumps(
        {
            "parts": [{"part": "EXRB gross margin in 2025", "answered": True}],
            "calculations": [
                {
                    "op": "ratio",
                    "label": "EXRB gross margin in 2025",
                    "a": {"value": "1,075", "source": "E1"},
                    "b": {"value": "2,410", "source": "E1"},
                },
                # an operand the evidence does not hold is rejected, not computed
                {
                    "op": "ratio",
                    "label": "made up",
                    "a": {"value": "9,999", "source": "E1"},
                    "b": {"value": "2,410", "source": "E1"},
                },
            ],
        }
    )
    verify = json.dumps(
        {"checks": [{"claim": 0, "supported": True}, {"claim": 1, "supported": True}]}
    )
    llm = FakeLLM(script={"TASK: COMPLETE": [reply], "TASK: VERIFY": [verify]})
    agent = ResearchAgent(llm, cast(Any, None), AgentConfig(), corpus={"EXRB": [2025]})
    claims = [
        Claim(text="Gross profit was 1,075 in 2025.", citations=["E1"]),
        Claim(text="Net revenue was 2,410 in 2025.", citations=["E1"]),
    ]
    state = _complete_state("What was EXRB's gross margin in 2025?", claims, ["EXRB"])
    update = agent.complete(state)
    computed = [c for c in update["claims"] if c.get("computed")]
    assert [c["text"] for c in computed] == [
        "EXRB gross margin in 2025: 44.6% (calculated as 1,075 / 2,410)"
    ]
    assert computed[0]["citations"] == ["E1"]
    assert update["missing_hint"] == []
    assert "1 rejected" in update["trace"][0]
    # computed claims are accepted by verify without asking the LLM about them
    verified = agent.verify({**state, "claims": update["claims"]})
    assert all(c["supported"] for c in verified["checks"] if c["claim"] == 2)
    assert "TASK: VERIFY" in llm.prompts[-1] and "44.6%" not in llm.prompts[-1]


def test_comparison_needs_both_companies_and_a_verdict() -> None:
    reply = json.dumps({"parts": [], "calculations": []})
    agent = ResearchAgent(
        FakeLLM(script={"TASK: COMPLETE": [reply]}),
        cast(Any, None),
        AgentConfig(),
        corpus={"EXRB": [2025], "ACME": [2025]},
    )
    claims = [Claim(text="EXRB net revenue was 2,410.", citations=["E1"])]
    state = _complete_state(
        "Which company had higher net revenue in 2025, EXRB or ACME?", claims, ["EXRB", "ACME"]
    )
    update = agent.complete(state)
    assert update["missing_hint"] == [
        "the figure for ACME",
        "an explicit verdict comparing EXRB and ACME",
    ]
    # a targeted search is planned for the company without a figure
    assert update["sub_queries"][0]["tickers"] == ["ACME"]
    assert agent.route_complete({**state, **update, "completion_round": 1}) == "retrieve_more"  # type: ignore[typeddict-item]
    # only one extra round: afterwards the answer goes to verification as it is
    assert agent.route_complete({**state, **update, "completion_round": 2}) == "verify"  # type: ignore[typeddict-item]


def test_single_part_questions_skip_the_completeness_llm_call() -> None:
    llm = FakeLLM(script={})
    agent = ResearchAgent(llm, cast(Any, None), AgentConfig(), corpus={"EXRB": [2025]})
    state = _complete_state(
        "Who makes EXRB's robot chassis?", [Claim(text="x", citations=["E1"])], ["EXRB"]
    )
    update = agent.complete(state)
    assert llm.prompts == ()
    assert update["completion_round"] == 1


def test_missing_parts_trigger_one_targeted_retrieval_and_a_second_draft(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    first = json.dumps(
        {"answerable": True, "claims": [{"text": "Net revenue was 2,410.", "citations": ["E1"]}]}
    )
    second = json.dumps(
        {
            "answerable": True,
            "claims": [
                {"text": "Net revenue was 2,410.", "citations": ["E1"]},
                {"text": "Gross profit was 1,075.", "citations": ["E1"]},
            ],
        }
    )
    missing = json.dumps(
        {"parts": [{"part": "gross profit in 2025", "answered": False, "search": "gross profit"}]}
    )
    done = json.dumps({"parts": [{"part": "gross profit in 2025", "answered": True}]})
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [first, second],
            "TASK: COMPLETE": [missing, done],
            "TASK: VERIFY": [
                json.dumps(
                    {
                        "checks": [
                            {"claim": 0, "supported": True},
                            {"claim": 1, "supported": True},
                        ]
                    }
                )
            ],
        },
    )
    out = agent.invoke("What were EXRB's net revenue and gross profit in 2025?")
    assert out.status == "answered"
    assert any(t.startswith("retrieve_more") for t in out.trace)
    assert "Gross profit was 1,075." in out.answer
    synth_prompts = [p for p in llm.prompts if "TASK: SYNTHESIZE" in p]
    assert len(synth_prompts) == 2
    assert (
        "did not answer these parts" in synth_prompts[1]
        and "gross profit in 2025" in synth_prompts[1]
    )


def test_refusal_that_quotes_the_evidence_is_retried_as_a_partial_answer(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    refusal = json.dumps(
        {
            "answerable": False,
            "reason": "The evidence lists net revenue of 2,410 but it is not clearly the total.",
        }
    )
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [
                json.dumps(
                    {"sub_queries": [{"query": "net revenue gross profit", "tickers": ["EXRB"]}]}
                )
            ],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [refusal, SYNTH],
            "TASK: VERIFY": [VERIFY_OK],
        },
    )
    out = agent.invoke("Who makes EXRB's robot chassis?")
    assert out.status == "answered"
    synth_prompts = [p for p in llm.prompts if "TASK: SYNTHESIZE" in p]
    assert len(synth_prompts) == 2
    assert "A first attempt declined" in synth_prompts[1]


def test_refusal_without_quoted_figures_still_abstains(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    refusal = json.dumps(
        {"answerable": False, "reason": "Nothing about the other company is in the filings."}
    )
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [refusal, SYNTH],
        },
    )
    out = agent.invoke("Did EXRB or Initech have the higher margin in 2025?")
    assert out.status == "abstained"
    assert sum("TASK: SYNTHESIZE" in p for p in llm.prompts) == 1


def test_figure_detection_ignores_bare_years() -> None:
    from edgarproof.agent.graph import figures_in, reason_quotes_evidence

    assert figures_in("In fiscal 2026 the total was $713,163 million") == {"713163"}
    assert not reason_quotes_evidence("No data for fiscal 2026.", "fiscal 2026 revenue 1,000")
    assert reason_quotes_evidence("only 1,000 is shown", "fiscal 2026 revenue 1,000")


def test_self_computed_percentages_are_recognised() -> None:
    from edgarproof.agent.graph import uncited_percentages

    texts = {"E1": "Operating income 1,200; revenue 4,800; up 12% from last year"}
    assert uncited_percentages(Claim(text="The margin was 25.1%.", citations=["E1"]), texts)
    assert not uncited_percentages(Claim(text="It rose 12%.", citations=["E1"]), texts)
    assert not uncited_percentages(Claim(text="Revenue was 4,800.", citations=["E1"]), texts)


def test_a_calculation_answers_the_part_it_was_requested_for() -> None:
    from edgarproof.agent.graph import covers

    claim = "ACME's operating margin in fiscal 2026: 60.4% (calculated as 1,200 / 4,800)"
    assert covers(claim, "ACME's operating margin in fiscal 2026")
    assert not covers(claim, "ACME's data center revenue in fiscal 2026")


def test_exhausted_grading_that_quotes_the_evidence_still_synthesizes(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    insufficient = json.dumps(
        {"sufficient": False, "reason": "Net revenue of 2,410 is listed but not confirmed."}
    )
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [
                json.dumps(
                    {"sub_queries": [{"query": "net revenue gross profit", "tickers": ["EXRB"]}]}
                )
            ],
            "TASK: GRADE": [insufficient],
            "TASK: SYNTHESIZE": [SYNTH],
            "TASK: VERIFY": [VERIFY_OK],
        },
        max_attempts=0,
    )
    out = agent.invoke("Who makes EXRB's robot chassis?")
    assert out.status == "answered"
    assert any("TASK: SYNTHESIZE" in p for p in llm.prompts)


# --- partial-answer retries must not answer for a company that has no data ------------------
CORPUS_TICKERS = {"AAPL": [2025], "PEP": [2025], "WMT": [2026], "CVX": [2025]}


def test_missing_named_entities_finds_companies_outside_the_corpus() -> None:
    from edgarproof.agent.graph import missing_named_entities

    q = "Did PepsiCo or Keurig Dr Pepper have the higher operating margin in 2025?"
    assert missing_named_entities(q, CORPUS_TICKERS, set(), "PepsiCo operating profit") == [
        "Keurig Dr Pepper"
    ]
    assert missing_named_entities(
        "Which company had the higher gross margin, Walmart or Target?", CORPUS_TICKERS, set(), ""
    ) == ["Target"]
    # both companies indexed: nothing missing
    assert (
        missing_named_entities(
            "Which company had higher revenue, Apple or PepsiCo?", CORPUS_TICKERS, set(), ""
        )
        == []
    )
    # not a comparison: not checked
    assert (
        missing_named_entities("What was Exxon Mobil's production?", CORPUS_TICKERS, set(), "")
        == []
    )
    # a mention of the name inside another company's filing does not cover it
    assert missing_named_entities(
        "Did PepsiCo or Keurig Dr Pepper have the higher margin?",
        CORPUS_TICKERS,
        set(),
        "PepsiCo competes with Keurig Dr Pepper",
    ) == ["Keurig Dr Pepper"]


def test_partial_answer_retry_is_skipped_when_a_compared_company_has_no_data(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    refusal = json.dumps(
        {"answerable": False, "reason": "Only EXRB data is present, cash of $1.07 billion."}
    )
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [refusal, SYNTH],
        },
    )
    out = agent.invoke("Did EXRB or Keurig Dr Pepper have the higher net revenue in 2025?")
    assert out.status == "abstained"
    assert sum("TASK: SYNTHESIZE" in p for p in llm.prompts) == 1


def test_exhausted_grading_retry_is_skipped_when_a_compared_company_has_no_data(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    insufficient = json.dumps(
        {"sufficient": False, "reason": "Cash of $1.07 billion is listed but not confirmed."}
    )
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [insufficient],
            "TASK: SYNTHESIZE": [SYNTH],
            "TASK: VERIFY": [VERIFY_OK],
        },
        max_attempts=0,
    )
    out = agent.invoke("Which had higher net revenue, EXRB or Keurig Dr Pepper?")
    assert out.status == "abstained"
    assert not any("TASK: SYNTHESIZE" in p for p in llm.prompts)


def test_partial_answer_retry_still_runs_when_both_compared_companies_are_known(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    refusal = json.dumps(
        {"answerable": False, "reason": "Only revenue data is present, cash of $1.07 billion."}
    )
    agent, llm = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [refusal, SYNTH],
            "TASK: COMPLETE": [json.dumps({"parts": [], "calculations": []})],
            "TASK: VERIFY": [VERIFY_OK],
        },
    )
    # No company outside the corpus is named, so the retry is allowed.
    out = agent.invoke("Which was higher for EXRB in 2025, net revenue or gross profit?")
    assert out.status == "answered"
    assert sum("TASK: SYNTHESIZE" in p for p in llm.prompts) == 2
    assert any("retried for a partial answer" in t for t in out.trace)


def test_answer_that_substitutes_dollar_sales_for_a_unit_count_abstains(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    substituted = json.dumps(
        {
            "answerable": True,
            "claims": [
                {
                    "text": "EXRB sold robot units that generated 2,410 in net revenue in 2025.",
                    "citations": ["E1"],
                }
            ],
        }
    )
    agent, _ = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [substituted],
            "TASK: COMPLETE": [json.dumps({"parts": [], "calculations": []})],
            "TASK: VERIFY": [VERIFY_OK],
        },
    )
    out = agent.invoke("How many robot units did EXRB sell in 2025?")
    assert out.status == "abstained"
    assert "number of robot units" in out.answer
    assert any("requested count" in t for t in out.trace)


def test_real_count_answer_is_kept(populated: Ingestor, embed: HashEmbedding) -> None:
    counted = json.dumps(
        {
            "answerable": True,
            "claims": [
                {"text": "EXRB had 2,410 employees in 2025.", "citations": ["E1"]},
            ],
        }
    )
    agent, _ = make_agent(
        populated,
        embed,
        {
            "TASK: PLAN": [PLAN_1],
            "TASK: GRADE": [SUFFICIENT],
            "TASK: SYNTHESIZE": [counted],
            "TASK: COMPLETE": [json.dumps({"parts": [], "calculations": []})],
            "TASK: VERIFY": [VERIFY_OK],
        },
    )
    out = agent.invoke("How many employees did EXRB have in 2025?")
    assert out.status == "answered"


def test_completeness_catches_a_part_the_model_marked_answered() -> None:
    # the model says every part is answered, but the draft leaves out the second clause
    reply = json.dumps(
        {
            "parts": [{"part": "employees", "answered": True}],
            "calculations": [],
        }
    )
    agent = ResearchAgent(
        FakeLLM(script={"TASK: COMPLETE": [reply]}),
        cast(Any, None),
        AgentConfig(),
        corpus={"EXRB": [2025]},
    )
    claims = [Claim(text="EXRB had 2,410 employees at the end of 2025.", citations=["E1"])]
    state = _complete_state(
        "How many employees did EXRB have at the end of 2025, and how much did its "
        "services revenue grow that year?",
        claims,
        ["EXRB"],
    )
    update = agent.complete(state)
    assert any("services revenue grow" in h for h in update["missing_hint"])
    assert agent.route_complete({**state, **update}) == "retrieve_more"  # type: ignore[typeddict-item]


def test_completeness_catches_a_missing_date_in_a_when_and_where_question() -> None:
    reply = json.dumps({"parts": [], "calculations": []})
    agent = ResearchAgent(
        FakeLLM(script={"TASK: COMPLETE": [reply]}),
        cast(Any, None),
        AgentConfig(),
        corpus={"EXRB": [2025]},
    )
    claims = [Claim(text="The trial begins in the district court of Example.", citations=["E1"])]
    state = _complete_state(
        "When and where is the first trial against EXRB scheduled to begin?", claims, ["EXRB"]
    )
    update = agent.complete(state)
    assert "when (the date)" in update["missing_hint"]


def test_completeness_finds_items_that_grew_but_are_not_named() -> None:
    reply = json.dumps({"parts": [], "calculations": []})
    agent = ResearchAgent(
        FakeLLM(script={"TASK: COMPLETE": [reply]}),
        cast(Any, None),
        AgentConfig(),
        corpus={"EXRB": [2025]},
    )
    table = (
        "The following table shows net sales by category for 2025, 2024 and 2023:\n"
        "2025 Change 2024 Change 2023\nRobots 1,500 20 % 1,250 5 % 1,190\n"
        "Drones 910 9 % 835 3 % 811\nTotal net sales 2,410 15 % 2,085 4 % 2,001"
    )
    state = _complete_state(
        "Which product categories grew in 2025, and by how much did each of them grow?",
        [Claim(text="Drones net sales grew by 9% in 2025.", citations=["E1"])],
        ["EXRB"],
    )
    state["evidence"][0]["text"] = table
    update = agent.complete(state)
    assert any("Robots" in h for h in update["missing_hint"])


# --- coverage comes from the corpus index, not from mentions in other filings --------------
FILING_NAMES = {
    "AAPL": "Apple Inc.",
    "MSFT": "MICROSOFT CORP",
    "CVX": "CHEVRON CORP",
    "WMT": "Walmart Inc.",
    "GOOGL": "Alphabet Inc.",
    "COST": "COSTCO WHOLESALE CORP /NEW",
}


def test_company_outside_the_corpus_is_missing_even_if_another_filing_mentions_it() -> None:
    from edgarproof.agent.graph import missing_named_entities

    q = "Which company had higher total revenue in 2025, Chevron or Exxon Mobil?"
    corpus = {t: [2025] for t in FILING_NAMES}
    assert missing_named_entities(q, corpus, {"CVX"}, "", FILING_NAMES) == ["Exxon Mobil"]
    assert missing_named_entities(
        q, corpus, {"CVX"}, "Chevron competes with Exxon Mobil in refining", FILING_NAMES
    ) == ["Exxon Mobil"]


def test_corpus_filing_names_identify_companies_without_an_alias_list() -> None:
    from edgarproof.agent.graph import missing_named_entities

    corpus = {t: [2025] for t in FILING_NAMES}
    assert (
        missing_named_entities(
            "Which had higher revenue, Apple or Microsoft?", corpus, set(), "", FILING_NAMES
        )
        == []
    )
    assert (
        missing_named_entities(
            "Which had higher revenue, Costco or Walmart?", corpus, set(), "", FILING_NAMES
        )
        == []
    )
    # a company is covered when the corpus holds its own filings, under any ticker
    assert (
        missing_named_entities(
            "Did Walmart or Keurig Dr Pepper have higher revenue?",
            {"XYZ": [2025], "WMT": [2025]},
            set(),
            "",
            {"XYZ": "Keurig Dr Pepper Inc.", "WMT": "Walmart Inc."},
        )
        == []
    )


def test_between_dates_is_not_a_company_comparison() -> None:
    from edgarproof.agent.graph import missing_named_entities

    q = (
        "According to its fiscal 2026 10-K, how did Walmart's ownership of Flipkart change "
        "between January 2023 and January 2024?"
    )
    assert missing_named_entities(q, {"WMT": [2026]}, set(), "", {"WMT": "Walmart Inc."}) == []


def test_trace_records_claims_and_verification_reasons(
    populated: Ingestor, embed: HashEmbedding
) -> None:
    from edgarproof.agent.graph import trace_claims

    lines = trace_claims("synthesize", [{"text": "a  b", "citations": ["E1", "E2"]}])
    assert lines == ["synthesize claim 0: a b [E1, E2]"]
    agent = ResearchAgent(
        FakeLLM(
            script={
                "TASK: PLAN": [PLAN_1],
                "TASK: GRADE": [SUFFICIENT],
                "TASK: SYNTHESIZE": [SYNTH],
                "TASK: VERIFY": [
                    json.dumps(
                        {"checks": [{"claim": 0, "supported": False, "reason": "not in passage"}]}
                    )
                ],
            }
        ),
        HybridRetriever(populated.store, embed),
    )
    out = agent.invoke("Supply risk?")
    assert any(t.startswith("retrieve ") and "; top: " in t for t in out.trace)
    assert any(t.startswith("synthesize claim ") for t in out.trace)
    dropped = [t for t in out.trace if t.startswith("verify claim") and "DROPPED" in t]
    assert dropped and "not in passage" in dropped[0]


def test_completeness_trace_lists_claims_and_does_not_report_kept_claims_as_dropped() -> None:
    reply = json.dumps(
        {
            "parts": [{"part": "EXRB gross margin in 2025", "answered": True}],
            "calculations": [
                {
                    "op": "ratio",
                    "label": "EXRB gross margin in 2025",
                    "a": {"value": "1,075", "source": "E1"},
                    "b": {"value": "2,410", "source": "E1"},
                }
            ],
        }
    )
    agent = ResearchAgent(
        FakeLLM(script={"TASK: COMPLETE": [reply]}),
        cast(Any, None),
        AgentConfig(),
        corpus={"EXRB": [2025]},
    )
    claims = [
        Claim(text="Gross profit was 1,075 in 2025.", citations=["E1"]),
        Claim(text="Net revenue was 2,410 in 2025.", citations=["E1"]),
    ]
    update = agent.complete(
        _complete_state("What was EXRB's gross margin in 2025?", claims, ["EXRB"])
    )
    assert sum(t.startswith("complete claim") for t in update["trace"]) == 3
    assert not any(t.startswith("complete dropped") for t in update["trace"])


# --- a comparison naming a company outside the corpus is not answered partially ----------
def _finalize_state(question: str, claims: list[Claim]) -> AgentState:
    state = _complete_state(question, claims, ["EXRB"])
    state["checks"] = [{"claim": i, "supported": True, "reason": "ok"} for i in range(len(claims))]
    return state


def _corpus_agent() -> ResearchAgent:
    return ResearchAgent(
        FakeLLM(),
        cast(Any, None),
        AgentConfig(),
        corpus={"EXRB": [2025], "ACME": [2025]},
        corpus_companies={"EXRB": "Example Robotics Inc.", "ACME": "Acme Corp"},
    )


def test_finalize_abstains_when_a_compared_company_is_outside_the_corpus() -> None:
    state = _finalize_state(
        "Which company had higher net revenue in 2025, EXRB or Globex Industries?",
        [Claim(text="EXRB's net revenue in 2025 was 2,410 million dollars.", citations=["E1"])],
    )
    out = _corpus_agent().finalize(state)
    assert out["status"] == "abstained"
    assert "Globex Industries" in out["answer"]
    assert any("outside the corpus" in t for t in out["trace"])


def test_finalize_keeps_a_comparison_between_corpus_companies() -> None:
    state = _finalize_state(
        "Which company had higher net revenue in 2025, EXRB or ACME?",
        [
            Claim(
                text="EXRB's net revenue in 2025 was 2,410 million dollars, higher than ACME's "
                "1,000 million dollars.",
                citations=["E1", "E2"],
            )
        ],
    )
    out = _corpus_agent().finalize(state)
    assert out["status"] == "answered"


def test_finalize_outside_corpus_check_needs_a_known_corpus() -> None:
    state = _finalize_state(
        "Which company had higher net revenue in 2025, EXRB or Globex Industries?",
        [Claim(text="EXRB's net revenue in 2025 was 2,410 million dollars.", citations=["E1"])],
    )
    agent = ResearchAgent(FakeLLM(), cast(Any, None), AgentConfig())
    assert agent.finalize(state)["status"] == "answered"
