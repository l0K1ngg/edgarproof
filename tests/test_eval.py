"""Offline tests for the evaluation harness (metrics, dataset checks, runners, CLI)."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any, cast

import pytest
from typer.testing import CliRunner

from edgarproof.agent import AgentConfig, ResearchAgent
from edgarproof.cli import app
from edgarproof.eval.dataset import (
    GoldEvidence,
    GoldFilters,
    GoldQuestion,
    QuestionType,
    load_dataset,
    save_dataset,
    verify_dataset,
)
from edgarproof.eval.generation import evaluate_generation, generation_markdown
from edgarproof.eval.metrics import Span, mean_metrics, overlaps, question_metrics
from edgarproof.eval.retrieval import evaluate_retrieval, retrieval_markdown
from edgarproof.ingestion.pipeline import FilingSource, Ingestor
from edgarproof.models import FakeLLM, HashEmbedding
from edgarproof.retrieval import HybridRetriever

FIXTURE = Path(__file__).parent / "fixtures" / "sample_10k.htm"


def test_overlap_rule() -> None:
    gold = Span("a", 100, 200)
    assert overlaps(Span("a", 0, 160), gold)
    assert not overlaps(Span("a", 0, 120), gold)  # only 20 chars
    assert not overlaps(Span("b", 0, 1000), gold)
    assert overlaps(Span("a", 0, 105), Span("a", 100, 104))  # short gold: full cover


def test_question_metrics() -> None:
    gold = [Span("a", 100, 200), Span("a", 1000, 1100)]
    ranked = [Span("a", 5000, 5600), Span("a", 90, 400), Span("a", 900, 1200)]
    m = question_metrics(ranked, gold, n_relevant=2, k=3)
    assert m["recall"] == 1.0
    assert m["full_hit"] == 1.0
    assert m["mrr"] == pytest.approx(0.5)
    assert 0 < m["ndcg"] < 1
    m1 = question_metrics(ranked, gold, n_relevant=2, k=2)
    assert m1["recall"] == 0.5
    assert m1["full_hit"] == 0.0
    assert m1["hit"] == 1.0
    perfect = question_metrics([Span("a", 90, 400)], [Span("a", 100, 200)], 1, 5)
    assert perfect["ndcg"] == pytest.approx(1.0)
    assert mean_metrics([{"x": 1.0}, {"x": 0.0}]) == {"x": 0.5}


def _gold(populated: Ingestor, source: FilingSource) -> list[GoldQuestion]:
    text = populated.text_path(source.accession).read_text()
    quote = "single contract manufacturer located in Taiwan"
    start = text.index(quote)
    ev = GoldEvidence(
        ticker="EXRB", fiscal_year=2025, item="1A", accession=source.accession,
        quote=quote, char_start=start, char_end=start + len(quote),
    )  # fmt: skip
    return [
        GoldQuestion(
            id="q1",
            type="single_hop",
            question="Which contract manufacturer in Taiwan supplies the robot chassis?",
            answer="A single contract manufacturer in Taiwan.",
            evidence=[ev],
            filters=GoldFilters(tickers=["EXRB"], fiscal_years=[2025]),
        ),
        GoldQuestion(
            id="q2",
            type="unanswerable",
            question="What was EXRB revenue in 2031?",
            answer="Not answerable.",
            answerable=False,
        ),
    ]


def test_dataset_roundtrip_and_verification(
    populated: Ingestor, sample_source: FilingSource, tmp_path: Path
) -> None:
    qs = _gold(populated, sample_source)
    path = tmp_path / "g.jsonl"
    save_dataset(qs, path)
    loaded = load_dataset(path)
    assert loaded == qs
    assert verify_dataset(loaded, populated.filings_dir) == []
    bad = loaded[0].model_copy(deep=True)
    bad.evidence[0].char_start += 1
    assert "!= quote" in verify_dataset([bad], populated.filings_dir)[0]
    wrong_item = loaded[0].model_copy(deep=True)
    wrong_item.evidence[0].item = "7"
    assert "not 7" in verify_dataset([wrong_item], populated.filings_dir)[0]


def test_retrieval_eval_runs_all_modes(
    populated: Ingestor, sample_source: FilingSource, embed: HashEmbedding
) -> None:
    qs = _gold(populated, sample_source)

    def factory(mode: str) -> HybridRetriever:
        return HybridRetriever(populated.store, embed, mode=mode, top_k=10)  # type: ignore[arg-type]

    res = evaluate_retrieval(populated.store, factory, qs, ["bm25", "vector", "hybrid"], ks=[1, 5])
    assert res["n_questions"] == 1  # unanswerable questions are excluded
    for mode in ("bm25", "hybrid"):
        assert res["modes"][mode]["summary"]["@5"]["hit"] == 1.0
    assert 0.0 <= res["modes"]["vector"]["summary"]["@5"]["recall"] <= 1.0
    md = retrieval_markdown(res, "t")
    assert "| hybrid |" in md
    assert "single_hop" in md


def test_generation_eval_with_fake_llm(
    populated: Ingestor, sample_source: FilingSource, embed: HashEmbedding
) -> None:
    qs = _gold(populated, sample_source)
    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True}), json.dumps({"sufficient": False})],
        "TASK: SYNTHESIZE": [
            json.dumps({"answerable": True, "claims": [{"text": "Taiwan.", "citations": ["E1"]}]})
        ],
        "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": True}]})],
        "TASK: JUDGE": [json.dumps({"score": 1}), json.dumps({"score": 1})],
    }
    llm = FakeLLM(script=script)
    agent = ResearchAgent(
        llm, HybridRetriever(populated.store, embed, top_k=5), AgentConfig(max_attempts=0)
    )
    res = evaluate_generation(agent, llm, qs)
    rows = {r["id"]: r for r in res["per_question"]}
    assert rows["q1"]["status"] == "answered"
    assert rows["q2"]["status"] == "abstained"
    s = res["summary"]
    assert s["accuracy"] == 1.0
    assert s["correct_abstention_rate"] == 1.0
    assert s["false_abstention_rate"] == 0.0
    assert s["claim_support_rate"] == 1.0
    assert "accuracy" in generation_markdown(res, "t")


def test_cli_eval_and_ask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    populated: Ingestor,
    sample_source: FilingSource,
) -> None:
    runner = CliRunner()
    monkeypatch.setenv("EDGARPROOF_EMBED_PROVIDER", "hash")
    data = str(tmp_path / "d")
    res = runner.invoke(
        app,
        ["--data-dir", data, "ingest-file", str(FIXTURE), "--ticker", "EXRB",
         "--fiscal-year", "2025", "--accession", sample_source.accession],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    ds = tmp_path / "golden.jsonl"
    save_dataset(_gold(populated, sample_source), ds)

    res = runner.invoke(app, ["--data-dir", data, "eval", "check-dataset", "--dataset", str(ds)])
    assert res.exit_code == 0, res.output
    assert "verified" in res.output

    out = tmp_path / "results"
    res = runner.invoke(
        app,
        ["--data-dir", data, "eval", "retrieval", "--dataset", str(ds), "--modes",
         "bm25,hybrid", "--out", str(out), "--filters"],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    saved = json.loads((out / "retrieval_filtered.json").read_text())
    assert set(saved["modes"]) == {"bm25", "hybrid"}
    assert (out / "retrieval_filtered.md").exists()

    # generation/ask need an LLM: a clean error without one
    res = runner.invoke(app, ["--data-dir", data, "ask", "Who makes the chassis?"])
    assert res.exit_code == 1
    assert "No LLM configured" in res.output

    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True})],
        "TASK: SYNTHESIZE": [
            json.dumps({"answerable": True, "claims": [{"text": "Taiwan.", "citations": ["E1"]}]})
        ],
        "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": False}]})],
    }
    monkeypatch.setattr("edgarproof.services.build_llm", lambda _s: FakeLLM(script=script))
    res = runner.invoke(
        app, ["--data-dir", data, "ask", "Who makes the chassis?", "--thread", "t9"]
    )
    assert res.exit_code == 0, res.output
    assert "Human review required" in res.output
    res = runner.invoke(
        app, ["--data-dir", data, "resume", "t9", "--action", "edit", "--answer", "Taiwan CM."]
    )
    assert res.exit_code == 0, res.output
    assert "Taiwan CM." in res.output
    assert "reviewed" in res.output


def test_cli_eval_generation_runs_once_an_llm_is_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    populated: Ingestor,
    sample_source: FilingSource,
) -> None:
    """`edgarproof eval generation` end to end with a scripted LLM standing in for a real one."""
    runner = CliRunner()
    monkeypatch.setenv("EDGARPROOF_EMBED_PROVIDER", "hash")
    data = str(tmp_path / "d")
    res = runner.invoke(
        app,
        ["--data-dir", data, "ingest-file", str(FIXTURE), "--ticker", "EXRB",
         "--fiscal-year", "2025", "--accession", sample_source.accession],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    ds = tmp_path / "golden.jsonl"
    save_dataset(_gold(populated, sample_source), ds)

    res = runner.invoke(app, ["--data-dir", data, "eval", "generation", "--dataset", str(ds)])
    assert res.exit_code == 1
    assert "No LLM configured" in res.output

    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True})],
        "TASK: SYNTHESIZE": [
            json.dumps({"answerable": True, "claims": [{"text": "Taiwan.", "citations": ["E1"]}]})
        ],
        "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": True}]})],
        "TASK: JUDGE": [json.dumps({"score": 1, "reason": "matches"})],
    }
    fake = FakeLLM(script=script)
    monkeypatch.setattr("edgarproof.services.build_llm", lambda _s: fake)
    monkeypatch.setattr("edgarproof.models.build_llm", lambda _s: fake)
    out = tmp_path / "results"
    res = runner.invoke(
        app,
        ["--data-dir", data, "eval", "generation", "--dataset", str(ds), "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    saved = json.loads((out / "generation.json").read_text())
    assert saved["summary"]["n"] == 2
    assert saved["summary"]["mean_llm_calls"] > 0
    assert saved["summary"]["mean_tokens"] > 0
    assert isinstance(saved["per_question"][0]["citation_hit"], bool)
    assert (out / "generation.md").exists()


def test_numeric_match_accepts_any_scale_and_rounding() -> None:
    from edgarproof.eval.dataset import GoldNumeric
    from edgarproof.eval.generation import numeric_match

    gold = GoldNumeric(
        metric="revenue",
        concept="us-gaap:Revenues",
        value=416_161_000_000.0,
        unit="USD",
        text_value="416,161",
        accession="0000320193-25-000079",
    )
    assert numeric_match("Net sales were $416,161 million.", gold)
    assert numeric_match("Revenue reached $416.2 billion in fiscal 2025.", gold)
    assert numeric_match("Total: 416161000000 USD", gold)
    assert not numeric_match("Revenue was $391.0 billion.", gold)
    assert not numeric_match("I cannot find this.", gold)
    eps = gold.model_copy(update={"value": 7.46, "unit": "USD/shares", "text_value": "7.46"})
    assert numeric_match("Diluted EPS was $7.46.", eps)
    assert not numeric_match("Diluted EPS was $6.08.", eps)


def test_stratified_sample_is_deterministic_and_covers_types() -> None:
    from edgarproof.eval.generation import stratified_sample

    qs = [_q(f"s{i:02d}", "single_hop") for i in range(40)] + [
        _q(f"u{i:02d}", "unanswerable") for i in range(4)
    ]
    a = stratified_sample(qs, 10, min_per_type=3)
    assert a == stratified_sample(qs, 10, min_per_type=3)
    assert sum(q.type == "unanswerable" for q in a) == 3
    assert sum(q.type == "single_hop" for q in a) == 9
    assert [q.id for q in a] == sorted(q.id for q in a)


def _q(qid: str, qtype: QuestionType) -> GoldQuestion:
    return GoldQuestion.model_construct(id=qid, type=qtype, question=qid, answer="")


def test_abstaining_on_an_answerable_question_is_wrong_even_if_the_judge_says_ok(
    populated: Ingestor, sample_source: FilingSource, embed: HashEmbedding
) -> None:
    qs = _gold(populated, sample_source)[:1]
    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True})],
        "TASK: SYNTHESIZE": [json.dumps({"answerable": False, "claims": []})],
        "TASK: JUDGE": [json.dumps({"score": 1})],
    }
    agent = ResearchAgent(
        FakeLLM(script=script),
        HybridRetriever(populated.store, embed, top_k=5),
        AgentConfig(max_attempts=0),
    )
    res = evaluate_generation(agent, FakeLLM(script=script), qs)
    row = res["per_question"][0]
    assert row["status"] == "abstained"
    assert row["correct"] == 0
    assert row["judge_reason"] == "abstained on an answerable question"


def _row(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "x",
        "type": "single_hop",
        "answerable": True,
        "status": "answered",
        "correct": 1,
        "value_match": None,
        "tools": ["text"],
        "citation_hit": True,
        "claims_supported": 1,
        "claims_checked": 1,
        "llm_calls": 1,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "cost_usd": None,
        "latency_s": 1.0,
        "error": "",
        "judge_reason": "ok",
        "answer": "a",
    }
    base.update(kw)
    return base


def test_rescore_fixes_legacy_judged_abstentions_and_citation_skips_fact_answers() -> None:
    from edgarproof.eval.generation import rescore_rows, summarize_generation

    rows = [
        _row(id="a", status="abstained"),
        _row(id="b", answerable=False, status="abstained"),
        _row(id="c", type="numeric", tools=["fact"], citation_hit=False, value_match=True),
        _row(id="d"),
    ]
    fixed = rescore_rows(rows)
    assert [r["correct"] for r in fixed] == [0, 1, 1, 1]
    assert fixed[0]["judge_reason"] == "abstained on an answerable question"
    s = summarize_generation(fixed)
    assert s["accuracy"] == 0.75
    assert s["citation_hit_rate"] == 1.0  # the fact-grounded answer is excluded


class _SlowAgent:
    """Hangs on one question and answers the rest, like a stalled LLM server."""

    def __init__(self, hang_on: str | None = None) -> None:
        self.hang_on = hang_on
        self.asked: list[str] = []

    def invoke(self, question: str) -> Any:
        from edgarproof.agent.result import RunResult

        self.asked.append(question)
        if question == self.hang_on:
            time.sleep(5)
        return RunResult(status="abstained", reason="stub", answer="I could not find it.")


def test_question_timeout_becomes_an_error_row_and_the_run_continues(
    populated: Ingestor, sample_source: FilingSource
) -> None:
    qs = _gold(populated, sample_source)
    agent = cast(ResearchAgent, _SlowAgent(hang_on=qs[0].question))
    judge = FakeLLM(script={"TASK: JUDGE": [json.dumps({"score": 1})]})
    start = time.perf_counter()
    res = evaluate_generation(agent, judge, qs, question_timeout_s=0.2)
    assert time.perf_counter() - start < 3
    first, second = res["per_question"]
    assert first["status"] == "error" and first["error"].startswith("TimeoutError")
    assert first["correct"] == 0
    assert second["error"] == "" and res["summary"]["errors"] == 1


def test_resume_keeps_finished_rows_and_retries_errors(
    populated: Ingestor, sample_source: FilingSource, tmp_path: Path
) -> None:
    from edgarproof.eval.generation import load_progress

    qs = _gold(populated, sample_source)
    judge = FakeLLM(script={"TASK: JUDGE": [json.dumps({"score": 1})]})
    first = evaluate_generation(cast(ResearchAgent, _SlowAgent()), judge, qs[:1])["per_question"][0]
    failed = {**first, "id": qs[1].id, "error": "TimeoutError: x", "status": "error"}
    path = tmp_path / "g.progress.jsonl"
    path.write_text(json.dumps(first) + "\n" + json.dumps(failed) + "\n" + '{"id": "half')
    done = load_progress(path)
    assert list(done) == [qs[0].id]  # the error row and the torn last line are not kept
    agent = _SlowAgent()
    res = evaluate_generation(cast(ResearchAgent, agent), judge, qs, done=done)
    assert agent.asked == [qs[1].question]  # only the unfinished question ran
    assert [r["id"] for r in res["per_question"]] == [q.id for q in qs]
    assert res["per_question"][0] is done[qs[0].id]
    assert res["summary"]["n"] == len(qs)


def test_cli_generation_resume_continues_an_interrupted_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    populated: Ingestor,
    sample_source: FilingSource,
) -> None:
    runner = CliRunner()
    monkeypatch.setenv("EDGARPROOF_EMBED_PROVIDER", "hash")
    data = str(tmp_path / "d")
    res = runner.invoke(
        app,
        ["--data-dir", data, "ingest-file", str(FIXTURE), "--ticker", "EXRB",
         "--fiscal-year", "2025", "--accession", sample_source.accession],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    ds = tmp_path / "golden.jsonl"
    qs = _gold(populated, sample_source)
    save_dataset(qs, ds)
    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True})],
        "TASK: SYNTHESIZE": [
            json.dumps({"answerable": True, "claims": [{"text": "Taiwan.", "citations": ["E1"]}]})
        ],
        "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": True}]})],
        "TASK: JUDGE": [json.dumps({"score": 1, "reason": "matches"})],
    }
    fake = FakeLLM(script=script)
    monkeypatch.setattr("edgarproof.services.build_llm", lambda _s: fake)
    monkeypatch.setattr("edgarproof.models.build_llm", lambda _s: fake)
    out = tmp_path / "results"
    args = ["--data-dir", data, "eval", "generation", "--dataset", str(ds), "--out", str(out)]
    assert runner.invoke(app, args).exit_code == 0
    full = json.loads((out / "generation.json").read_text())
    kept = full["per_question"][0]
    # simulate a run that died after question 1, mid-write of question 2
    (out / "generation.progress.jsonl").write_text(json.dumps(kept) + "\n" + '{"id": "q')
    before = sum("TASK: PLAN" in p for p in fake.prompts)
    res = runner.invoke(app, [*args, "--resume"])
    assert res.exit_code == 0, res.output
    assert "resuming: 1 of 2" in res.output
    assert sum("TASK: PLAN" in p for p in fake.prompts) - before == 1  # only question 2 re-ran
    resumed = json.loads((out / "generation.json").read_text())
    assert resumed["per_question"][0] == kept
    assert resumed["summary"]["n"] == 2
    assert not (out / "generation.progress.jsonl").exists()


def test_duplicate_occurrence_counts_by_overlap() -> None:
    gold = [Span("a", 100, 700), Span("a", 5000, 5600)]
    ranked = [Span("a", 4900, 5700)]
    plain = question_metrics(ranked, gold, 1, 1)
    grouped = question_metrics(ranked, gold, 1, 1, groups=[[gold[0], gold[1]]])
    assert plain["recall"] == 0.5  # without groups the duplicate is a second required span
    assert grouped["recall"] == 1.0
    assert grouped["full_hit"] == 1.0


def _filing_text(root: Path, accession: str) -> str:
    """Normalised filing text: the local copy in data/filings, or the gzipped copy
    committed under tests/fixtures/filings for clean checkouts (CI)."""
    local = root / "data/filings" / (accession + ".txt")
    if local.exists():
        return local.read_text()
    fixture = root / "tests/fixtures/filings" / (accession + ".txt.gz")
    with gzip.open(fixture, "rt", encoding="utf-8") as fh:
        return fh.read()


def test_golden_spans_record_duplicate_occurrences() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "eval/datasets/golden.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    with_alts = {r["id"] for r in rows for e in r["evidence"] if e.get("alternates")}
    assert {"s20", "s21", "v10"} <= with_alts
    for r in rows:
        for e in r["evidence"]:
            text = _filing_text(root, e["accession"])
            for a, b in e.get("alternates", []):
                assert text[a:b] == e["quote"]
                assert a != e["char_start"]


def test_completeness_check_flags_missing_gold_figures() -> None:
    from edgarproof.eval.generation import missing_numbers, required_numbers

    gold = "Costco's self-insurance liabilities were $1,878 million and $1,612 million."
    assert [b for b, _ in required_numbers(gold)] == [1878e6, 1612e6]
    assert missing_numbers("They were $1,878 million.", gold) == [1612e6]
    assert missing_numbers("They were $1.878 billion and 1,612 million.", gold) == []
    # Years, days, percentages and parenthesised alternatives are not required figures.
    assert required_numbers("On December 31, 2024, up 26% (1,234 pesos) in FY2025.") == []


def test_completeness_check_on_saved_runs_matches_the_audit() -> None:
    from edgarproof.eval.generation import missing_numbers

    gold = {
        json.loads(line)["id"]: json.loads(line)
        for line in (Path(__file__).resolve().parents[1] / "eval/datasets/golden.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    }
    root = Path(__file__).resolve().parents[1] / "eval/results"
    expected = {
        "generation_local.json": {"m13"},
        "generation_local_v2.json": {"m09", "m11", "c03", "c17", "n03", "s17"},
    }
    for name, want in expected.items():
        data = json.loads((root / name).read_text())
        rows = data["per_question"] if isinstance(data, dict) else data
        flagged = {
            r["id"]
            for r in rows
            if gold[r["id"]]["answerable"]
            and r["status"] in ("answered", "reviewed")
            and missing_numbers(str(r["answer"]), gold[r["id"]]["answer"])
        }
        assert flagged == want, name


def test_generation_eval_stores_a_diagnostic_trace(
    populated: Ingestor, sample_source: FilingSource, embed: HashEmbedding
) -> None:
    qs = _gold(populated, sample_source)
    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True}), json.dumps({"sufficient": False})],
        "TASK: SYNTHESIZE": [
            json.dumps({"answerable": True, "claims": [{"text": "Taiwan.", "citations": ["E1"]}]})
        ],
        "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": True}]})],
        "TASK: JUDGE": [json.dumps({"score": 1}), json.dumps({"score": 1})],
    }
    llm = FakeLLM(script=script)
    agent = ResearchAgent(
        llm, HybridRetriever(populated.store, embed, top_k=5), AgentConfig(max_attempts=0)
    )
    rows = {r["id"]: r for r in evaluate_generation(agent, llm, qs)["per_question"]}
    trace = rows["q1"]["trace"]
    assert any(t.startswith("retrieve ") and "; top: " in t for t in trace)
    assert any(t.startswith("synthesize claim 0: Taiwan.") for t in trace)
    assert any(t.startswith("verify claim 0: supported") for t in trace)
    assert rows["q1"]["checks"][0]["supported"] is True
    assert isinstance(rows["q2"]["trace"], list)


def test_resume_after_a_completed_run_retries_its_error_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    populated: Ingestor,
    sample_source: FilingSource,
) -> None:
    runner = CliRunner()
    monkeypatch.setenv("EDGARPROOF_EMBED_PROVIDER", "hash")
    data = str(tmp_path / "d")
    res = runner.invoke(
        app,
        ["--data-dir", data, "ingest-file", str(FIXTURE), "--ticker", "EXRB",
         "--fiscal-year", "2025", "--accession", sample_source.accession],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    ds = tmp_path / "golden.jsonl"
    qs = _gold(populated, sample_source)
    save_dataset(qs, ds)
    script = {
        "TASK: PLAN": [json.dumps({"sub_queries": [{"query": "Taiwan contract manufacturer"}]})],
        "TASK: GRADE": [json.dumps({"sufficient": True})],
        "TASK: SYNTHESIZE": [
            json.dumps({"answerable": True, "claims": [{"text": "Taiwan.", "citations": ["E1"]}]})
        ],
        "TASK: VERIFY": [json.dumps({"checks": [{"claim": 0, "supported": True}]})],
        "TASK: JUDGE": [json.dumps({"score": 1, "reason": "matches"})],
    }
    fake = FakeLLM(script=script)
    monkeypatch.setattr("edgarproof.services.build_llm", lambda _s: fake)
    monkeypatch.setattr("edgarproof.models.build_llm", lambda _s: fake)
    out = tmp_path / "results"
    args = ["--data-dir", data, "eval", "generation", "--dataset", str(ds), "--out", str(out)]
    assert runner.invoke(app, args).exit_code == 0
    path = out / "generation.json"
    full = json.loads(path.read_text())
    kept = full["per_question"][0]
    # the run completed, so the progress file is gone, but question 2 ended in an error
    full["per_question"][1] = {
        **full["per_question"][1],
        "error": "LLMTimeoutError: x",
        "status": "error",
    }
    path.write_text(json.dumps(full))
    assert not (out / "generation.progress.jsonl").exists()
    before = sum("TASK: PLAN" in p for p in fake.prompts)
    res = runner.invoke(app, [*args, "--resume"])
    assert res.exit_code == 0, res.output
    assert "resuming: 1 of 2" in res.output
    assert sum("TASK: PLAN" in p for p in fake.prompts) - before == 1  # only the error row re-ran
    resumed = json.loads(path.read_text())
    assert resumed["per_question"][0] == kept
    assert resumed["per_question"][1]["error"] == ""
