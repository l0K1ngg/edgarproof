"""End-to-end (generation) evaluation of the agent. Needs a real LLM."""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from typing import Any

from llama_index.core.llms.llm import LLM
from pydantic import BaseModel

from edgarproof.agent import prompts
from edgarproof.agent.graph import ResearchAgent
from edgarproof.agent.result import RunResult
from edgarproof.agent.state import evidence_id
from edgarproof.agent.structured import StructuredOutputError, complete_json
from edgarproof.eval.dataset import GoldQuestion
from edgarproof.eval.metrics import Span, overlaps


class _Judgement(BaseModel):
    score: int
    reason: str = ""


def _cited_spans(result: RunResult) -> list[Span]:
    ids = {cid for c in result.claims for cid in c["citations"]}
    spans = []
    for i, ev in enumerate(result.evidence):
        if evidence_id(i) in ids and ev["char_start"] is not None and ev["char_end"] is not None:
            spans.append(Span(ev["accession"], ev["char_start"], ev["char_end"]))
    return spans


def evaluate_generation(
    agent: ResearchAgent, judge: LLM, questions: Sequence[GoldQuestion]
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for q in questions:
        t0 = time.perf_counter()
        try:
            result = agent.invoke(q.question)
            error = ""
        except StructuredOutputError as exc:
            result, error = RunResult(status="abstained", reason="agent error"), str(exc)
        latency = time.perf_counter() - t0
        gold = [Span(e.accession, e.char_start, e.char_end) for e in q.evidence]
        cited = _cited_spans(result)
        judgement = _Judgement(score=0, reason="agent error")
        if not error:
            prompt = prompts.JUDGE.format(
                question=q.question,
                answerable=q.answerable,
                reference=q.answer,
                answer=result.answer,
            )
            try:
                judgement, _ = complete_json(judge, prompt, _Judgement)
            except StructuredOutputError as exc:
                judgement = _Judgement(score=0, reason=f"judge error: {exc}")
        checks = result.checks
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "answerable": q.answerable,
                "status": "error" if error else result.status,
                "answer": result.answer,
                "correct": int(judgement.score == 1),
                "judge_reason": judgement.reason,
                "citation_hit": bool(gold and any(overlaps(c, g) for c in cited for g in gold)),
                "claims_supported": sum(c["supported"] for c in checks),
                "claims_checked": len(checks),
                "llm_calls": result.stats.llm_calls,
                "prompt_tokens": result.stats.prompt_tokens,
                "completion_tokens": result.stats.completion_tokens,
                "cost_usd": result.stats.cost_usd,
                "latency_s": latency,
                "error": error,
            }
        )
    return {"summary": summarize_generation(rows), "per_question": rows}


def summarize_generation(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if r["status"] in ("answered", "reviewed")]
    checked = sum(r["claims_checked"] for r in rows)
    lat = sorted(r["latency_s"] for r in rows)
    return {
        "n": len(rows),
        "accuracy": statistics.mean(r["correct"] for r in rows),
        "accuracy_answerable": statistics.mean(r["correct"] for r in ans) if ans else None,
        "correct_abstention_rate": (
            statistics.mean(r["status"] == "abstained" for r in una) if una else None
        ),
        "false_abstention_rate": (
            statistics.mean(r["status"] == "abstained" for r in ans) if ans else None
        ),
        "citation_hit_rate": (
            statistics.mean(r["citation_hit"] for r in answered) if answered else None
        ),
        "claim_support_rate": (
            sum(r["claims_supported"] for r in rows) / checked if checked else None
        ),
        "mean_llm_calls": statistics.mean(r["llm_calls"] for r in rows),
        "mean_tokens": statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "total_cost_usd": (
            sum(r["cost_usd"] for r in rows)
            if all(r["cost_usd"] is not None for r in rows)
            else None
        ),
        "latency_p50_s": lat[len(lat) // 2],
        "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        "errors": sum(bool(r["error"]) for r in rows),
    }


def generation_markdown(results: dict[str, Any], title: str) -> str:
    s = results["summary"]
    lines = [f"### {title}", "", "| Metric | Value |", "| --- | ---: |"]
    for key, value in s.items():
        shown = "n/a" if value is None else (f"{value:.3f}" if isinstance(value, float) else value)
        lines.append(f"| {key} | {shown} |")
    return "\n".join(lines) + "\n"
