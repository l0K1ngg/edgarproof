"""End-to-end (generation) evaluation of the agent. Needs a real LLM."""

from __future__ import annotations

import functools
import hashlib
import json
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from llama_index.core.llms.llm import LLM
from pydantic import BaseModel

from edgarproof.agent import prompts
from edgarproof.agent.graph import ResearchAgent
from edgarproof.agent.result import RunResult
from edgarproof.agent.state import evidence_id
from edgarproof.agent.structured import StructuredOutputError, complete_json
from edgarproof.eval.dataset import GoldNumeric, GoldQuestion
from edgarproof.eval.metrics import Span, overlaps
from edgarproof.models import call_with_deadline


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


_NUMBER = re.compile(
    r"(-?\$?\(?\d[\d,]*(?:\.\d+)?)\)?\s*(thousand|million|billion|trillion|[kmb]n?\b)?", re.I
)
_SCALE = {
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "m": 1e6,
    "mn": 1e6,
    "billion": 1e9,
    "b": 1e9,
    "bn": 1e9,
    "trillion": 1e12,
}


def numbers_in(text: str) -> list[float]:
    """Every number in *text*, also scaled by a following thousand/million/billion word."""
    out: list[float] = []
    for raw, scale in _NUMBER.findall(text):
        digits = raw.replace("$", "").replace("(", "").replace(",", "")
        try:
            value = float(digits)
        except ValueError:
            continue
        out.append(value)
        if scale:
            out.append(value * _SCALE[scale.lower()])
    return out


#: Month names, to recognise a day-of-month number ("December 31, 2024").
_MONTHS = "(January|February|March|April|May|June|July|August|September|October|November|December)"


def numeric_match(answer: str, gold: GoldNumeric, rel_tol: float = 0.005) -> bool:
    """Deterministic check that *answer* states the XBRL value (rounding tolerated).

    Accepts the value in any scale ("$416.2 billion", "416,161 million", "$7.46"), and the
    value as printed in the filing's table.
    """
    if gold.text_value and gold.text_value in answer:
        return True
    target = abs(gold.value)
    if target == 0:
        return any(v == 0 for v in numbers_in(answer))
    for v in numbers_in(answer):
        for scaled in (v, v * 1e3, v * 1e6, v * 1e9):
            # rounding to the stated precision: "$416.2 billion" vs 416,161 million
            if abs(abs(scaled) - target) <= max(rel_tol * target, 0.0051):
                return True
    return False


_YEAR = re.compile(r"^(19|20)\d\d$")


def required_numbers(gold_answer: str) -> list[tuple[float, tuple[float, ...]]]:
    """The figures a gold answer states, as (value, acceptable equivalents).

    Left out as not being the answer itself: years, percentages (a secondary "or 10%",
    "up 65%"), day-of-month numbers ("December 31, 2024"), figures in parentheses (an
    alternative unit such as pesos) and bare integers below 1000 without a comma.
    """
    out: list[tuple[float, tuple[float, ...]]] = []
    depth = 0
    for m in _NUMBER.finditer(gold_answer):
        raw, scale = m.group(1), m.group(2)
        before = gold_answer[: m.start()]
        depth = before.count("(") - before.count(")")
        digits = raw.replace("$", "").replace("(", "").replace(",", "").rstrip(".")
        comma_after = raw.rstrip("$(").endswith(",")
        try:
            value = float(digits)
        except ValueError:  # pragma: no cover - the regex only matches numbers
            continue
        after = gold_answer[m.end() :].lstrip()
        if comma_after:
            after = ", " + after
        if depth > 0 or "(" in raw or after.startswith("%"):
            continue
        if (
            not scale
            and "." not in digits
            and (
                re.match(r",\s*(19|20)\d\d", after)
                or re.search(r"(FY|,)\s*$", before)
                or re.search(_MONTHS + r"\s+$", before)
            )
        ):
            continue  # a day of the month: "December 31, 2024"
        if (
            not scale
            and "," not in raw
            and "." not in digits
            and (_YEAR.match(digits) or value < 1000)
        ):
            continue
        base = value * _SCALE[scale.lower()] if scale else value
        equivalents = {base, value}
        if scale:
            equivalents |= {base / 1e3, base / 1e6, base / 1e9}
        else:
            equivalents |= {value * 1e3, value * 1e6, value * 1e9}
        out.append((base, tuple(sorted(equivalents))))
    return out


def missing_numbers(answer: str, gold_answer: str, rel_tol: float = 0.006) -> list[float]:
    """Gold figures that the answer does not state (any scale or rounding)."""
    said = numbers_in(answer)
    missing = []
    for base, equivalents in required_numbers(gold_answer):
        found = any(
            abs(abs(a) - abs(e)) <= max(rel_tol * abs(e), 0.0051) for a in said for e in equivalents
        )
        if not found:
            missing.append(base)
    return missing


def stratified_sample(
    questions: Sequence[GoldQuestion], n: int, min_per_type: int = 8, seed: str = "edgarproof"
) -> list[GoldQuestion]:
    """A deterministic, roughly proportional sample of *n* questions across question types."""
    by_type: dict[str, list[GoldQuestion]] = defaultdict(list)
    for q in questions:
        by_type[q.type].append(q)
    total = len(questions)
    picked: list[GoldQuestion] = []
    for qs in (by_type[t] for t in sorted(by_type)):
        k = min(len(qs), max(min_per_type, round(n * len(qs) / total)))
        ranked = sorted(qs, key=lambda q: hashlib.sha256(f"{seed}:{q.id}".encode()).hexdigest())
        picked.extend(ranked[:k])
    order = {q.id: i for i, q in enumerate(questions)}
    return sorted(picked, key=lambda q: order[q.id])


def evaluate_generation(
    agent: ResearchAgent,
    judge: LLM,
    questions: Sequence[GoldQuestion],
    on_row: Callable[[dict[str, Any]], None] | None = None,
    done: Mapping[str, dict[str, Any]] | None = None,
    question_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run every question. "done" holds rows finished by an earlier run (resume), which
    are kept as they are; "question_timeout_s" is a wall-clock budget per question."""
    rows: list[dict[str, Any]] = []
    for q in questions:
        if done is not None and q.id in done:
            rows.append(done[q.id])
            continue
        t0 = time.perf_counter()
        try:
            if question_timeout_s is None:
                result = agent.invoke(q.question)
            else:
                result = call_with_deadline(
                    functools.partial(agent.invoke, q.question), question_timeout_s
                )
            error = ""
        except Exception as exc:  # one failed question must not end a long eval
            result = RunResult(status="abstained", reason="agent error")
            error = f"{type(exc).__name__}: {exc}"
        latency = time.perf_counter() - t0
        gold = [
            Span(e.accession, a, b)
            for e in q.evidence
            for a, b in [(e.char_start, e.char_end), *e.alternates]
        ]
        cited = _cited_spans(result)
        judgement = _Judgement(score=0, reason="agent error")
        if not error and q.answerable and result.status == "abstained":
            # Deterministic: declining an answerable question is wrong, whatever a judge says.
            judgement = _Judgement(score=0, reason="abstained on an answerable question")
        elif not error:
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
            except Exception as exc:  # a hung or failed judge call must not end the run either
                error = f"judge {type(exc).__name__}: {exc}"
                judgement = _Judgement(score=0, reason="judge error")
        checks = result.checks
        value_match = numeric_match(result.answer, q.numeric) if q.numeric else None
        missing = (
            missing_numbers(result.answer, q.answer)
            if q.answerable and result.status in ("answered", "reviewed") and not error
            else []
        )
        if missing and judgement.score == 1:
            # Deterministic completeness: every figure of the gold answer must be stated.
            judgement = _Judgement(
                score=0, reason=f"gold figures missing from the answer: {missing}"
            )
        row: dict[str, Any] = {
            "id": q.id,
            "type": q.type,
            "answerable": q.answerable,
            "status": "error" if error else result.status,
            "answer": result.answer,
            "correct": int(judgement.score == 1),
            "value_match": value_match,
            "missing_numbers": missing,
            "tools": sorted({str(e.get("kind", "text")) for e in result.evidence}),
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
            # Compact diagnostic trace: retrieval top ids, drafted claims, completeness
            # output, and which claims verification dropped and why. Does not affect scoring.
            "trace": list(result.trace),
            "checks": [dict(c) for c in result.checks],
        }
        rows.append(row)
        if on_row is not None:
            on_row(row)
    return {"summary": summarize_generation(rows), "per_question": rows}


def load_progress(path: Path) -> dict[str, dict[str, Any]]:
    """Rows of an interrupted run, by question id. Rows that ended in an error are left out
    so that a resumed run tries them again; a half-written last line is ignored."""
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and "id" in row and not row.get("error"):
            rows[str(row["id"])] = row
    return rows


def load_resume_rows(progress: Path, result: Path) -> dict[str, dict[str, Any]]:
    """Rows a "--resume" run keeps: finished rows of an interrupted run, or, when the
    progress file is gone because the run completed, the non-error rows of its results
    file, so that questions that ended in an error are tried again."""
    if progress.exists():
        return load_progress(progress)
    if not result.exists():
        return {}
    try:
        rows = json.loads(result.read_text(encoding="utf-8")).get("per_question", [])
    except (json.JSONDecodeError, AttributeError):
        return {}
    return {
        str(row["id"]): row
        for row in rows
        if isinstance(row, dict) and "id" in row and not row.get("error")
    }


def rejudge_rows(
    rows: Sequence[dict[str, Any]],
    gold: Mapping[str, GoldQuestion],
    judge: LLM,
) -> list[dict[str, Any]]:
    """Re-judge saved answers with the current (strict) rubric plus the completeness check.

    Only the judge is called again; the agent's answers are the saved ones. Each row keeps
    its previous score as "correct_original".
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        new = dict(row)
        new["correct_original"] = row["correct"]
        q = gold[str(row["id"])]
        answered = row["status"] in ("answered", "reviewed")
        if row.get("error"):
            new["correct"] = 0
        elif q.answerable and row["status"] == "abstained":
            new["correct"] = 0
            new["judge_reason"] = "abstained on an answerable question"
        else:
            prompt = prompts.JUDGE.format(
                question=q.question,
                answerable=q.answerable,
                reference=q.answer,
                answer=row["answer"],
            )
            try:
                judgement, _ = complete_json(judge, prompt, _Judgement)
            except Exception as exc:  # keep going; the row is marked, not dropped
                judgement = _Judgement(score=0, reason=f"judge error: {type(exc).__name__}: {exc}")
            score, reason = int(judgement.score == 1), judgement.reason
            missing = (
                missing_numbers(str(row["answer"]), q.answer) if q.answerable and answered else []
            )
            new["missing_numbers"] = missing
            if missing and score == 1:
                score, reason = 0, f"gold figures missing from the answer: {missing}"
            new["correct"], new["judge_reason"] = score, reason
        out.append(new)
    return out


def rescore_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-apply the deterministic scoring rule to saved per-question rows (no LLM calls).

    Declining an answerable question is wrong whatever the judge said. Results saved before
    that rule existed are corrected this way.
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        new = dict(row)
        if new["answerable"] and new["status"] == "abstained" and new["correct"]:
            new["correct"] = 0
            new["judge_reason"] = "abstained on an answerable question"
        out.append(new)
    return out


def summarize_generation(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if r["status"] in ("answered", "reviewed")]
    # Answers grounded in XBRL facts cite structured facts, not text spans, so a span-overlap
    # citation hit does not apply to them (they are scored by value match instead).
    text_answered = [r for r in answered if "fact" not in r["tools"]]
    checked = sum(r["claims_checked"] for r in rows)
    lat = sorted(r["latency_s"] for r in rows)
    numeric = [r for r in rows if r.get("value_match") is not None]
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
            statistics.mean(r["citation_hit"] for r in text_answered) if text_answered else None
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
        "value_match_rate": (
            statistics.mean(bool(r["value_match"]) for r in numeric) if numeric else None
        ),
        "accuracy_by_type": {
            t: statistics.mean(r["correct"] for r in rows if r["type"] == t)
            for t in sorted({r["type"] for r in rows})
        },
    }


def generation_markdown(results: dict[str, Any], title: str) -> str:
    s = results["summary"]
    lines = [f"### {title}", "", "| Metric | Value |", "| --- | ---: |"]
    for key, value in s.items():
        if isinstance(value, dict):
            for sub, subvalue in value.items():
                lines.append(f"| {key}: {sub} | {subvalue:.3f} |")
            continue
        shown = "n/a" if value is None else (f"{value:.3f}" if isinstance(value, float) else value)
        lines.append(f"| {key} | {shown} |")
    return "\n".join(lines) + "\n"
