"""Independent re-check of eval/datasets/golden_hard.jsonl against the corpus on disk.

Written by an AI agent (Grok Bot executor), not a human. No LLM is used: the checks are
string, regex and sqlite reads.

Checks per evidence span:
  1. text[char_start:char_end] == quote, and the accession is the (ticker, fiscal year) filing.
  2. alternates == every other occurrence of the quote in the same filing.
  3. Full unit: a prose quote is a whole sentence (starts after a sentence end / line break,
     ends with . ! or ?); a table quote is a whole row or header block (starts at a line start
     with its label and ends at a line end).
Per question:
  4. The fiscal year is named in the question.
  5. Every figure in the gold answer is printed in a gold quote, is a year, or is listed in
     COMPUTED and equals the stated computation.
  6. Company-level XBRL facts (FACT_CHECKS) equal the expected values and are printed in the
     question's gold quotes (in millions or billions).
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
from build_golden import filing_index

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Figures in gold answers that are computed (differences, shares, growth rates) rather than
# printed: id -> [(figure as written in the answer, computed value, tolerance)].
COMPUTED: dict[str, list[tuple[str, float, float]]] = {
    "hm02": [("60.4", 130387 / 215938 * 100, 0.05)],
    "hm03": [("1.1", 2207 / 200966 * 100, 0.05)],
    "hm07": [("18.0", 128725 / 716924 * 100, 0.05)],
    "hc01": [("146,995", 478834 - 331839, 0.5)],
    "hc07": [("61.6", 29544 / 47941 * 100, 0.05), ("54.1", 50859 / 93925 * 100, 0.05)],
    "hc08": [("46.8", 155237 / 331839 * 100, 0.05), ("33.0", 158063 / 478834 * 100, 0.05)],
    "hc09": [("28.5", 57372 / 200966 * 100, 0.06), ("15.2", 61087 / 402836 * 100, 0.05)],
    "hc11": [
        ("51", (14550 / 9649 - 1) * 100, 0.5),
        ("32", (16635 / 12579 - 1) * 100, 0.5),
        ("34", (34639 / 25785 - 1) * 100, 0.5),
    ],
    "hc12": [("32.0", 129039 / 402836 * 100, 0.05), ("32.1", 112390 / 350018 * 100, 0.05)],
}

CONCEPTS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "rd": ["ResearchAndDevelopmentExpense"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "gross_profit": ["GrossProfit"],
}

# (question id, ticker, fiscal year, metric, expected value in USD millions)
FACT_CHECKS: list[tuple[str, str, int, str, float]] = [
    ("hm01", "AAPL", 2026, "revenue", 478834), ("hm01", "AAPL", 2025, "revenue", 416161),
    ("hm01", "MSFT", 2026, "revenue", 331839),
    ("hm02", "NVDA", 2026, "revenue", 215938), ("hm02", "NVDA", 2026, "operating_income", 130387),
    ("hm03", "META", 2025, "revenue", 200966),
    ("hm04", "TSLA", 2025, "revenue", 94827),
    ("hm07", "AMZN", 2025, "revenue", 716924),
    ("hm09", "INTC", 2025, "operating_income", -2214),
    ("hm10", "NVDA", 2026, "revenue", 215938),
    ("hm11", "META", 2025, "operating_income", 83276),
    ("hm12", "AAPL", 2026, "revenue", 478834),
    ("hc01", "AAPL", 2026, "revenue", 478834), ("hc01", "MSFT", 2026, "revenue", 331839),
    ("hc02", "GOOGL", 2025, "operating_income", 129039),
    ("hc02", "META", 2025, "operating_income", 83276),
    ("hc03", "GOOGL", 2025, "net_income", 132170), ("hc03", "META", 2025, "net_income", 60458),
    ("hc04", "MSFT", 2026, "rd", 35562), ("hc04", "NVDA", 2026, "rd", 18497),
    ("hc05", "GOOGL", 2025, "capex", 91447), ("hc05", "META", 2025, "capex", 69691),
    ("hc06", "AAPL", 2024, "revenue", 391035), ("hc06", "AAPL", 2025, "revenue", 416161),
    ("hc06", "AAPL", 2026, "revenue", 478834),
    ("hc07", "KO", 2025, "revenue", 47941), ("hc07", "KO", 2025, "gross_profit", 29544),
    ("hc07", "PEP", 2025, "revenue", 93925), ("hc07", "PEP", 2025, "gross_profit", 50859),
    ("hc08", "MSFT", 2026, "operating_income", 155237), ("hc08", "MSFT", 2026, "revenue", 331839),
    ("hc08", "AAPL", 2026, "operating_income", 158063), ("hc08", "AAPL", 2026, "revenue", 478834),
    ("hc09", "META", 2025, "rd", 57372), ("hc09", "META", 2025, "revenue", 200966),
    ("hc09", "GOOGL", 2025, "rd", 61087), ("hc09", "GOOGL", 2025, "revenue", 402836),
    ("hc11", "AMD", 2025, "revenue", 34639),
    ("hc12", "GOOGL", 2025, "revenue", 402836), ("hc12", "GOOGL", 2024, "revenue", 350018),
    ("hc12", "GOOGL", 2025, "operating_income", 129039),
    ("hc12", "GOOGL", 2024, "operating_income", 112390),
    ("hc13", "NVDA", 2026, "revenue", 215938), ("hc13", "WMT", 2026, "revenue", 713163),
]  # fmt: skip


def xbrl_value(db: sqlite3.Connection, ticker: str, fy: int, metric: str) -> float | None:
    """Annual (11-12 month) fact whose period ends in calendar year *fy*, in USD millions.

    Every company used here labels a fiscal year by the calendar year in which it ends.
    """
    for concept in CONCEPTS[metric]:
        rows = db.execute(
            'select value, start, "end" from facts where ticker=? and concept=? '
            "and start is not null",
            (ticker, concept),
        ).fetchall()
        for value, start, end in rows:
            months = (int(end[:4]) * 12 + int(end[5:7])) - (int(start[:4]) * 12 + int(start[5:7]))
            if months in (11, 12) and int(end[:4]) == fy:
                return float(value) / 1e6
    return None


def is_table(quote: str) -> bool:
    return bool(re.search(r"\d", quote)) and not quote.rstrip().endswith((".", "!", "?"))


def boundary_problem(text: str, a: int, b: int, quote: str) -> str | None:
    before, after = text[:a], text[b:]
    if is_table(quote):
        if not before.endswith("\n"):
            return "table row does not start at a line start"
        if after and not after.startswith("\n"):
            return "table row does not end at a line end"
        if not re.match(r"[A-Za-z(]", quote):
            return "table row has no label"
        return None
    stripped = before.rstrip(" \n\u2022-")
    if stripped and stripped[-1] not in ".!?:;" and not before.endswith("\n"):
        return f"sentence does not start at a boundary (before: {before[-25:]!r})"
    if not quote.rstrip().endswith((".", "!", "?")):
        return "sentence does not end with terminal punctuation"
    return None


def norm(x: str) -> str:
    return x.replace(",", "").rstrip(".")


def other_occurrences(text: str, quote: str, chosen: int) -> list[list[int]]:
    spans: list[list[int]] = []
    pos = text.find(quote)
    while pos != -1:
        if pos != chosen:
            spans.append([pos, pos + len(quote)])
        pos = text.find(quote, pos + 1)
    return spans


def check_span(
    qid: str, e: dict[str, Any], index: dict[tuple[str, int], str], cache: dict[str, str]
) -> list[str]:
    problems: list[str] = []
    if index.get((e["ticker"], e["fiscal_year"])) != e["accession"]:
        problems.append(
            f"{qid}: accession {e['accession']} is not {e['ticker']} FY{e['fiscal_year']}"
        )
    if e["accession"] not in cache:
        cache[e["accession"]] = (DATA / "filings" / f"{e['accession']}.txt").read_text()
    text = cache[e["accession"]]
    a, b = e["char_start"], e["char_end"]
    if text[a:b] != e["quote"]:
        return [*problems, f"{qid}: offsets do not reproduce quote"]
    occ = other_occurrences(text, e["quote"], a)
    if sorted(map(list, e["alternates"])) != sorted(occ):
        problems.append(f"{qid}: alternates {e['alternates']} != other occurrences {occ}")
    bp = boundary_problem(text, a, b, e["quote"])
    if bp:
        problems.append(f"{qid}: {bp}: {e['quote'][:60]!r}")
    return problems


def check_answer_figures(r: dict[str, Any]) -> list[str]:
    qid, ans = r["id"], r["answer"]
    printed = {
        norm(f)
        for f in re.findall(r"\d[\d,]*(?:\.\d+)?", " ".join(e["quote"] for e in r["evidence"]))
    }
    computed = {norm(f): (v, tol) for f, v, tol in COMPUTED.get(qid, [])}
    problems: list[str] = []
    for m in re.finditer(r"\$?(\d[\d,]*(?:\.\d+)?)", ans):
        f = norm(m.group(1))
        is_pct = ans[m.end() :].lstrip().startswith("%")
        if f in computed:
            v, tol = computed[f]
            if abs(float(f) - v) > tol:
                problems.append(f"{qid}: computed {f} != {v:.3f}")
        elif f in printed or (not is_pct and re.fullmatch(r"20\d\d", f)):
            continue
        else:
            problems.append(f"{qid}: answer figure {f}{'%' if is_pct else ''} not in gold quotes")
    return problems


def check_facts(db: sqlite3.Connection, by_id: dict[str, dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    for qid, ticker, fy, metric, want in FACT_CHECKS:
        got = xbrl_value(db, ticker, fy, metric)
        if got is None or abs(got - want) > 0.5:
            problems.append(f"{qid}: XBRL {ticker} FY{fy} {metric} = {got}, expected {want}")
        quotes = " ".join(e["quote"] for e in by_id[qid]["evidence"])
        forms = {f"{abs(want):,.0f}", f"{abs(want) / 1000:.2f}", f"{abs(want) / 1000:.1f}"}
        if not any(f in quotes for f in forms):
            problems.append(f"{qid}: XBRL value {sorted(forms)} ({ticker} {metric}) not in quotes")
    return problems


def main() -> int:
    path = ROOT / "eval/datasets/golden_hard.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    index = filing_index(DATA)
    db = sqlite3.connect(f"file:{DATA / 'facts.sqlite'}?mode=ro", uri=True)
    cache: dict[str, str] = {}
    problems: list[str] = []
    for r in rows:
        if not re.search(r"20\d\d", r["question"]):
            problems.append(f"{r['id']}: question does not name a fiscal year")
        for e in r["evidence"]:
            problems += check_span(r["id"], e, index, cache)
        if r["answerable"]:
            problems += check_answer_figures(r)
    problems += check_facts(db, {r["id"]: r for r in rows})
    for p in problems:
        print("PROBLEM", p)
    n_spans = sum(len(r["evidence"]) for r in rows)
    print(
        f"{len(rows)} questions, {n_spans} spans, {len(FACT_CHECKS)} XBRL checks, "
        f"{len(problems)} problems"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
