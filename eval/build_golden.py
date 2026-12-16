"""Build eval/datasets/golden.jsonl from eval/golden_source.py.

Usage:  uv run python eval/build_golden.py [--data-dir data]

Requires the corpus to be ingested (the quotes are located in data/filings/*.txt).
Fails loudly if any quote is missing, so the dataset can never drift from the filings.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from llama_index.core.storage.docstore import SimpleDocumentStore

sys.path.insert(0, str(Path(__file__).parent))
from golden_source import NUMERIC, QUESTIONS

from edgarproof.eval.dataset import (
    GoldEvidence,
    GoldFilters,
    GoldNumeric,
    GoldQuestion,
    save_dataset,
    verify_dataset,
)
from edgarproof.facts import Fact, FactsStore
from edgarproof.ingestion.pipeline import sections_with_fallback

NAMES = {
    "AAPL": "Apple", "AMD": "AMD", "AMZN": "Amazon", "COST": "Costco", "DIS": "Disney",
    "GOOGL": "Alphabet", "JNJ": "Johnson & Johnson", "KO": "Coca-Cola", "META": "Meta",
    "MSFT": "Microsoft", "NFLX": "Netflix", "NKE": "NIKE", "NVDA": "NVIDIA",
    "ORCL": "Oracle", "PEP": "PepsiCo", "PFE": "Pfizer", "TSLA": "Tesla", "WMT": "Walmart",
}  # fmt: skip
#: Question template and row-label keywords that must precede the value in the filing.
METRIC_SPEC: dict[str, tuple[str, tuple[str, ...]]] = {
    "revenue": ("What were {name}'s total revenues for fiscal {fy}?", ("revenue", "net sales")),
    "net_income": ("What was {name}'s net income for fiscal {fy}?", ("net income", "net earnings")),
    "operating_income": (
        "What was {name}'s operating income in fiscal {fy}?",
        ("operating income", "income from operations"),
    ),
    "total_assets": (
        "What were {name}'s total assets at the end of fiscal {fy}?",
        ("total assets",),
    ),
    "operating_cash_flow": (
        "How much cash did {name}'s operating activities provide in fiscal {fy}?",
        ("operating activities",),
    ),
    "eps_diluted": ("What were {name}'s diluted earnings per share for fiscal {fy}?", ("diluted",)),
    "research_and_development": (
        "How much did {name} spend on research and development in fiscal {fy}?",
        ("research and development",),
    ),
    "capital_expenditures": (
        "How much did {name} pay for property and equipment (capital expenditures) in fiscal {fy}?",
        ("property",),
    ),
    "stockholders_equity": (
        "What was {name}'s total shareholders' equity at the end of fiscal {fy}?",
        ("equity",),
    ),
    "cash_and_equivalents": (
        "How much cash and cash equivalents did {name} hold at the end of fiscal {fy}?",
        ("cash and cash equivalents",),
    ),
    "long_term_debt": (
        "What long-term debt did {name} report on its balance sheet at the end of fiscal {fy}?",
        ("long-term debt",),
    ),
    "gross_profit": ("What was {name}'s gross profit in fiscal {fy}?", ("gross profit",)),
}
_WINDOW = 80  # max characters between the row label and the value


def printed_values(fact: Fact) -> list[str]:
    """How a value may be printed in a 10-K table (scaled, without sign)."""
    if fact.unit == "USD/shares":
        return [f"{abs(fact.value):.2f}"]
    out = []
    for scale in (1e6, 1e3):
        if fact.value % scale == 0:
            out.append(f"{abs(fact.value) / scale:,.0f}")
    return out


def locate_value(text: str, fact: Fact, keywords: tuple[str, ...]) -> tuple[int, int, str] | None:
    """First (start, end, printed) of the value preceded by a row label, Item 8 then 7."""
    sections = {s.item: (s.start, s.end) for s in sections_with_fallback(text)}
    lower = text.lower()
    for printed in printed_values(fact):
        token = re.compile(r"(?<![d.,])" + re.escape(printed) + r"(?![d]|[.,]d)")
        for item in ("8", "7"):
            if item not in sections:
                continue
            a, b = sections[item]
            for m in token.finditer(text, a, b):
                lo = max(a, m.start() - _WINDOW)
                starts = [lower.rfind(k, lo, m.start()) for k in keywords]
                best = max(starts)
                if best != -1:
                    return best, m.end(), printed
    return None


def numeric_questions(
    data_dir: Path, facts_path: Path, index: dict[tuple[str, int], str], errors: list[str]
) -> list[GoldQuestion]:
    out: list[GoldQuestion] = []
    with FactsStore(facts_path) as facts:
        for qid, ticker, fy, metric in NUMERIC:
            accession = index.get((ticker, fy))
            found = facts.lookup(ticker, metric, [fy])
            if accession is None or not found:
                errors.append(f"{qid}: no filing or XBRL fact for {ticker} FY{fy} {metric}")
                continue
            fact = found[0]
            if fact.accession != accession:
                errors.append(f"{qid}: XBRL fact comes from {fact.accession}, not {accession}")
                continue
            text = (data_dir / "filings" / f"{accession}.txt").read_text()
            template, keywords = METRIC_SPEC[metric]
            loc = locate_value(text, fact, keywords)
            if loc is None:
                errors.append(f"{qid}: {printed_values(fact)} not found near {keywords}")
                continue
            start, end, printed = loc
            item = next(s.item for s in sections_with_fallback(text) if s.start <= start < s.end)
            out.append(
                GoldQuestion(
                    id=qid,
                    type="numeric",
                    question=template.format(name=NAMES.get(ticker, ticker), fy=fy),
                    answer=f"{fact.display} (XBRL {fact.concept}; printed as {printed}).",
                    filters=GoldFilters(tickers=[ticker], fiscal_years=[fy]),
                    evidence=[
                        GoldEvidence(
                            ticker=ticker,
                            fiscal_year=fy,
                            item=item,
                            accession=accession,
                            quote=text[start:end],
                            char_start=start,
                            char_end=end,
                            alternates=other_occurrences(text, text[start:end], start),
                        )
                    ],
                    numeric=GoldNumeric(
                        metric=metric,
                        concept=f"{fact.taxonomy}:{fact.concept}",
                        value=fact.value,
                        unit=fact.unit,
                        text_value=printed,
                        accession=fact.accession,
                    ),
                )
            )
    return out


def other_occurrences(text: str, quote: str, chosen: int) -> list[tuple[int, int]]:
    """Spans of every occurrence of *quote* in *text* except the one starting at *chosen*."""
    spans: list[tuple[int, int]] = []
    pos = text.find(quote)
    while pos != -1:
        if pos != chosen and quote:
            spans.append((pos, pos + len(quote)))
        pos = text.find(quote, pos + 1)
    return spans


def filing_index(data_dir: Path) -> dict[tuple[str, int], str]:
    """(ticker, fiscal_year) -> accession, from the ingestion docstore."""
    docs = SimpleDocumentStore.from_persist_path(str(data_dir / "index" / "docs.json"))
    out: dict[tuple[str, int], str] = {}
    for doc in docs.docs.values():
        m = doc.metadata
        out[(str(m["ticker"]), int(m["fiscal_year"]))] = str(m["accession"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("eval/datasets/golden.jsonl"))
    ap.add_argument(
        "--skip-missing",
        action="store_true",
        help="Drop questions whose quotes are missing (for alternative text renderings).",
    )
    ap.add_argument(
        "--facts", type=Path, default=Path("data/facts.sqlite"), help="XBRL facts store."
    )
    args = ap.parse_args()

    index = filing_index(args.data_dir)
    texts: dict[str, str] = {}
    errors: list[str] = []
    built: list[GoldQuestion] = []
    for src in QUESTIONS:
        n_errors = len(errors)
        evidence: list[GoldEvidence] = []
        for ev in src["evidence"]:
            ticker, year, quote = ev[0], int(ev[1]), ev[2]
            occurrence = int(ev[3]) if len(ev) > 3 else 0
            accession = index.get((ticker, year))
            if accession is None:
                errors.append(f"{src['id']}: no ingested filing for {ticker} FY{year}")
                continue
            if accession not in texts:
                texts[accession] = (args.data_dir / "filings" / f"{accession}.txt").read_text()
            text = texts[accession]
            starts = []
            pos = text.find(quote)
            while pos != -1:
                starts.append(pos)
                pos = text.find(quote, pos + 1)
            if len(starts) <= occurrence:
                errors.append(f"{src['id']}: quote not found in {ticker} FY{year}: {quote[:60]!r}")
                continue
            start = starts[occurrence]
            item = next(s.item for s in sections_with_fallback(text) if s.start <= start < s.end)
            evidence.append(
                GoldEvidence(
                    ticker=ticker,
                    fiscal_year=year,
                    item=item,
                    accession=accession,
                    quote=quote,
                    char_start=start,
                    char_end=start + len(quote),
                    alternates=other_occurrences(text, quote, start),
                )
            )
        if args.skip_missing and len(errors) > n_errors:
            print("SKIP", errors.pop())
            continue
        tickers = src["tickers"] or sorted({e.ticker for e in evidence})
        years = src["years"] or sorted({e.fiscal_year for e in evidence})
        built.append(
            GoldQuestion(
                id=src["id"],
                type=src["type"],
                question=src["question"],
                answer=src["answer"],
                answerable=src["type"] != "unanswerable",
                filters=GoldFilters(tickers=tickers, fiscal_years=years),
                evidence=evidence,
            )
        )
    built += numeric_questions(args.data_dir, args.facts, index, errors)
    for e in errors:
        print("ERROR", e)
    if errors:
        return 1
    problems = verify_dataset(built, args.data_dir / "filings")
    for p in problems:
        print("PROBLEM", p)
    if problems:
        return 1
    save_dataset(built, args.out)
    counts = Counter(q.type for q in built)
    n_ev = sum(len(q.evidence) for q in built)
    print(f"wrote {len(built)} questions ({dict(counts)}), {n_ev} evidence spans -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
