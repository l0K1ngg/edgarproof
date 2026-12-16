"""Build eval/datasets/golden_hard.jsonl from eval/golden_hard_source.py.

Usage:  .venv/bin/python eval/build_golden_hard.py [--data-dir data]

Same procedure as eval/build_golden.py: each quote is located in
data/filings/<accession>.txt, the character span, 10-K Item and duplicate occurrences
(alternates) are recorded, and the result is checked with verify_dataset.
The source was authored by an AI agent (see eval/golden_review/hard_set_README.md).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_golden import filing_index, other_occurrences
from golden_hard_source import AI_NOTE, QUESTIONS

from edgarproof.eval.dataset import (
    GoldEvidence,
    GoldFilters,
    GoldQuestion,
    save_dataset,
    verify_dataset,
)
from edgarproof.ingestion.pipeline import sections_with_fallback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("eval/datasets/golden_hard.jsonl"))
    args = ap.parse_args()

    index = filing_index(args.data_dir)
    texts: dict[str, str] = {}
    errors: list[str] = []
    built: list[GoldQuestion] = []
    for src in QUESTIONS:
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
            starts: list[int] = []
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
                notes=AI_NOTE + src["notes"],
            )
        )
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
