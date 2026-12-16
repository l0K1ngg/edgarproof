"""Golden dataset schema, loading and span verification.

Each question carries gold evidence spans (ticker, fiscal year, Item, accession and a
character span into the normalised filing text in data/filings/<accession>.txt). The
quote is stored as well, so any span can be re-checked against the real filing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from edgarproof.ingestion.pipeline import sections_with_fallback

QuestionType = Literal["single_hop", "multi_hop", "comparison", "numeric", "unanswerable"]
QUESTION_TYPES: tuple[QuestionType, ...] = (
    "single_hop",
    "multi_hop",
    "comparison",
    "numeric",
    "unanswerable",
)


class GoldEvidence(BaseModel):
    ticker: str
    fiscal_year: int
    item: str
    accession: str
    quote: str
    char_start: int
    char_end: int
    #: Other places in the same filing where the same quote occurs. A chunk that overlaps
    #: any of them is as relevant as one that overlaps the span itself.
    alternates: list[tuple[int, int]] = Field(default_factory=list)


class GoldNumeric(BaseModel):
    """Gold value of a numeric question, taken from the filer's XBRL data."""

    metric: str
    concept: str
    value: float
    unit: str
    #: How the value is printed in the filing's table (e.g. "416,161" in millions).
    text_value: str
    accession: str


class GoldFilters(BaseModel):
    tickers: list[str] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)


class GoldQuestion(BaseModel):
    id: str
    type: QuestionType
    question: str
    answer: str
    answerable: bool = True
    filters: GoldFilters = Field(default_factory=GoldFilters)
    evidence: list[GoldEvidence] = Field(default_factory=list)
    numeric: GoldNumeric | None = None
    notes: str = ""


def load_dataset(path: Path) -> list[GoldQuestion]:
    questions = [
        GoldQuestion.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in dataset")
    return questions


def save_dataset(questions: Sequence[GoldQuestion], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(q.model_dump(), ensure_ascii=False) for q in questions]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_dataset(questions: Sequence[GoldQuestion], filings_dir: Path) -> list[str]:
    """Return a list of problems (empty when every span matches the filing text)."""
    problems: list[str] = []
    cache: dict[str, str] = {}
    for q in questions:
        if q.answerable and not q.evidence:
            problems.append(f"{q.id}: answerable question without evidence")
        if not q.answerable and q.type != "unanswerable":
            problems.append(f"{q.id}: unanswerable question must have type 'unanswerable'")
        if (q.type == "numeric") != (q.numeric is not None):
            problems.append(f"{q.id}: numeric questions (only) need a gold value")
        if q.numeric is not None and not any(q.numeric.text_value in e.quote for e in q.evidence):
            problems.append(f"{q.id}: gold value {q.numeric.text_value!r} not in any quote")
        for ev in q.evidence:
            path = filings_dir / f"{ev.accession}.txt"
            if ev.accession not in cache:
                if not path.exists():
                    problems.append(f"{q.id}: missing filing text {path}")
                    continue
                cache[ev.accession] = path.read_text(encoding="utf-8")
            text = cache[ev.accession]
            if text[ev.char_start : ev.char_end] != ev.quote:
                problems.append(f"{q.id}: span {ev.char_start}-{ev.char_end} != quote")
                continue
            owner = [
                s.item for s in sections_with_fallback(text) if s.start <= ev.char_start < s.end
            ]
            if owner != [ev.item]:
                problems.append(f"{q.id}: quote lies in Item {owner}, not {ev.item}")
    return problems
