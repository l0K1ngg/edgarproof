"""Deterministic checks that a draft answers every part of a multi-part question.

The completeness step asks the model to split the question into parts, but a small model
sometimes marks a part as answered when the draft leaves it out. These checks look for
parts the question itself names: clauses joined by "and how/what/...", "when and where",
the companies of a comparison, and both ends of a change.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_STOP = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "and",
    "or",
    "its",
    "their",
    "is",
    "are",
    "was",
    "were",
    "did",
    "does",
    "do",
    "how",
    "what",
    "which",
    "who",
    "when",
    "where",
    "by",
    "from",
    "as",
    "with",
    "that",
    "this",
    "according",
    "year",
    "fiscal",
    "end",
    "about",
    "many",
    "much",
    "they",
    "them",
    "large",
    "size",
}
_CITATION = re.compile(r"\[\s*E\d+(?:\s*,\s*E\d+)*\s*\]")
_CLAUSE_SPLIT = re.compile(
    r",?\s+and\s+(?=(?:how|what|which|who|when|where|why)\b)",
    re.I,
)
_DATE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|"
    r"december)\b|\bq[1-4]\b|\b(?:19|20)\d{2}\b",
    re.I,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
_FROM_TO = re.compile(r"\bfrom\b[^.?]*\bto\b", re.I)
_DIRECTION = re.compile(
    r"\b(?:increas\w*|decreas\w*|grew|grow\w*|rose|rise|fell|declin\w*|drop\w*|higher|lower|"
    r"more|less|unchanged|up|down|doubl\w*|tripl\w*)\b",
    re.I,
)
_HOW_CHANGING = re.compile(r"\bhow\b[^.?]*\bchang\w*", re.I)


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 2}


def question_parts(question: str) -> list[str]:
    """Clauses of a multi-part question, ["when", "where"], or [] if it has one part."""
    q = question.strip().rstrip("?")
    if re.search(r"\bwhen\b", q, re.I) and re.search(r"\bwhere\b", q, re.I):
        return ["when", "where"]
    pieces = [p.strip() for p in _CLAUSE_SPLIT.split(q) if p.strip()]
    return pieces if len(pieces) > 1 else []


def missing_question_parts(question: str, answer: str) -> list[str]:
    """Parts of a multi-part question that the answer does not touch."""
    parts = question_parts(question)
    if not parts:
        return []
    answer = _CITATION.sub(" ", answer)
    ans = answer.lower()
    if parts == ["when", "where"]:
        return [] if _DATE.search(ans) else ["when (the date)"]
    words = [_content(p) for p in parts]
    gaps: list[str] = []
    for i, part in enumerate(parts):
        others: set[str] = set().union(*(w for j, w in enumerate(words) if j != i))
        distinct = words[i] - others
        if distinct:
            if not distinct & _content(answer):
                gaps.append(part)
        elif re.search(r"\bhow (?:large|much|many)\b", part, re.I) and not _NUMBER.search(ans):
            gaps.append(part)
    return gaps


def companies_in_question(
    question: str, corpus: dict[str, list[int]], aliases: dict[str, tuple[str, ...]]
) -> list[str]:
    """Corpus tickers whose ticker or common name is named in the question."""
    q = " " + re.sub(r"[^a-z0-9]+", " ", question.lower()) + " "
    found: list[str] = []
    for ticker in corpus:
        names = [ticker.lower(), *aliases.get(ticker.upper(), ())]
        for name in names:
            n = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
            if n and f" {n} " in q:
                if ticker.upper() not in found:
                    found.append(ticker.upper())
                break
    return found


def companies_without_figure(
    companies: Sequence[str],
    claims_by_ticker: dict[str, str],
    aliases: dict[str, tuple[str, ...]],
) -> list[str]:
    """Compared companies that no claim names and whose filings no claim cites."""
    missing = []
    for t in companies:
        text = " ".join(claims_by_ticker.get("*", "").lower().split())
        names = [t.lower(), *aliases.get(t, ())]
        named = any(
            f" {re.sub(r'[^a-z0-9]+', ' ', n.lower()).strip()} "
            in " " + re.sub(r"[^a-z0-9]+", " ", text) + " "
            for n in names
        )
        if not named and t not in claims_by_ticker.get("cited", "").split():
            missing.append(t)
    return missing


def _figures(text: str) -> set[str]:
    text = _CITATION.sub(" ", text)
    out = set()
    for m in _NUMBER.finditer(text):
        raw = m.group(0).rstrip(",")
        if re.search(
            r"(?:january|february|march|april|may|june|july|august|september|october|"
            r"november|december)\s+$",
            text[: m.start()],
            re.I,
        ):
            continue  # a day of the month
        if _YEAR.match(raw.replace(",", "")) and "," not in raw:
            continue
        out.add(raw.replace(",", ""))
    return out


def change_gap(question: str, answer: str) -> str | None:
    """A question about how something changed needs both ends (or the change itself)."""
    if not _HOW_CHANGING.search(question):
        return None
    answer = _CITATION.sub(" ", answer)
    if _FROM_TO.search(answer):
        return None
    figures = _figures(answer)
    if len(figures) >= 2 and not re.search(r"\b(?:previous|prior|former|old)\b", answer, re.I):
        return None
    if len(figures) >= 2 and _FROM_TO.search(answer):
        return None
    # A direction word alone ("prior to the increase") does not give the change unless the
    # amount or rate of the change is stated too.
    if _DIRECTION.search(answer) and figures:
        stated = re.sub(
            r"\b(?:prior|previous|before)\b[^.]*?\b(?:increase|decrease|change)\w*",
            " ",
            answer,
            flags=re.I,
        )
        if _DIRECTION.search(stated):
            return None
    return "the change (the earlier and the later value, or the amount of the change)"


def comparison_company_gaps(
    question: str,
    corpus: dict[str, list[int]],
    aliases: dict[str, tuple[str, ...]],
    claim_texts: Sequence[str],
    cited_tickers: set[str],
) -> list[str]:
    """Companies a comparison question names that the draft neither names nor cites."""
    if not re.search(
        r"\b(?:which|compar\w*|versus|vs|or|than|more|higher|lower)\b", question, re.I
    ):
        return []
    companies = companies_in_question(question, corpus, aliases)
    if len(companies) < 2:
        return []
    text = " " + re.sub(r"[^a-z0-9]+", " ", " ".join(claim_texts).lower()) + " "
    cited = {t.upper() for t in cited_tickers}
    gaps = []
    for t in companies:
        names = [t.lower(), *aliases.get(t, ())]
        named = any(
            f" {re.sub(r'[^a-z0-9]+', ' ', n.lower()).strip()} " in text for n in names if n.strip()
        )
        if not named and t not in cited:
            gaps.append(f"the figure for {t}")
    return gaps
