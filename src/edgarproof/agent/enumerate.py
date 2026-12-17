"""Checks for questions that ask which members of a group grew.

"Which product categories grew, and by how much did each grow?" wants every category
that grew. A draft that names only some of them is incomplete, even if each named one
is right. The members come from the filing's "net sales by category" (or "by segment",
"by product") table in the evidence: a row whose change column is positive grew.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_ENUM_Q = re.compile(
    r"\bwhich\s+(?:\w+\s+){0,2}?(?:categor(?:y|ies)|lines?|segments?|products?|"
    r"business(?:es)?|divisions?)\b",
    re.I,
)
_PLURAL_OR_EACH = re.compile(r"\b(?:categories|lines|segments|products|businesses|each)\b", re.I)
_GREW_Q = re.compile(r"\b(?:grew|grow|grown|increas\w*)\b", re.I)
_NOT_ENUM = re.compile(r"\b(?:faster|slower|largest|drove|drive)\b", re.I)

#: "net sales by category for 2026, 2025 and 2024" / "revenue by reportable segment"
_TABLE = re.compile(
    r"\b(?:net sales|revenues?|sales)\s+by\s+(?:reportable\s+|operating\s+|product\s+)?"
    r"(?P<kind>categor(?:y|ies)|segments?|products?|geography|geographic\s+\w+)\b",
    re.I,
)
#: A row: name, then numbers; the first percentage after the current-year value is the change.
_ROW = re.compile(
    r"^(?P<name>[A-Za-z][\w,&'() -]{0,60}?)\s+(?:\(\d\)\s*)?\$?\s*\d[\d,]*"
    r"(?:\s+\$?\s*\(?-?[\d,]+\)?)*?\s+(?P<chg>\(?\d+\)?|—|-)\s*%",
    re.M,
)
_TOTAL = re.compile(r"^total\b", re.I)


def asks_which_grew(question: str) -> bool:
    """True for "which <plural items> grew" questions (not "which grew faster")."""
    m = _ENUM_Q.search(question)
    if not m:
        return False
    if _NOT_ENUM.search(question):
        return False
    return bool(_PLURAL_OR_EACH.search(question)) and bool(_GREW_Q.search(question))


def _wanted_kinds(question: str) -> set[str]:
    q = question.lower()
    kinds = set()
    if re.search(r"categor|lines?|products?", q):
        kinds |= {"category", "product"}
    if re.search(r"segments?|business|divisions?", q):
        kinds |= {"segment"}
    return kinds


def _kind(raw: str) -> str:
    raw = raw.lower()
    if raw.startswith("categor"):
        return "category"
    if raw.startswith("product"):
        return "product"
    if raw.startswith("segment"):
        return "segment"
    return "geography"


def grown_members(question: str, evidence_texts: Sequence[str]) -> list[str]:
    """Rows with a positive change in the matching breakdown tables of the evidence.

    When the question names a year, only tables whose first (current) year column is that
    year are used, so an earlier filing's growth is not taken for the year asked about.
    """
    kinds = _wanted_kinds(question)
    asked_years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    found: list[str] = []
    for text in evidence_texts:
        for t in _TABLE.finditer(text):
            if _kind(t.group("kind")) not in kinds:
                continue
            block = text[t.end() : t.end() + 1500]
            first_year = re.search(r"\b(?:19|20)\d{2}\b", block[:200])
            if asked_years and first_year and first_year.group(0) not in asked_years:
                continue
            stop = _TABLE.search(block)
            if stop:
                block = block[: stop.start()]
            for row in _ROW.finditer(block):
                name = " ".join(row.group("name").split()).strip(" ,")
                chg = row.group("chg")
                if _TOTAL.match(name) or chg in {"—", "-"} or chg.startswith("("):
                    continue
                if int(chg) <= 0:
                    continue
                if name.lower() not in {f.lower() for f in found}:
                    found.append(name)
    return found


def missing_grown_members(question: str, answer: str, evidence_texts: Sequence[str]) -> list[str]:
    """Members the evidence table shows grew but the answer does not mention."""
    if not asks_which_grew(question):
        return []
    ans = answer.lower()
    return [m for m in grown_members(question, evidence_texts) if m.lower() not in ans]
