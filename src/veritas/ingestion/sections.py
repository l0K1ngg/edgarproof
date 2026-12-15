"""Split a 10-K's plain text into its standard Items.

10-Ks repeat every Item heading in the table of contents, and cross-references
("see Item 7") appear throughout. We only accept headings at the start of a
line, keep the *last* candidate per Item (the body follows the TOC), then keep
the longest subsequence that respects the canonical Item order. Bare running
headers such as a lone ``Item 7`` at the top of every page are only used when no
proper heading (``Item 7.`` / ``ITEM 7. MANAGEMENT'S ...``) exists.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

#: Canonical 10-K Items (Regulation S-K) in filing order.
ITEM_TITLES_10K: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity, Related Stockholder Matters and "
    "Issuer Purchases of Equity Securities",
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants on Accounting and Financial Disclosure",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management and "
    "Related Stockholder Matters",
    "13": "Certain Relationships and Related Transactions, and Director Independence",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibit and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}
_ORDER = {key: i for i, key in enumerate(ITEM_TITLES_10K)}

# "Item 1A." / "ITEM 7 -" / "Item 9C:" / "Item 2 Properties" at line start.
# Excludes "Item 5.02" style references and lowercase continuations ("Item 7 of").
_HEADING = re.compile(
    r"^(?i:item)[ \t]*(\d{1,2}[A-Ca-c]?)(?!\.\d|\d)"  # "Item 1A", not "Item 5.02"
    r"([ \t]*[.:\-\u2013\u2014]|[ \t]+(?=[A-Z\[])|[ \t]*$)",  # ". Title" / " Title" / EOL
    re.MULTILINE,
)


@dataclass(frozen=True)
class Section:
    """A contiguous Item of a filing; ``start``/``end`` index the source text."""

    item: str
    title: str
    start: int
    end: int
    text: str


def _longest_increasing(cands: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Longest subsequence (by position) whose canonical order strictly increases."""
    tails: list[int] = []
    tail_idx: list[int] = []
    prev: list[int] = [-1] * len(cands)
    for i, (_, order) in enumerate(cands):
        j = bisect.bisect_left(tails, order)
        if j == len(tails):
            tails.append(order)
            tail_idx.append(i)
        else:
            tails[j] = order
            tail_idx[j] = i
        prev[i] = tail_idx[j - 1] if j > 0 else -1
    out: list[tuple[int, int]] = []
    k = tail_idx[-1] if tail_idx else -1
    while k != -1:
        out.append(cands[k])
        k = prev[k]
    return out[::-1]


def split_10k_sections(text: str, min_chars: int = 1) -> list[Section]:
    """Split normalised 10-K text into Items, in filing order."""
    last_strong: dict[str, int] = {}
    last_any: dict[str, int] = {}
    for m in _HEADING.finditer(text):
        key = m.group(1).upper()
        if key not in _ORDER:
            continue
        last_any[key] = m.start()
        line_end = text.find("\n", m.end())
        rest = text[m.end() : line_end if line_end != -1 else len(text)]
        if m.group(2).strip() or rest.strip():
            last_strong[key] = m.start()
    chosen_pos = {key: last_strong.get(key, pos) for key, pos in last_any.items()}
    cands = sorted((pos, _ORDER[key]) for key, pos in chosen_pos.items())
    chosen = _longest_increasing(cands)
    keys = list(ITEM_TITLES_10K)
    sections: list[Section] = []
    for i, (pos, order) in enumerate(chosen):
        end = chosen[i + 1][0] if i + 1 < len(chosen) else len(text)
        body = text[pos:end].rstrip()
        if len(body) < min_chars:
            continue
        key = keys[order]
        sections.append(
            Section(item=key, title=ITEM_TITLES_10K[key], start=pos, end=pos + len(body), text=body)
        )
    return sections
