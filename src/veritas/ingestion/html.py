"""HTML (incl. inline XBRL) to clean, line-oriented plain text."""

from __future__ import annotations

import re
import warnings
from collections import Counter

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

_BLOCK_TAGS = [
    "p", "div", "br", "tr", "li", "ul", "ol", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "hr", "title", "header", "footer",
]  # fmt: skip
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_SPACES = re.compile(r"[ \t\f\v\u00a0\u2002\u2003\u2009\u200a\u200b\u202f]+")
_DIGITS = re.compile(r"\d+")
_RUNNING_HEADER = re.compile(r"^(part [ivx]+|item #[a-c]?)$", re.IGNORECASE)
_FURNITURE_HINT = re.compile(r"\||\bForm\s+10-[KQ]\b|\bPage\b", re.IGNORECASE)


def _is_page_furniture(line: str, masked: str, counts: Counter[str]) -> bool:
    """Running page headers/footers such as ``Apple Inc. | 2025 Form 10-K | 23``.

    ``masked`` is ``line`` with digit runs replaced by ``#``; ``counts`` counts masked lines.
    """
    if line.lower() == "table of contents" or _RUNNING_HEADER.match(masked):
        # Repeated on every page; real headings appear at most twice (TOC + body).
        return counts[masked] >= 5
    return (
        counts[masked] >= 5
        and len(line) <= 100
        and masked.rstrip().endswith("#")
        and _FURNITURE_HINT.search(line) is not None
    )


def html_to_text(html: str) -> str:
    """Convert a filing's HTML into normalised text.

    * drops scripts, styles and hidden inline-XBRL headers;
    * block elements become line breaks, table cells are space separated;
    * repeated page headers/footers are removed;
    * whitespace is collapsed and blank lines removed, so character offsets in
      the result are stable and can be used for citations.
    """
    with warnings.catch_warnings():
        # Inline XBRL documents start with an XML declaration; the HTML parser is
        # still the right tool (and far more lenient) for them.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE):
        if isinstance(tag, Tag):
            tag.decompose()
    for cell in soup.find_all(["td", "th"]):
        if isinstance(cell, Tag):
            cell.append(" ")
    for block in soup.find_all(_BLOCK_TAGS):
        if isinstance(block, Tag):
            block.insert_before("\n")
            block.insert_after("\n")
    raw = soup.get_text()
    lines = [_SPACES.sub(" ", line).strip() for line in raw.splitlines()]
    lines = [line for line in lines if line]
    masked = [_DIGITS.sub("#", line) for line in lines]
    counts = Counter(masked)
    kept = [
        line
        for line, m in zip(lines, masked, strict=True)
        if not _is_page_furniture(line, m, counts)
    ]
    return "\n".join(kept)
