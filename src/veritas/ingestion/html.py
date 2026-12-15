"""HTML (incl. inline XBRL) to clean, line-oriented plain text."""

from __future__ import annotations

import re
import warnings
from collections import Counter
from typing import Literal

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

TableMode = Literal["flat", "markdown"]

_BLOCK_TAGS = [
    "p", "div", "br", "tr", "li", "ul", "ol", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "hr", "title", "header", "footer",
]  # fmt: skip
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_SPACES = re.compile(r"[ \t\f\v\u00a0\u2002\u2003\u2009\u200a\u200b\u202f]+")
_DIGITS = re.compile(r"\d+")
_RUNNING_HEADER = re.compile(r"^(part [ivx]+|item #[a-c]?)$", re.IGNORECASE)
_FURNITURE_HINT = re.compile(r"\||\bForm\s+10-[KQ]\b|\bPage\b", re.IGNORECASE)
_NUMERIC_CELL = re.compile(r"^[$(]*\s*-?[\d,]*\d(\.\d+)?\s*\)?\s*%?$|^[\u2014\u2013-]+$")
_OPENERS = {"$", "(", "$(", "($"}
_CLOSERS = {")", "%", ")%", "%)"}


_PAREN_SPACE = re.compile(r"\(\s+|\s+\)|\$\s+")


def _cell_text(cell: Tag) -> str:
    text = _SPACES.sub(" ", cell.get_text(" ")).strip()
    return _PAREN_SPACE.sub(lambda m: m.group(0).strip(), text)


def _merge_cells(cells: list[str]) -> list[str]:
    """Drop spacer cells and glue currency/paren/percent fragments to their numbers."""
    out: list[str] = []
    pending = ""
    for text in cells:
        if not text:
            continue
        if text in _OPENERS:
            pending += text
            continue
        if out and text in _CLOSERS and not pending:
            out[-1] += text
            continue
        out.append(pending + text)
        pending = ""
    if pending:
        out.append(pending)
    return out


def _is_numeric(text: str) -> bool:
    return bool(_NUMERIC_CELL.match(text))


def table_to_markdown(table: Tag) -> str | None:
    """Render a *data* table as GitHub markdown; ``None`` for layout tables.

    SEC filings use tables both for financial data and for layout (bullets, signatures,
    two-column headings). Only tables with at least two rows holding numeric cells are
    converted; header rows (before the first numeric row) are kept so that each value
    stays next to its period/column label.
    """
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        if not isinstance(tr, Tag):
            continue
        cells = [_cell_text(c) for c in tr.find_all(["td", "th"]) if isinstance(c, Tag)]
        merged = _merge_cells(cells)
        if merged:
            rows.append(merged)
    numeric_rows = [i for i, r in enumerate(rows) if sum(_is_numeric(c) for c in r[1:]) >= 1]
    if len(numeric_rows) < 2:
        return None
    first = numeric_rows[0]
    header, body = rows[:first], rows[first:]
    width = max(len(r) for r in body)

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"

    out = [line(r) for r in header]
    out.append("| " + " | ".join(["---"] * width) + " |")
    out += [line(r) for r in body]
    return "\n".join(out)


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


def html_to_text(html: str, table_mode: TableMode = "flat") -> str:
    """Convert a filing's HTML into normalised text.

    * drops scripts, styles and hidden inline-XBRL headers;
    * block elements become line breaks; data tables become markdown
      (``table_mode="markdown"``) or rows of space-separated cells (``"flat"``);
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
    if table_mode == "markdown":
        for table in soup.find_all("table"):
            if not isinstance(table, Tag) or table.find_parent("table") is not None:
                continue
            md = table_to_markdown(table)
            if md is not None:
                table.replace_with(NavigableString("\n" + md + "\n"))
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
