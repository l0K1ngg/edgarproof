from __future__ import annotations

from edgarproof.ingestion.html import html_to_text
from edgarproof.ingestion.sections import ITEM_TITLES_10K, split_10k_sections


def test_html_to_text_cleans_noise(sample_html: str) -> None:
    text = html_to_text(sample_html)
    assert "HIDDEN XBRL FACT" not in text  # ix:header / display:none removed
    assert ".x{color" not in text  # styles removed
    assert "Form 10-K |" not in text  # running page footers removed
    assert "Item 1A. Risk Factors" in text  # nbsp normalised
    assert "\n\n" not in text


def test_splits_all_items_in_order(sample_html: str) -> None:
    text = html_to_text(sample_html)
    sections = split_10k_sections(text)
    assert [s.item for s in sections] == list(ITEM_TITLES_10K)
    by_item = {s.item: s for s in sections}
    # the body, not the table of contents, is selected
    assert "single contract manufacturer located in Taiwan" in by_item["1A"].text
    assert "Total net revenue increased 18%" in by_item["7"].text
    # spans index the source text exactly
    for s in sections:
        assert text[s.start : s.end] == s.text
        assert s.text.startswith(f"Item {s.item}.")


def test_ignores_cross_references_and_8k_items() -> None:
    text = "\n".join(
        [
            "Item 1. Business",
            "We make robots. " * 5,
            "Item 7 of this report discusses results.",
            "Item 5.02 Departure of Directors",
            "Item 1A. Risk Factors",
            "Supply risk. " * 5,
        ]
    )
    assert [s.item for s in split_10k_sections(text)] == ["1", "1A"]


def test_prefers_titled_headings_over_running_headers() -> None:
    text = "\n".join(
        [
            "ITEM 1. BUSINESS",
            "body one",
            "Item 1",  # running header on a later page
            "more body one",
            "ITEM 1A. RISK FACTORS",
            "risks",
            "Item 1A",
            "more risks",
        ]
    )
    sections = split_10k_sections(text)
    assert [(s.item, s.start) for s in sections] == [("1", 0), ("1A", text.index("ITEM 1A."))]


def test_no_items_returns_empty() -> None:
    assert split_10k_sections("just some text without headings") == []


# ruff: noqa: E501 -- inline HTML fixture rows
INCOME_TABLE = """
<html><body><div><span>CONSOLIDATED STATEMENTS OF OPERATIONS</span></div>
<table>
<tr><td></td><td colspan="3"><span>Years ended</span></td></tr>
<tr><td></td><td><span>December 31, 2025</span></td><td></td><td><span>December 31, 2024</span></td></tr>
<tr><td><span>Net sales</span></td><td><span>$</span></td><td><span>1,250</span></td><td><span>$</span></td><td><span>1,000</span></td></tr>
<tr><td><span>Other income (expense)</span></td><td><span>(</span></td><td><span>321</span></td><td><span>)</span></td><td><span>12</span></td></tr>
<tr><td><span>Gross margin</span></td><td><span>41.5</span></td><td><span>%</span></td><td><span>40.1</span></td><td><span>%</span></td></tr>
</table>
<table><tr><td><span>Item 7.</span></td><td><span>Management's Discussion</span></td></tr></table>
</body></html>
"""


def test_markdown_tables_keep_rows_and_headers_together() -> None:
    from edgarproof.ingestion.html import html_to_text

    text = html_to_text(INCOME_TABLE, "markdown")
    assert "| Net sales | $1,250 | $1,000 |" in text
    assert "| Other income (expense) | (321) | 12 |" in text
    assert "| Gross margin | 41.5% | 40.1% |" in text
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if "December 31, 2025" in line)
    assert "December 31, 2024" in lines[header]
    assert lines[header + 1].startswith("| --- |")
    # Layout tables (no numbers) are left as plain text.
    assert "Item 7." in text
    assert "| Item 7." not in text
    flat = html_to_text(INCOME_TABLE)
    assert "|" not in flat
    assert "1,250" in flat


def test_table_to_markdown_skips_layout_tables() -> None:
    from bs4 import BeautifulSoup

    from edgarproof.ingestion.html import table_to_markdown

    soup = BeautifulSoup(INCOME_TABLE, "html.parser")
    data, layout = soup.find_all("table")
    md = table_to_markdown(data)
    assert md is not None
    assert md.count("\n") == 5
    assert table_to_markdown(layout) is None


def test_financial_statement_pages_are_labelled_item_8() -> None:
    from edgarproof.ingestion.sections import FS_TITLE, split_10k_sections

    filler = "Narrative text about the business and its results.\n" * 20
    text = (
        "Item 7. Management's Discussion and Analysis\n"
        + filler
        + "Item 8. Financial Statements and Supplementary Data\nSee the index on page F-1.\n"
        + "Item 15. Exhibit and Financial Statement Schedules\nIndex to statements\n"
        + "Consolidated Balance Sheets 65\n"  # an index entry, skipped
        + "Exhibit list.\n"
        + filler * 5
        + "Report of Independent Registered Public Accounting Firm\nOpinion text.\n"
        + "Consolidated Balance Sheets\nCash 10\nTotal assets 100\n"
        + "Item 16. Form 10-K Summary\nNone.\n"
    )
    sections = split_10k_sections(text)
    assert [s.item for s in sections] == ["7", "8", "15", "8", "16"]
    fs = sections[3]
    assert fs.title == FS_TITLE
    assert fs.text.startswith("Report of Independent Registered Public Accounting Firm")
    assert "Total assets 100" in fs.text
    assert "Exhibit list." in sections[2].text
    # A full Item 8 is left alone.
    long8 = text.replace("See the index on page F-1.", "Statements. " * 400)
    assert [s.item for s in split_10k_sections(long8)] == ["7", "8", "15", "16"]


def test_statements_printed_inside_item_7_are_labelled_item_8() -> None:
    """PepsiCo's layout: Item 8 is a pointer and the statements sit at the end of Item 7."""
    from edgarproof.ingestion.sections import FS_TITLE, split_10k_sections

    filler = "Narrative about results and risks. " * 700 + "\n"
    text = (
        "Item 7. Management's Discussion and Analysis\n"
        + filler
        + "Consolidated Statement of Income\n58\n"  # index entry in the MD&A, skipped
        + "Consolidated Balance Sheet\n60\nTotal Assets mentioned in a table of contents\n"
        + filler
        + "Consolidated Statement of Income\nNet revenue 100\n"
        + "Consolidated Balance Sheet\nCash 10\nTotal Assets 100\n"
        + "Notes to the statements. " * 900
        + "\nItem 7A. Quantitative and Qualitative Disclosures About Market Risk\nSee Item 7.\n"
        + "Item 8. Financial Statements and Supplementary Data\nSee Item 7.\n"
        + "Item 9. Changes in and Disagreements with Accountants\nNone.\n"
    )
    sections = split_10k_sections(text)
    assert [s.item for s in sections] == ["7", "8", "7A", "8", "9"]
    head, fs = sections[0], sections[1]
    assert fs.title == FS_TITLE
    assert fs.text.startswith("Consolidated Statement of Income\nNet revenue 100")
    assert "Total Assets 100" in fs.text
    assert "Narrative about results" in head.text and "Net revenue 100" not in head.text
    for s in sections:
        assert text[s.start : s.end] == s.text


def test_cross_reference_layout_still_gets_an_item_8_for_the_statements() -> None:
    """Intel's layout: no Item headings in the body, only an index at the very end."""
    from edgarproof.ingestion.pipeline import sections_with_fallback
    from edgarproof.ingestion.sections import FS_TITLE

    prose = "Business and results narrative. " * 1500 + "\n"
    text = (
        prose
        + "Index to Financial Statements\nConsolidated Balance Sheets\n59\n"  # index entry
        + "Report of Independent Registered Public Accounting Firm\nWe audited total assets.\n"
        + "Consolidated Balance Sheets\n(In Millions)\nTotal assets 196\n"
        + "Notes. " * 4000
        + "\nSupplemental details\nForm 10-K Cross-Reference Index\nItem Number Item\n"
        + "Part I\nItem 1. Business:\nPages 3-4\nItem 8. Financial Statements:\nPages 55-100\n"
    )
    sections = sections_with_fallback(text)
    assert [s.item for s in sections] == ["FULL", "8", "FULL"]
    assert sections[1].title == FS_TITLE
    assert sections[1].text.startswith("Report of Independent Registered Public Accounting Firm")
    assert "Total assets 196" in sections[1].text
    assert "Pages 55-100" in sections[2].text
    assert "".join(s.text for s in sections) == text


def test_statement_search_does_not_borrow_an_auditor_report_from_another_item() -> None:
    from edgarproof.ingestion.sections import split_10k_sections

    filler = "Narrative text about the business and its results.\n" * 20
    text = (
        "Item 8. Financial Statements and Supplementary Data\nSee F-1.\n"
        + "Item 9A. Controls and Procedures\n"
        + "Report of Independent Registered Public Accounting Firm\nInternal control opinion.\n"
        + filler
        + "Item 15. Exhibits and Financial Statement Schedules\n"
        + filler * 3
        + "Consolidated Balance Sheets\nCash 10\nTotal assets 100\n"
    )
    sections = split_10k_sections(text)
    fs = [s for s in sections if s.item == "8"][-1]
    assert fs.text.startswith("Consolidated Balance Sheets")  # not the 9A report
