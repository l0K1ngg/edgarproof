from __future__ import annotations

from veritas.ingestion.html import html_to_text
from veritas.ingestion.sections import ITEM_TITLES_10K, split_10k_sections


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
