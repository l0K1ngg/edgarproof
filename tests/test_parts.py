from edgarproof.agent.graph import COMPANY_ALIASES
from edgarproof.agent.parts import (
    change_gap,
    comparison_company_gaps,
    missing_question_parts,
)

CORPUS = {t: [2025] for t in ("AAPL", "MSFT", "NVDA", "GOOGL")}


def test_second_clause_left_out_is_detected() -> None:
    q = (
        "How many employees did Alphabet have at the end of 2024, and how much did Google "
        "Cloud revenues grow that year?"
    )
    assert missing_question_parts(q, "Alphabet had 183,323 employees at the end of 2024. [E7]") == [
        "how much did Google Cloud revenues grow that year"
    ]
    full = (
        "Alphabet had 183,323 employees at the end of 2024. [E7] Google Cloud revenues "
        "increased by $10.1 billion from 2023 to 2024. [E3]"
    )
    assert missing_question_parts(q, full) == []


def test_when_and_where_needs_a_date() -> None:
    q = "When and where is the first state attorneys general trial against Meta scheduled to begin?"
    no_date = (
        "The trial is scheduled to begin in the First Judicial District Court of New Mexico [E1]"
    )
    assert missing_question_parts(q, no_date) == ["when (the date)"]
    with_date = "The trial is scheduled to begin on February 2, 2026. [E3] It is in New Mexico."
    assert missing_question_parts(q, with_date) == []


def test_size_part_answered_by_a_figure_is_not_missing() -> None:
    q = (
        "According to its fiscal 2025 10-K, which state's operations does Costco say it is "
        "highly dependent on, and how large are they?"
    )
    a = "Costco is highly dependent on California, which comprised 26% of U.S. net sales. [E10]"
    assert missing_question_parts(q, a) == []


def test_compared_company_without_a_figure_is_detected() -> None:
    q = "Which company had more full-time employees in fiscal 2025, Apple or Microsoft?"
    only_msft = "As of June 30, 2025, Microsoft employed approximately 228,000 full-time employees."
    assert comparison_company_gaps(q, CORPUS, COMPANY_ALIASES, [only_msft], {"MSFT"}) == [
        "the figure for AAPL"
    ]
    both = only_msft + " Apple had approximately 166,000 full-time equivalent employees."
    assert comparison_company_gaps(q, CORPUS, COMPANY_ALIASES, [both], {"MSFT"}) == []
    # a claim citing Apple's filing counts even if it does not name Apple
    assert comparison_company_gaps(q, CORPUS, COMPANY_ALIASES, [only_msft], {"MSFT", "AAPL"}) == []


def test_change_question_answered_with_only_the_old_value_is_detected() -> None:
    q = "How is Mexico's tax on sweetened beverages changing, according to PepsiCo?"
    old_only = (
        "The previous tax rate on sweetened beverages in Mexico, prior to the increase "
        "effective January 1, 2026, was approximately $0.09 (1.64 Mexican pesos) per liter. [E2]"
    )
    assert change_gap(q, old_only) is not None
    both = "The tax rate increases from approximately $0.09 to approximately $0.17 per liter."
    assert change_gap(q, both) is None
    assert change_gap("What was Apple's revenue in 2025?", "Revenue was $1. [E1]") is None
