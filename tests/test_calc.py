"""Offline tests for the deterministic calculator used by the agent."""

from __future__ import annotations

import pytest

from edgarproof.agent.calc import (
    CalcSpec,
    OperandSpec,
    appears_in,
    parse_operand,
    run_calculations,
)


@pytest.mark.parametrize(
    ("text", "value", "scale", "percent", "dollars"),
    [
        ("$14.5 billion", 14.5e9, "billion", False, True),
        ("(10,318)", -10318.0, "", False, False),
        ("32.0%", 32.0, "", True, False),
        ("1,200", 1200.0, "", False, False),
        ("$1,612 million", 1612e6, "million", False, True),
    ],
)
def test_parse_operand(text: str, value: float, scale: str, percent: bool, dollars: bool) -> None:
    op = parse_operand(text)
    assert op is not None
    assert op.value == pytest.approx(value)
    assert (op.scale, op.percent, op.dollars) == (scale, percent, dollars)


def test_parse_operand_without_a_number() -> None:
    assert parse_operand("n/a") is None


def test_operands_must_appear_in_the_cited_text() -> None:
    assert appears_in(parse_operand("$1,200 million"), "Revenue 1,200 980")  # type: ignore[arg-type]
    assert appears_in(parse_operand("$1,200 million"), "value 1200000000 USD")  # type: ignore[arg-type]
    assert appears_in(parse_operand("$4.4 billion"), "consideration of $4,409")  # type: ignore[arg-type]
    assert not appears_in(parse_operand("1,250"), "Revenue 1,200 980")  # type: ignore[arg-type]
    # A precise figure is not accepted as a rounding of a different one.
    assert not appears_in(parse_operand("4,401"), "consideration of $4,409")  # type: ignore[arg-type]


EVIDENCE = {
    "E1": "ACME income statement (in millions): Revenue 4,800 4,000; Operating income 1,200 1,100",
    "E2": "Globex: Revenue 9,000; Operating income 2,250",
}


def _spec(op: str, a: str, sa: str, b: str, sb: str, **kw: str) -> CalcSpec:
    return CalcSpec(
        op=op,
        label=kw.get("label", "x"),
        a=OperandSpec(a, sa, kw.get("la", "")),
        b=OperandSpec(b, sb, kw.get("lb", "")),
        unit=kw.get("unit", ""),
    )


def test_ratio_change_difference_and_chained_compare() -> None:
    specs = [
        _spec("ratio", "1,200", "E1", "4,800", "E1", label="ACME operating margin"),
        _spec("ratio", "2,250", "E2", "9,000", "E2", label="Globex operating margin"),
        _spec("compare", "", "C1", "", "C2", label="Operating margin", la="ACME", lb="Globex"),
        _spec("change", "4,000", "E1", "4,800", "E1", label="ACME revenue", unit="million"),
        _spec("difference", "9,000", "E2", "4,800", "E1", label="Revenue gap"),
    ]
    claims, notes = run_calculations(specs, EVIDENCE)
    assert notes == []
    texts = [c.text for c in claims]
    assert texts[0] == "ACME operating margin: 25.0% (calculated as 1,200 / 4,800)"
    assert texts[1].startswith("Globex operating margin: 25.0%")
    assert texts[2] == "Operating margin: ACME (25.0%) is about the same as Globex (25.0%)"
    assert texts[3] == "ACME revenue: increased by 800 million, or 20.0% (from 4,000 to 4,800)"
    assert texts[4].startswith("Revenue gap: 4,200 ")
    # citations follow the operands, through chained calculations too
    assert claims[2].citations == ["E1", "E2"]
    assert claims[4].citations == ["E2", "E1"]


def test_compare_reports_the_direction() -> None:
    claims, _ = run_calculations(
        [
            _spec(
                "compare",
                "2,250",
                "E2",
                "1,200",
                "E1",
                label="Operating income",
                la="Globex",
                lb="ACME",
            )
        ],
        EVIDENCE,
    )
    assert claims[0].text == "Operating income: Globex (2,250) is higher than ACME (1,200)"


def test_change_downwards_has_a_sign_free_amount() -> None:
    claims, _ = run_calculations(
        [_spec("change", "1,200", "E1", "1,100", "E1", label="Operating income")], EVIDENCE
    )
    assert claims[0].text.startswith("Operating income: decreased by 100, or 8.3%")


def test_invalid_requests_are_rejected_not_guessed() -> None:
    specs = [
        _spec("ratio", "1,250", "E1", "4,800", "E1"),  # 1,250 is not in E1
        _spec("ratio", "1,200", "E9", "4,800", "E1"),  # unknown evidence id
        _spec("ratio", "1,200", "E1", "0", "E1"),  # 0 not in the text
        _spec("median", "1,200", "E1", "4,800", "E1"),  # unknown operation
        _spec("ratio", "$1.2 billion", "E1", "4,800", "E1"),  # mixed scales
    ]
    evidence = {**EVIDENCE, "E1": EVIDENCE["E1"] + " total $1.2 billion"}
    claims, notes = run_calculations(specs, evidence)
    assert claims == []
    assert len(notes) == 5


# --- ratio operands must belong to the same company and period ----------------------------
from edgarproof.agent.calc import EvidenceInfo  # noqa: E402

RATIO_EVIDENCE = {
    "E1": EvidenceInfo(
        "Operating income 158,063 133,050", ticker="AAA", fiscal_year=2026, concept="op"
    ),
    "E2": EvidenceInfo(
        "Total net sales 478,834 416,161", ticker="AAA", fiscal_year=2026, concept="rev"
    ),
    "E3": EvidenceInfo(
        "Operating income 155,237 128,528", ticker="BBB", fiscal_year=2026, concept="op"
    ),
    "E4": EvidenceInfo(
        "Total revenue 331,839 281,724", ticker="BBB", fiscal_year=2026, concept="rev"
    ),
}


def test_ratio_with_operands_from_different_companies_is_refused() -> None:
    claims, notes = run_calculations(
        [_spec("ratio", "155,237", "E3", "478,834", "E2", label="BBB operating margin")],
        RATIO_EVIDENCE,
    )
    assert claims == []
    assert len(notes) == 1 and "different companies" in notes[0]


def test_ratio_denominator_is_repicked_from_the_numerator_company() -> None:
    evidence = {
        **RATIO_EVIDENCE,
        # the denominator figure is also present in BBB's own passage
        "E5": EvidenceInfo("Total revenue 478,834 and 331,839", ticker="BBB", fiscal_year=2026),
    }
    claims, notes = run_calculations(
        [_spec("ratio", "155,237", "E3", "478,834", "E2", label="BBB margin")], evidence
    )
    # E2 (AAA) holds 478,834, which also occurs in BBB's E5: the denominator is re-picked.
    assert notes == []
    assert claims[0].citations == ["E3", "E5"]


def test_ratio_within_one_company_is_kept() -> None:
    claims, notes = run_calculations(
        [_spec("ratio", "155,237", "E3", "331,839", "E4", label="BBB operating margin")],
        RATIO_EVIDENCE,
    )
    assert notes == []
    assert claims[0].text.startswith("BBB operating margin: 46.8%")


def test_ratio_of_facts_from_different_fiscal_years_is_refused() -> None:
    evidence = {
        "E1": EvidenceInfo("Operating income 1,200", ticker="AAA", fiscal_year=2026, concept="op"),
        "E2": EvidenceInfo("Revenue 4,000", ticker="AAA", fiscal_year=2024, concept="rev"),
    }
    claims, notes = run_calculations([_spec("ratio", "1,200", "E1", "4,000", "E2")], evidence)
    assert claims == []
    assert "different fiscal years" in notes[0]


def test_ratio_of_text_passages_from_different_filings_is_allowed() -> None:
    # A prior-year column lives in a later filing, so filing years alone do not decide.
    evidence = {
        "E1": EvidenceInfo("Operating income 1,200", ticker="AAA"),
        "E2": EvidenceInfo("Revenue 4,800", ticker="AAA"),
    }
    claims, notes = run_calculations([_spec("ratio", "1,200", "E1", "4,800", "E2")], evidence)
    assert notes == [] and claims[0].text.startswith("x: 25.0%")


def test_compare_across_companies_is_still_allowed() -> None:
    claims, notes = run_calculations(
        [_spec("compare", "158,063", "E1", "155,237", "E3", la="AAA", lb="BBB")],
        RATIO_EVIDENCE,
    )
    assert notes == [] and "higher than" in claims[0].text


# --- chronological order, labels and relevance of injected calculations ------------------
CHANGE_EVIDENCE = {
    "E1": "The company had approximately 13,000 full-time employees as of December 31, 2023.",
    "E2": "The company had approximately 14,000 full-time employees as of December 31, 2024.",
    "E3": "Loss from operations was $17,729 million in 2024 and $16,120 million in 2023.",
}
HOW_CHANGED = "How did the company's full-time employee count change from 2023 to 2024?"


def test_difference_across_periods_is_later_minus_earlier() -> None:
    # operands given newest first, as a model may do
    claims, notes = run_calculations(
        [_spec("difference", "13,000", "E1", "14,000", "E2", label="Change from 2023 to 2024")],
        CHANGE_EVIDENCE,
        question=HOW_CHANGED,
    )
    assert notes == []
    assert "increase of 1,000" in claims[0].text
    assert "-1,000" not in claims[0].text
    assert "from 13,000 to 14,000" in claims[0].text


def test_difference_across_periods_reports_a_decrease() -> None:
    evidence = {
        "E1": "The company had approximately 14,000 full-time employees as of December 31, 2023.",
        "E2": "The company had approximately 13,000 full-time employees as of December 31, 2024.",
    }
    claims, _ = run_calculations(
        [_spec("difference", "14,000", "E1", "13,000", "E2", label="Change")],
        evidence,
        question=HOW_CHANGED,
    )
    assert "decrease of 1,000" in claims[0].text
    assert "from 14,000 to 13,000" in claims[0].text


def test_change_operands_given_newest_first_are_reordered() -> None:
    claims, _ = run_calculations(
        [_spec("change", "14,000", "E2", "13,000", "E1", label="Employee change")],
        CHANGE_EVIDENCE,
        question=HOW_CHANGED,
    )
    assert "increased by 1,000" in claims[0].text
    assert "from 13,000 to 14,000" in claims[0].text


def test_operand_years_in_labels_set_the_order() -> None:
    claims, _ = run_calculations(
        [
            _spec(
                "difference",
                "13,000",
                "E1",
                "14,000",
                "E2",
                label="Change",
                la="2023",
                lb="2024",
            )
        ],
        {"E1": "employees 13,000 and 14,000", "E2": "employees 13,000 and 14,000"},
        question=HOW_CHANGED,
    )
    assert "increase of 1,000" in claims[0].text


def test_difference_without_periods_keeps_the_given_order() -> None:
    claims, _ = run_calculations(
        [_spec("difference", "9,000", "E2", "4,800", "E1", label="Difference in revenue")],
        EVIDENCE,
        question="What is the difference in revenue?",
    )
    assert "calculated as 9,000 - 4,800" in claims[0].text


def test_ratio_is_not_labelled_as_a_percentage_change() -> None:
    claims, _ = run_calculations(
        [
            _spec(
                "ratio",
                "16,120",
                "E3",
                "17,729",
                "E3",
                label="Percentage change in operating loss from 2023 to 2024",
            )
        ],
        CHANGE_EVIDENCE,
        question="What was the operating loss as a percentage of revenue?",
    )
    assert len(claims) == 1
    assert "90.9%" in claims[0].text
    assert not claims[0].text.lower().startswith("percentage change")
    assert "ratio, not a change" in claims[0].text


def test_ratio_not_asked_by_the_question_is_not_injected() -> None:
    claims, notes = run_calculations(
        [_spec("ratio", "16,120", "E3", "17,729", "E3", label="Percentage change")],
        CHANGE_EVIDENCE,
        question="How did the operating loss change in 2024?",
    )
    assert claims == []
    assert notes and "not requested" in notes[0]


def test_change_not_asked_by_the_question_is_not_injected() -> None:
    claims, notes = run_calculations(
        [_spec("change", "13,000", "E1", "14,000", "E2", label="Change")],
        CHANGE_EVIDENCE,
        question="How many full-time employees did the company have at the end of 2024?",
    )
    assert claims == []
    assert notes and "not requested" in notes[0]


def test_calculations_asked_by_the_question_are_kept() -> None:
    claims, _ = run_calculations(
        [_spec("change", "13,000", "E1", "14,000", "E2", label="Change")],
        CHANGE_EVIDENCE,
        question=HOW_CHANGED,
    )
    assert len(claims) == 1
    claims, _ = run_calculations(
        [_spec("ratio", "1,200", "E1", "4,800", "E1", label="ACME operating margin")],
        EVIDENCE,
        question="What was ACME's operating margin?",
    )
    assert len(claims) == 1
