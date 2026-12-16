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
