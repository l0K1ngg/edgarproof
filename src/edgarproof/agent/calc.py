"""Deterministic arithmetic for answers: ratios, changes, differences and comparisons.

Small models copy figures well but compute them badly. The agent therefore asks the model
only *which* figures to combine (each operand copied from a cited evidence passage) and
does the arithmetic here. An operand is accepted only if its number actually appears in
the evidence it cites, so a calculation can never introduce a figure the filing lacks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Op = Literal["ratio", "change", "difference", "compare"]
OPS: tuple[Op, ...] = ("ratio", "change", "difference", "compare")

_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_SCALE_FACTORS = (1.0, 1e3, 1e6, 1e9, 1e12, 1e-3, 1e-6, 1e-9, 1e-12)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
_SCALE_WORD = re.compile(r"\s*(thousand|million|billion|trillion)s?\b", re.I)
#: Two values within this relative distance are reported as "about the same".
SAME_TOLERANCE = 0.01


@dataclass(frozen=True)
class Operand:
    """A number as written in a filing, e.g. "$14.5 billion", "(10,318)" or "32.0%"."""

    text: str
    value: float  # sign applied; scale word (million, billion) applied
    scale: str  # "" or the scale word in lower case
    percent: bool
    dollars: bool

    @property
    def bare(self) -> float:
        """The written number without its scale word (130,387 for "$130,387 million")."""
        return self.value / _SCALES[self.scale] if self.scale else self.value


def parse_operand(text: str) -> Operand | None:
    """Parse one written figure; None if it holds no number."""
    t = text.strip()
    m = _NUMBER.search(t)
    if not m:
        return None
    try:
        value = float(m.group(0).replace(",", ""))
    except ValueError:  # pragma: no cover - the pattern only matches numbers
        return None
    before = t[: m.start()]
    negative = "-" in before or "\u2212" in before or ("(" in before and ")" in t[m.end() :])
    scale_m = _SCALE_WORD.match(t, m.end())
    scale = scale_m.group(1).lower() if scale_m else ""
    if scale:
        value *= _SCALES[scale]
    rest = t[m.end() :]
    return Operand(
        text=t,
        value=-value if negative else value,
        scale=scale,
        percent=rest.lstrip().startswith("%") or "percent" in rest.lower(),
        dollars="$" in before,
    )


def numbers_in(text: str) -> list[float]:
    """Every number in a passage, as written (commas removed, no scale applied)."""
    out = []
    for m in _NUMBER.finditer(text):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:  # pragma: no cover
            continue
    return out


def appears_in(operand: Operand, text: str) -> bool:
    """True if the operand's number occurs in the text (at any thousand-based scale).

    "$130,387 million" matches a table cell "130,387" and an XBRL value "130387000000";
    "$14.5 billion" matches "14,512" (a rounded form).
    """
    target = abs(operand.bare)
    if target == 0:
        return any(n == 0 for n in numbers_in(text))
    for n in numbers_in(text):
        for f in _SCALE_FACTORS:
            if abs(n * f - target) <= 1e-9 * max(target, 1.0):
                return True
            # a rounded form: the written operand has fewer significant digits
            if target >= 1 and n * f >= 1 and abs(n * f - target) / max(n * f, target) < 5e-3:
                digits = len(str(operand.bare).replace(".", "").rstrip("0").lstrip("-0"))
                if digits <= 3:
                    return True
    return False


@dataclass(frozen=True)
class Calculation:
    op: Op
    label: str
    a: Operand
    b: Operand
    a_label: str = ""
    b_label: str = ""
    unit: str = ""


@dataclass(frozen=True)
class Outcome:
    """A computed result: the sentence to show and the numeric value (for chaining)."""

    text: str
    value: float
    percent: bool


def _same_scale(a: Operand, b: Operand) -> bool:
    """Operands written at different scales ("97,690" vs "$94.83 billion") are not mixed:
    a bare table figure's scale is in a table header the operand does not carry."""
    return a.scale == b.scale or (a.percent and b.percent)


def _fmt_amount(x: float, like: Sequence[Operand], unit: str) -> str:
    if all(o.percent for o in like):
        return f"{abs(x):,.1f} percentage points"
    scale = next((o.scale for o in like if o.scale), "")
    shown = abs(x) / _SCALES[scale] if scale else abs(x)
    decimals = 0 if float(shown).is_integer() or shown >= 1000 else 2
    body = f"{shown:,.{decimals}f}"
    dollar = "$" if any(o.dollars for o in like) else ""
    suffix = f" {scale}" if scale else (f" {unit}" if unit else "")
    return f"{dollar}{body}{suffix}"


def compute(calc: Calculation) -> Outcome | None:
    """Run one calculation; None if it is undefined (division by zero, mixed scales)."""
    a, b = calc.a, calc.b
    if not _same_scale(a, b):
        return None
    label = calc.label.strip().rstrip(":") or calc.op
    if calc.op == "ratio":
        if b.value == 0:
            return None
        pct = a.value / b.value * 100
        return Outcome(f"{label}: {pct:.1f}% (calculated as {a.text} / {b.text})", pct, True)
    if calc.op == "change":
        diff = b.value - a.value
        if diff == 0:
            return Outcome(f"{label}: unchanged at {b.text}", 0.0, a.percent)
        direction = "increased" if diff > 0 else "decreased"
        amount = _fmt_amount(diff, (a, b), calc.unit)
        rel = f", or {abs(diff) / abs(a.value) * 100:.1f}%" if a.value and not a.percent else ""
        return Outcome(
            f"{label}: {direction} by {amount}{rel} (from {a.text} to {b.text})", diff, False
        )
    if calc.op == "difference":
        diff = a.value - b.value
        amount = _fmt_amount(diff, (a, b), calc.unit)
        sign = "-" if diff < 0 else ""
        return Outcome(f"{label}: {sign}{amount} (calculated as {a.text} - {b.text})", diff, False)
    # op == "compare"
    name_a = calc.a_label.strip() or "the first figure"
    name_b = calc.b_label.strip() or "the second figure"
    top = max(abs(a.value), abs(b.value))
    if top == 0 or abs(a.value - b.value) / top <= SAME_TOLERANCE:
        verdict = "about the same as"
    else:
        verdict = "higher than" if a.value > b.value else "lower than"
    prefix = f"{label}: " if calc.label.strip() else ""
    return Outcome(
        f"{prefix}{name_a} ({a.text}) is {verdict} {name_b} ({b.text})",
        a.value - b.value,
        False,
    )


@dataclass(frozen=True)
class OperandSpec:
    value: str
    source: str  # an evidence id ("E3") or an earlier calculation id ("C1")
    label: str = ""


@dataclass(frozen=True)
class CalcSpec:
    op: str
    label: str
    a: OperandSpec
    b: OperandSpec
    unit: str = ""


@dataclass(frozen=True)
class CalcClaim:
    """A computed claim: its sentence and the evidence ids that hold its operands."""

    text: str
    citations: list[str]


def _from_result(outcome: Outcome) -> Operand:
    text = f"{outcome.value:.1f}%" if outcome.percent else f"{outcome.value:,.2f}"
    return Operand(text=text, value=outcome.value, scale="", percent=outcome.percent, dollars=False)


def run_calculations(
    specs: Iterable[CalcSpec], evidence_text: Mapping[str, str], limit: int = 6
) -> tuple[list[CalcClaim], list[str]]:
    """Validate and run calculation requests.

    evidence_text maps evidence ids (E1, E2, ...) to their text. Returns the computed
    claims (citing the operands' evidence) and a note per rejected request.
    """
    claims: list[CalcClaim] = []
    notes: list[str] = []
    results: dict[str, tuple[Outcome, list[str]]] = {}
    for n, spec in enumerate(list(specs)[:limit], start=1):
        cid = f"C{n}"
        if spec.op not in OPS:
            notes.append(f"{cid}: unknown operation {spec.op!r}")
            continue
        operands: list[Operand] = []
        cites: list[str] = []
        for side in (spec.a, spec.b):
            src = side.source.strip().upper()
            if src in results:
                prev, prev_cites = results[src]
                operands.append(_from_result(prev))
                cites.extend(prev_cites)
                continue
            parsed = parse_operand(side.value)
            if parsed is None or src not in evidence_text:
                notes.append(f"{cid}: operand {side.value!r} has no valid source {side.source!r}")
                break
            if not appears_in(parsed, evidence_text[src]):
                notes.append(f"{cid}: {side.value!r} does not appear in {src}")
                break
            operands.append(parsed)
            cites.append(src)
        if len(operands) != 2:
            continue
        calc = Calculation(
            op=spec.op,  # narrowed by the OPS check above
            label=spec.label,
            a=operands[0],
            b=operands[1],
            a_label=spec.a.label,
            b_label=spec.b.label,
            unit=re.sub(r"[^A-Za-z ]", "", spec.unit)[:20].strip(),
        )
        outcome = compute(calc)
        if outcome is None:
            notes.append(f"{cid}: undefined ({spec.op} of {spec.a.value!r}, {spec.b.value!r})")
            continue
        unique = list(dict.fromkeys(cites))
        results[cid] = (outcome, unique)
        claims.append(CalcClaim(text=outcome.text, citations=unique))
    return claims, notes
