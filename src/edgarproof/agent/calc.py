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
    #: The operands were put in chronological order (a later than b for "difference").
    swap: bool = False
    chronological: bool = False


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


def _chronological_text(
    label: str, diff: float, amount: str, later: Operand, earlier: Operand
) -> str:
    if diff == 0:
        return f"{label}: unchanged at {later.text}"
    direction = "increase" if diff > 0 else "decrease"
    return f"{label}: {direction} of {amount} (from {earlier.text} to {later.text})"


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
        if calc.swap:
            a, b = b, a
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
        if calc.swap:
            # Chronological: the later period minus the earlier one.
            a, b = b, a
        diff = a.value - b.value
        amount = _fmt_amount(diff, (a, b), calc.unit)
        if calc.chronological:
            return Outcome(_chronological_text(label, diff, amount, a, b), diff, False)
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


def _repick_denominator(
    denominator: Operand,
    numerator: EvidenceInfo,
    evidence_text: Mapping[str, str | EvidenceInfo],
) -> str | None:
    """An evidence id of the numerator's company (and fiscal year, for facts) that holds
    the denominator's number, or None."""
    if not numerator.ticker:
        return None
    for eid, value in evidence_text.items():
        info = _info(value)
        if info.ticker.upper() != numerator.ticker.upper():
            continue
        if (
            numerator.fiscal_year is not None
            and info.fiscal_year is not None
            and info.fiscal_year != numerator.fiscal_year
            and numerator.fiscal_year not in years_in(info.text)
        ):
            continue
        if appears_in(denominator, info.text):
            return eid
    return None


def _from_result(outcome: Outcome) -> Operand:
    text = f"{outcome.value:.1f}%" if outcome.percent else f"{outcome.value:,.2f}"
    return Operand(text=text, value=outcome.value, scale="", percent=outcome.percent, dollars=False)


@dataclass(frozen=True)
class EvidenceInfo:
    """Where an evidence passage comes from."""

    text: str
    ticker: str = ""
    fiscal_year: int | None = None
    #: XBRL concept for facts evidence; "" for text passages.
    concept: str = ""


_YEAR = re.compile(r"\b(?:FY\s?)?((?:19|20)\d{2})\b", re.I)


def years_in(text: str) -> set[int]:
    return {int(m.group(1)) for m in _YEAR.finditer(text)}


def _info(value: str | EvidenceInfo) -> EvidenceInfo:
    return value if isinstance(value, EvidenceInfo) else EvidenceInfo(text=value)


def _fact_period(info: EvidenceInfo, label: str) -> set[int]:
    """Fiscal years a facts operand can stand for: its own, or a year named in the label."""
    if info.fiscal_year is None:
        return set()
    return {info.fiscal_year} | years_in(label)


def _period_conflict(a: tuple[EvidenceInfo, str], b: tuple[EvidenceInfo, str]) -> str | None:
    """Why two ratio operands cannot be from the same company and period, or None."""
    (ia, la), (ib, lb) = a, b
    if ia.ticker and ib.ticker and ia.ticker.upper() != ib.ticker.upper():
        return f"operands come from different companies ({ia.ticker} vs {ib.ticker})"
    fa, fb = _fact_period(ia, la), _fact_period(ib, lb)
    if fa and fb and not (fa & fb):
        return f"operands come from different fiscal years ({sorted(fa)} vs {sorted(fb)})"
    # A text passage may hold several years in columns; a year named in the operand's
    # own label must at least occur in the passage it is taken from.
    for info, label in (a, b):
        named = years_in(label)
        if named and info.fiscal_year is None and not (named & years_in(info.text)):
            return f"the period {sorted(named)} is not in the cited passage"
    la_years, lb_years = years_in(la), years_in(lb)
    if la_years and lb_years and not (la_years & lb_years):
        return (
            f"operands are labelled with different years ({sorted(la_years)} vs {sorted(lb_years)})"
        )
    return None


_PCT_CHANGE = re.compile(
    r"\b(?:percent(?:age)?\s+(?:change|increase|decrease|growth)|growth(?:\s+rate)?|"
    r"change|increase[ds]?|decrease[ds]?|grew|growth)\b",
    re.I,
)
_ASKS = {
    "ratio": re.compile(
        r"\b(?:ratio|margins?|share|percent(?:age)?|proportion|portion|fraction|"
        r"how\s+(?:large|much)\s+(?:a|of)|relative\s+to|as\s+a\s+(?:percent\w*|share))\b|%",
        re.I,
    ),
    "change": re.compile(
        r"\b(?:chang\w*|grow\w*|grew|increas\w*|decreas\w*|declin\w*|fell|fall|"
        r"drop\w*|rose|rise|risen|evolv\w*|trend\w*|difference|more|less|reduc\w*)\b",
        re.I,
    ),
    "compare": re.compile(
        r"\b(?:which|compar\w*|versus|vs|higher|lower|larger|smaller|more|less|faster|"
        r"slower|bigger|greater|exceed\w*|or)\b",
        re.I,
    ),
}
_ASKS["difference"] = _ASKS["change"]


def question_asks_for(op: str, question: str) -> bool:
    """True if the question asks for this kind of calculation (or no question is given)."""
    if not question.strip():
        return True
    pattern = _ASKS.get(op)
    return True if pattern is None else bool(pattern.search(question))


def _operand_year(label: str, info: tuple[EvidenceInfo, str] | None) -> int | None:
    """The period an operand belongs to: a year in its label, else a fact's fiscal year."""
    years = years_in(label)
    if len(years) == 1:
        return next(iter(years))
    if info is not None and info[0].fiscal_year is not None:
        return info[0].fiscal_year
    return None


_SENTENCE = re.compile(r"[^.;\n]*[.;\n]?|[^.;\n]+$")


def _passage_year(operand: Operand, text: str) -> int | None:
    """The single year in the sentence of a passage that holds the operand, if exactly one."""
    found: set[int] = set()
    for sentence in re.split(r"(?<=[.;])\s+|\n+", text):
        if sentence.strip() and appears_in(operand, sentence):
            years = years_in(sentence)
            if len(years) != 1:
                return None
            found |= years
    return next(iter(found)) if len(found) == 1 else None


def _ratio_label(label: str) -> str:
    """A ratio is a share of the denominator, not a change: do not call it a change."""
    if _PCT_CHANGE.search(label):
        cleaned = _PCT_CHANGE.sub("", label)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,:-")
        return f"{cleaned} (ratio, not a change)" if cleaned else "ratio (not a change)"
    return label


def _chronological_order(
    spec: CalcSpec,
    operands: Sequence[Operand],
    infos: Sequence[tuple[EvidenceInfo, str] | None],
) -> tuple[bool, bool]:
    """(swap operands?, periods known and different?) for change and difference."""
    if spec.op not in ("change", "difference"):
        return False, False
    years = []
    for side, operand, info in zip((spec.a, spec.b), operands, infos, strict=True):
        year = _operand_year(side.label, info)
        if info is not None and not years_in(side.label):
            year = _passage_year(operand, info[0].text) or year
        years.append(year)
    ya, yb = years
    if ya is None or yb is None or ya == yb:
        return False, False
    # "change": a is the earlier period, b the later; "difference": a - b is later minus earlier.
    swap = (spec.op == "change" and ya > yb) or (spec.op == "difference" and ya < yb)
    return swap, True


def _resolve_operands(
    cid: str,
    spec: CalcSpec,
    evidence_text: Mapping[str, str | EvidenceInfo],
    results: Mapping[str, tuple[Outcome, list[str]]],
    notes: list[str],
) -> tuple[list[Operand], list[str], list[tuple[EvidenceInfo, str] | None]] | None:
    """Parse both operands and check each appears in its cited evidence; None if not."""
    operands: list[Operand] = []
    cites: list[str] = []
    infos: list[tuple[EvidenceInfo, str] | None] = []
    for side in (spec.a, spec.b):
        src = side.source.strip().upper()
        if src in results:
            prev, prev_cites = results[src]
            operands.append(_from_result(prev))
            cites.extend(prev_cites)
            infos.append(None)
            continue
        parsed = parse_operand(side.value)
        if parsed is None or src not in evidence_text:
            notes.append(f"{cid}: operand {side.value!r} has no valid source {side.source!r}")
            break
        info = _info(evidence_text[src])
        if not appears_in(parsed, info.text):
            notes.append(f"{cid}: {side.value!r} does not appear in {src}")
            break
        operands.append(parsed)
        cites.append(src)
        infos.append((info, side.label))
    if len(operands) != 2:
        return None
    return operands, cites, infos


def run_calculations(
    specs: Iterable[CalcSpec],
    evidence_text: Mapping[str, str | EvidenceInfo],
    limit: int = 6,
    question: str = "",
) -> tuple[list[CalcClaim], list[str]]:
    """Validate and run calculation requests.

    evidence_text maps evidence ids (E1, E2, ...) to their text, or to EvidenceInfo with
    the passage's ticker, fiscal year and concept. Returns the computed claims (citing the
    operands' evidence) and a note per rejected request. A ratio is refused when its
    operands come from different companies or fiscal years; if the denominator's number
    also occurs in evidence of the numerator's company and period, that passage is used
    instead.
    """
    claims: list[CalcClaim] = []
    notes: list[str] = []
    results: dict[str, tuple[Outcome, list[str]]] = {}
    for n, spec in enumerate(list(specs)[:limit], start=1):
        cid = f"C{n}"
        if spec.op not in OPS:
            notes.append(f"{cid}: unknown operation {spec.op!r}")
            continue
        resolved = _resolve_operands(cid, spec, evidence_text, results, notes)
        if resolved is None:
            continue
        operands, cites, infos = resolved
        if spec.op == "ratio" and infos[0] is not None and infos[1] is not None:
            problem = _period_conflict(infos[0], infos[1])
            if problem:
                fixed = _repick_denominator(operands[1], infos[0][0], evidence_text)
                if fixed is None:
                    notes.append(f"{cid}: ratio refused, {problem}")
                    continue
                cites[1] = fixed
                infos[1] = (_info(evidence_text[fixed]), spec.b.label)
        if not question_asks_for(spec.op, question):
            notes.append(f"{cid}: {spec.op} not requested by the question")
            continue
        label = spec.label
        swap, chronological = _chronological_order(spec, operands, infos)
        if spec.op == "ratio":
            label = _ratio_label(label)
        calc = Calculation(
            op=spec.op,  # narrowed by the OPS check above
            label=label,
            swap=swap,
            chronological=chronological,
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
