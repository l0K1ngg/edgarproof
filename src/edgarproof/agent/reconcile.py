"""Make the draft agree with the calculator.

The calculator adds exact results, but the draft may still hold its own unevaluated
formula ("(61,087 / 402,836) * 100 percent") or a comparison verdict that contradicts
the computed values. Those draft claims are removed so the computed result is the one
stated.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from edgarproof.agent.state import Claim

#: A division written out but not evaluated: "(61,087 / 402,836)", "61087 / 402836 * 100".
_FORMULA = re.compile(r"\d[\d,]*(?:\.\d+)?\s*\)?\s*(?:/|÷)\s*\(?\s*\d[\d,]*(?:\.\d+)?")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_HIGHER = re.compile(
    r"\b(?:larger|higher|greater|bigger|more|faster|exceed(?:s|ed)?|above|outpac\w*)\b", re.I
)
_LOWER = re.compile(r"\b(?:smaller|lower|less|fewer|slower|below|under)\b", re.I)
_SAME = re.compile(r"\babout the same\b", re.I)
#: computed compare line: "label: A (x) is lower than B (y)"
_COMPUTED_COMPARE = re.compile(
    r"^(?:.*?: )?(?P<a>.+?) \((?P<av>[^()]*)\) is "
    r"(?P<rel>higher than|lower than|about the same as) "
    r"(?P<b>.+?) \((?P<bv>[^()]*)\)\s*$",
    re.I,
)


def _norm(n: str) -> str:
    return n.replace(",", "").rstrip(".")


def _numbers(text: str) -> set[str]:
    return {_norm(m.group(0)) for m in _NUM.finditer(text)}


def drop_unevaluated_formulas(claims: Sequence[Claim]) -> tuple[list[Claim], list[str]]:
    """Remove draft claims that only write out a division the calculator evaluated."""
    computed_operands: list[set[str]] = []
    for c in claims:
        if c.get("computed"):
            m = re.search(r"calculated as ([^()]*)\)", c["text"])
            if m and "/" in m.group(1):
                computed_operands.append(_numbers(m.group(1)))
    kept: list[Claim] = []
    dropped: list[str] = []
    for c in claims:
        text = c["text"]
        if not c.get("computed") and _FORMULA.search(text) and computed_operands:
            nums = _numbers(text)
            if any(ops <= nums for ops in computed_operands):
                dropped.append(text)
                continue
        kept.append(c)
    return kept, dropped


def _direction(text: str) -> str | None:
    hi, lo, same = _HIGHER.search(text), _LOWER.search(text), _SAME.search(text)
    if same:
        return "same"
    if hi and not lo:
        return "higher"
    if lo and not hi:
        return "lower"
    return None


def _names(label: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", label.lower()) if len(w) > 2}


def drop_contradicting_verdicts(claims: Sequence[Claim]) -> tuple[list[Claim], list[str]]:
    """Remove draft verdicts that contradict a computed comparison of the same items."""
    comps = []
    for c in claims:
        if c.get("computed"):
            m = _COMPUTED_COMPARE.match(c["text"].strip())
            if m:
                rel = m.group("rel").lower()
                direction = (
                    "higher"
                    if rel.startswith("higher")
                    else "lower"
                    if rel.startswith("lower")
                    else "same"
                )
                comps.append((_names(m.group("a")), _names(m.group("b")), direction))
    if not comps:
        return list(claims), []
    kept: list[Claim] = []
    dropped: list[str] = []
    for c in claims:
        text = c["text"]
        d = None if c.get("computed") else _direction(text)
        if d is not None:
            low = text.lower()
            bad = False
            for a, b, comp in comps:
                pa = min((low.find(w) for w in a if w in low), default=-1)
                pb = min((low.find(w) for w in b if w in low), default=-1)
                if pa < 0 or pb < 0:
                    continue
                # direction of the draft verdict as "first mentioned item vs second"
                stated = d if pa < pb else {"higher": "lower", "lower": "higher", "same": "same"}[d]
                if stated != comp:
                    bad = True
            if bad:
                dropped.append(text)
                continue
        kept.append(c)
    return kept, dropped


def reconcile(claims: Sequence[Claim]) -> tuple[list[Claim], list[str]]:
    claims, d1 = drop_unevaluated_formulas(claims)
    claims, d2 = drop_contradicting_verdicts(claims)
    return claims, d1 + d2
