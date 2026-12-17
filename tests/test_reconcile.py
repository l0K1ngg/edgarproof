from typing import Any

from edgarproof.agent.reconcile import reconcile


def _claims() -> list[Any]:
    draft = [
        "The share of revenue spent on R&D by Alphabet in 2025 is (61,087 / 402,836) * 100 "
        "percent.",
        "The share of revenue spent on R&D by Meta in 2025 is (57,372 / 200,966) * 100 percent.",
        "Alphabet's R&D share in 2025 is larger than Meta's R&D share in 2025.",
        "Meta spent $57,372 million on research and development in 2025.",
    ]
    computed = [
        "Alphabet's R&D share in 2025: 15.2% (calculated as 61087 / 402836)",
        "Meta's R&D share in 2025: 28.5% (calculated as 57372 / 200966)",
        "R&D share in 2025: Alphabet (15.2%) is lower than Meta (28.5%)",
    ]
    return [{"text": t, "citations": ["E1"]} for t in draft] + [
        {"text": t, "citations": ["E1"], "computed": True} for t in computed
    ]


def test_unevaluated_formulas_and_contradicting_verdict_are_dropped() -> None:
    kept, dropped = reconcile(_claims())
    texts = [c["text"] for c in kept]
    assert len(dropped) == 3
    assert not any("/" in t and "calculated as" not in t for t in texts)
    assert "Alphabet's R&D share in 2025 is larger than Meta's R&D share in 2025." not in texts
    assert "Meta spent $57,372 million on research and development in 2025." in texts
    assert "R&D share in 2025: Alphabet (15.2%) is lower than Meta (28.5%)" in texts


def test_consistent_verdict_is_kept() -> None:
    claims = _claims()
    claims[2] = {"text": "Meta's R&D share in 2025 is larger than Alphabet's.", "citations": []}
    kept, dropped = reconcile(claims)
    assert "Meta's R&D share in 2025 is larger than Alphabet's." in [c["text"] for c in kept]
    assert len(dropped) == 2


def test_reversed_wording_is_understood() -> None:
    claims = _claims()
    claims[2] = {"text": "Alphabet's R&D share is lower than Meta's.", "citations": []}
    kept, _ = reconcile(claims)
    assert "Alphabet's R&D share is lower than Meta's." in [c["text"] for c in kept]
    claims[2] = {"text": "Meta's R&D share is lower than Alphabet's.", "citations": []}
    kept, _ = reconcile(claims)
    assert "Meta's R&D share is lower than Alphabet's." not in [c["text"] for c in kept]


def test_without_computed_results_nothing_is_dropped() -> None:
    claims = [c for c in _claims() if not c.get("computed")]
    kept, dropped = reconcile(claims)
    assert kept == claims and dropped == []


def test_formula_for_other_operands_is_kept() -> None:
    claims = _claims()
    claims.append({"text": "The ratio of stores to employees is 914 / 341,000.", "citations": []})
    kept, _ = reconcile(claims)
    assert any(c["text"].startswith("The ratio of stores") for c in kept)
