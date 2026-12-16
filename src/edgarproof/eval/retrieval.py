"""Retrieval evaluation and ablations over the golden set."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from edgarproof.eval.dataset import GoldQuestion
from edgarproof.eval.metrics import Span, mean_metrics, overlaps, question_metrics
from edgarproof.indexing.store import IndexStore
from edgarproof.retrieval.filters import SearchFilters
from edgarproof.retrieval.hybrid import HybridRetriever, SearchHit

RetrieverFactory = Callable[[str], HybridRetriever]


def _gold_spans(q: GoldQuestion) -> list[Span]:
    """Gold spans, each followed by the spans of its duplicate occurrences (alternatives)."""
    spans: list[Span] = []
    for e in q.evidence:
        spans.append(Span(e.accession, e.char_start, e.char_end))
        spans.extend(Span(e.accession, a, b) for a, b in e.alternates)
    return spans


def _gold_groups(q: GoldQuestion) -> list[list[Span]]:
    """One group per gold span: the span plus its duplicate occurrences."""
    return [
        [Span(e.accession, e.char_start, e.char_end)]
        + [Span(e.accession, a, b) for a, b in e.alternates]
        for e in q.evidence
    ]


def count_relevant_chunks(store: IndexStore, gold: Sequence[Span]) -> int:
    """Chunks in the index that overlap any gold span (the ideal ranking for nDCG)."""
    n = 0
    for node in store.nodes.docs.values():
        m = node.metadata
        start = getattr(node, "start_char_idx", None)
        if start is None or "section_start" not in m:
            continue
        s = int(m["section_start"]) + int(start)
        span = Span(str(m.get("accession")), s, s + len(node.get_content()))
        n += any(overlaps(span, g) for g in gold)
    return n


def _hit_span(h: SearchHit) -> Span:
    return Span(h.accession, h.char_start or 0, h.char_end or 0)


def value_hit(q: GoldQuestion, hits: Sequence[SearchHit], k: int) -> float:
    """1.0 if a top-k chunk of the right filing contains the gold number as printed.

    Index-agnostic (works for any chunking or table rendering), so it is the metric
    used to compare flat vs markdown tables on numeric questions.
    """
    assert q.numeric is not None
    token = re.compile(r"(?<![\d.,])" + re.escape(q.numeric.text_value) + r"(?![\d]|[.,]\d)")
    return float(any(h.accession == q.numeric.accession and token.search(h.text) for h in hits[:k]))


def evaluate_retrieval(
    store: IndexStore,
    factory: RetrieverFactory,
    questions: Sequence[GoldQuestion],
    modes: Sequence[str],
    ks: Sequence[int] = (5, 10),
    use_filters: bool = False,
) -> dict[str, Any]:
    """Run every mode over the answerable questions; return metrics per mode, k and type."""
    answerable = [q for q in questions if q.answerable and q.evidence]
    gold = {q.id: _gold_spans(q) for q in answerable}
    groups = {q.id: _gold_groups(q) for q in answerable}
    n_rel = {q.id: count_relevant_chunks(store, gold[q.id]) for q in answerable}
    k_max = max(ks)
    results: dict[str, Any] = {
        "n_questions": len(answerable),
        "use_filters": use_filters,
        "ks": list(ks),
        "modes": {},
    }
    for mode in modes:
        retriever = factory(mode)
        per_q: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for q in answerable:
            filters = (
                SearchFilters(tickers=q.filters.tickers, fiscal_years=q.filters.fiscal_years)
                if use_filters
                else None
            )
            hits = retriever.search(q.question, filters=filters, top_k=k_max)
            ranked = [_hit_span(h) for h in hits]
            row: dict[str, Any] = {"id": q.id, "type": q.type}
            for k in ks:
                row[f"@{k}"] = question_metrics(
                    ranked, gold[q.id], n_rel[q.id], k, groups=groups[q.id]
                )
                if q.numeric is not None:
                    row[f"value_hit@{k}"] = value_hit(q, hits, k)
            per_q.append(row)
        elapsed = time.perf_counter() - t0
        summary: dict[str, Any] = {"latency_ms": 1000 * elapsed / max(len(answerable), 1)}
        for k in ks:
            summary[f"@{k}"] = mean_metrics([r[f"@{k}"] for r in per_q])
            by_type: dict[str, dict[str, float]] = {}
            for qtype in sorted({r["type"] for r in per_q}):
                by_type[qtype] = mean_metrics([r[f"@{k}"] for r in per_q if r["type"] == qtype])
            summary[f"@{k}_by_type"] = by_type
            numeric = [r[f"value_hit@{k}"] for r in per_q if f"value_hit@{k}" in r]
            if numeric:
                summary[f"value_hit@{k}"] = sum(numeric) / len(numeric)
        results["modes"][mode] = {"summary": summary, "per_question": per_q}
    return results


def retrieval_markdown(results: dict[str, Any], title: str) -> str:
    lines = [f"### {title}", ""]
    scope = "from gold metadata (oracle planner)" if results["use_filters"] else "off (open corpus)"
    lines.append(f"{results['n_questions']} answerable questions; filters {scope}.")
    for k in results["ks"]:
        lines += [
            "",
            f"| Mode | Recall@{k} | Hit@{k} | Evidence hit@{k} | MRR@{k} | nDCG@{k} | ms/query |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mode, data in results["modes"].items():
            s = data["summary"][f"@{k}"]
            lines.append(
                f"| {mode} | {s['recall']:.3f} | {s['hit']:.3f} | {s['full_hit']:.3f} | "
                f"{s['mrr']:.3f} | {s['ndcg']:.3f} | {data['summary']['latency_ms']:.0f} |"
            )
    k = max(results["ks"])
    if any(f"value_hit@{k}" in d["summary"] for d in results["modes"].values()):
        lines += [
            "",
            "Numeric questions: a top-k chunk of the right filing contains the XBRL value:",
            "",
        ]
        lines.append("| Mode | " + " | ".join(f"Value hit@{kk}" for kk in results["ks"]) + " |")
        lines.append("| --- |" + " ---: |" * len(results["ks"]))
        for mode, data in results["modes"].items():
            cells = [f"{data['summary'].get(f'value_hit@{kk}', 0.0):.3f}" for kk in results["ks"]]
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    types = sorted({t for d in results["modes"].values() for t in d["summary"][f"@{k}_by_type"]})
    lines += ["", f"Recall@{k} by question type:", ""]
    lines.append("| Mode | " + " | ".join(types) + " |")
    lines.append("| --- |" + " ---: |" * len(types))
    for mode, data in results["modes"].items():
        by_type = data["summary"][f"@{k}_by_type"]
        lines.append(
            f"| {mode} | " + " | ".join(f"{by_type[t]['recall']:.3f}" for t in types) + " |"
        )
    return "\n".join(lines) + "\n"
