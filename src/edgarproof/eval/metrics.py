"""Retrieval metrics over character spans (pure functions)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

#: A retrieved chunk counts as evidence if it overlaps a gold span by at least this many
#: characters (or the whole gold span, if shorter).
MIN_OVERLAP = 50


@dataclass(frozen=True)
class Span:
    accession: str
    start: int
    end: int


def overlaps(chunk: Span, gold: Span, min_overlap: int = MIN_OVERLAP) -> bool:
    if chunk.accession != gold.accession:
        return False
    inter = min(chunk.end, gold.end) - max(chunk.start, gold.start)
    return inter >= min(min_overlap, gold.end - gold.start)


def question_metrics(
    ranked: Sequence[Span],
    gold: Sequence[Span],
    n_relevant: int,
    k: int,
    groups: Sequence[Sequence[Span]] | None = None,
) -> dict[str, float]:
    """Metrics for one question at cutoff k.

    * recall: fraction of gold spans covered by the top-k chunks;
    * hit: 1 if any gold span is covered;
    * full_hit (evidence hit rate): 1 if all gold spans are covered (needed for multi-hop);
    * mrr: reciprocal rank of the first relevant chunk;
    * ndcg: binary-relevance nDCG with the ideal ranking of n_relevant chunks.
    """
    top = list(ranked[:k])
    # A gold span counts as covered when the chunk overlaps it or any duplicate occurrence.
    hops = list(groups) if groups is not None else [[g] for g in gold]
    covered = [any(overlaps(c, g) for c in top for g in group) for group in hops]
    rel = [any(overlaps(c, g) for g in gold) for c in top]
    first = next((i for i, r in enumerate(rel) if r), None)
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel) if r)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, max(n_relevant, 1))))
    return {
        "recall": sum(covered) / len(covered) if covered else 0.0,
        "hit": float(any(covered)),
        "full_hit": float(all(covered)) if gold else 0.0,
        "mrr": 1.0 / (first + 1) if first is not None else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
