"""Graph state. Plain TypedDicts so checkpoints serialise without custom types."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal

# pydantic (RunResult) needs typing_extensions.TypedDict on Python < 3.12.
from typing_extensions import NotRequired, TypedDict

Status = Literal["answered", "reviewed", "abstained", "rejected"]


Tool = Literal["text", "facts"]


class SubQuery(TypedDict):
    query: str
    tickers: list[str]
    fiscal_years: list[int]
    items: list[str]
    #: "text" = hybrid search over 10-K text; "facts" = XBRL financial facts lookup.
    tool: NotRequired[Tool]
    #: Metric names or XBRL concepts for tool="facts".
    metrics: NotRequired[list[str]]


class Evidence(TypedDict):
    node_id: str
    query: str
    score: float
    ticker: str
    fiscal_year: int
    item: str
    item_title: str
    accession: str
    source_url: str
    char_start: int | None
    char_end: int | None
    text: str
    #: "text" (a 10-K chunk) or "fact" (an XBRL value); absent in pre-0.4 checkpoints.
    kind: NotRequired[Literal["text", "fact"]]


class Claim(TypedDict):
    text: str
    citations: list[str]
    #: True for a figure computed by the agent's calculator from cited operands.
    computed: NotRequired[bool]


class ClaimCheck(TypedDict):
    claim: int
    supported: bool
    reason: str


class NodeMetric(TypedDict):
    """Wall time and LLM usage of one node execution (accumulated per thread)."""

    node: str
    ms: float
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    estimated: bool


class RetrieveTask(TypedDict):
    """Payload of one parallel retrieval branch (sent with Send)."""

    sub_query: SubQuery


def merge_evidence(left: list[Evidence], right: list[Evidence]) -> list[Evidence]:
    """Append new evidence, de-duplicating by chunk id (keeps first position, best score)."""
    out = list(left)
    index = {e["node_id"]: i for i, e in enumerate(out)}
    for ev in right:
        i = index.get(ev["node_id"])
        if i is None:
            index[ev["node_id"]] = len(out)
            out.append(ev)
        elif ev["score"] > out[i]["score"]:
            out[i] = {**out[i], "score": ev["score"]}
    return out


class AgentState(TypedDict, total=False):
    question: str
    sub_queries: list[SubQuery]
    evidence: Annotated[list[Evidence], merge_evidence]
    attempts: int
    sufficient: bool
    grade_reason: str
    claims: list[Claim]
    missing: list[str]
    #: node ids of the evidence the claims' E-ids refer to (fixed at synthesis time)
    context_ids: list[str]
    #: completeness rounds done, and the parts a first draft left unanswered
    completion_round: int
    missing_hint: list[str]
    checks: list[ClaimCheck]
    answer: str
    status: Status
    review: dict[str, Any]
    llm_calls: Annotated[int, operator.add]
    trace: Annotated[list[str], operator.add]
    metrics: Annotated[list[NodeMetric], operator.add]


def evidence_id(i: int) -> str:
    """Stable citation id of the i-th (0-based) evidence item."""
    return f"E{i + 1}"
