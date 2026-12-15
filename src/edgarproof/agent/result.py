"""Public result types of an agent run (what the CLI, API and MCP server return)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from edgarproof.agent.state import Claim, ClaimCheck, Evidence, NodeMetric

RunStatus = Literal["answered", "reviewed", "abstained", "rejected", "pending_review"]


class RunStats(BaseModel):
    """Cost and latency accounting.

    Token and call counts cover the whole thread (including the run before a review
    pause); ``latency_ms`` is the wall time of this call only.
    """

    latency_ms: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = Field(
        default=False, description="True if the provider reported no usage (chars/4 estimate)."
    )
    cost_usd: float | None = Field(default=None, description="None unless prices are configured.")
    node_ms: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def from_metrics(
        cls,
        metrics: Sequence[NodeMetric],
        latency_ms: float,
        input_cost_per_mtok: float | None = None,
        output_cost_per_mtok: float | None = None,
    ) -> RunStats:
        node_ms: dict[str, float] = {}
        for m in metrics:
            node_ms[m["node"]] = round(node_ms.get(m["node"], 0.0) + m["ms"], 2)
        prompt = sum(m["prompt_tokens"] for m in metrics)
        completion = sum(m["completion_tokens"] for m in metrics)
        cost = None
        if input_cost_per_mtok is not None and output_cost_per_mtok is not None:
            cost = round(
                (prompt * input_cost_per_mtok + completion * output_cost_per_mtok) / 1e6, 6
            )
        return cls(
            latency_ms=round(latency_ms, 2),
            llm_calls=sum(m["llm_calls"] for m in metrics),
            prompt_tokens=prompt,
            completion_tokens=completion,
            tokens_estimated=any(m["estimated"] for m in metrics),
            cost_usd=cost,
            node_ms=node_ms,
        )


class RunResult(BaseModel):
    """Outcome of ``ResearchAgent.invoke`` / ``resume``.

    ``evidence[i]`` is the passage cited as ``E{i+1}``; each carries a character span
    into the saved filing text, so every claim can be audited.
    """

    thread_id: str | None = None
    question: str = ""
    status: RunStatus
    answer: str = ""
    claims: list[Claim] = Field(default_factory=list)
    checks: list[ClaimCheck] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    pending_review: dict[str, Any] | None = None
    reason: str = ""
    attempts: int = Field(default=0, description="Query-rewrite rounds used.")
    trace: list[str] = Field(default_factory=list)
    stats: RunStats = Field(default_factory=RunStats)

    @property
    def llm_calls(self) -> int:
        return self.stats.llm_calls
