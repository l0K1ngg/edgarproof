"""The research agent as a LangGraph StateGraph.

    START -> plan --Send x N--> retrieve --> grade --sufficient--> synthesize --> verify
                                  ^            |                      |            |
                                  |       insufficient            unanswerable   all ok -> finalize
                                  +-- rewrite <+ (attempts left)       |            |
                                               +-- (exhausted) --> abstain <-------+
                                                            unsupported -> human_review (interrupt)

Dependencies (LLM, retriever) are injected, so tests run fully offline with FakeLLM.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send, interrupt
from llama_index.core.llms.llm import LLM
from pydantic import BaseModel, Field

from veritas.agent import prompts
from veritas.agent.state import (
    AgentState,
    Claim,
    ClaimCheck,
    Evidence,
    RetrieveTask,
    SubQuery,
    evidence_id,
)
from veritas.agent.structured import complete_json
from veritas.retrieval.filters import SearchFilters
from veritas.retrieval.hybrid import HybridRetriever

ReviewPolicy = Literal["never", "on_failure", "always"]
ABSTAIN_TEXT = "I could not find sufficient evidence in the indexed filings to answer this."


# --- structured LLM outputs ---------------------------------------------------------------
class _SubQueryModel(BaseModel):
    query: str
    tickers: list[str] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    items: list[str] = Field(default_factory=list)

    def to_state(self) -> SubQuery:
        return SubQuery(
            query=self.query,
            tickers=[t.upper() for t in self.tickers],
            fiscal_years=list(self.fiscal_years),
            items=[i.upper() for i in self.items],
        )


class _Plan(BaseModel):
    sub_queries: list[_SubQueryModel] = Field(default_factory=list)


class _Grade(BaseModel):
    sufficient: bool
    reason: str = ""
    rewrites: list[_SubQueryModel] = Field(default_factory=list)


class _ClaimModel(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)


class _Synthesis(BaseModel):
    answerable: bool
    reason: str = ""
    claims: list[_ClaimModel] = Field(default_factory=list)


class _Check(BaseModel):
    claim: int
    supported: bool
    reason: str = ""


class _Verification(BaseModel):
    checks: list[_Check] = Field(default_factory=list)


@dataclass(frozen=True)
class AgentConfig:
    max_sub_queries: int = 4
    max_attempts: int = 2  # rewrite rounds after the first retrieval
    per_query_k: int = 5
    max_evidence: int = 15
    passage_chars: int = 1500
    review_policy: ReviewPolicy = "never"


def format_evidence(evidence: Sequence[Evidence], passage_chars: int) -> str:
    blocks = []
    for i, ev in enumerate(evidence):
        header = (
            f'<evidence id="{evidence_id(i)}" ticker="{ev["ticker"]}" '
            f'fiscal_year="{ev["fiscal_year"]}" item="{ev["item"]}">'
        )
        blocks.append(f"{header}\n{ev['text'][:passage_chars]}\n</evidence>")
    return "\n".join(blocks) if blocks else "<evidence>(none found)</evidence>"


def compose_answer(claims: Sequence[Claim]) -> str:
    return " ".join(f"{c['text']} [{', '.join(c['citations'])}]" for c in claims)


class ResearchAgent:
    """Builds and runs the compiled graph."""

    def __init__(
        self,
        llm: LLM,
        retriever: HybridRetriever,
        config: AgentConfig | None = None,
        corpus: dict[str, list[int]] | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.config = config or AgentConfig()
        self.corpus = corpus or {}
        self.graph: CompiledStateGraph[Any, Any, Any, Any] = self._build().compile(
            checkpointer=checkpointer
        )

    # --- graph ------------------------------------------------------------------------
    def _build(self) -> StateGraph[Any, Any, Any, Any]:
        g: StateGraph[Any, Any, Any, Any] = StateGraph(AgentState)
        g.add_node("plan", self.plan)
        g.add_node("retrieve", self.retrieve)  # type: ignore[arg-type]  # Send payload schema
        g.add_node("grade", self.grade)
        g.add_node("rewrite", self.rewrite)
        g.add_node("synthesize", self.synthesize)
        g.add_node("verify", self.verify)
        g.add_node("human_review", self.human_review)
        g.add_node("abstain", self.abstain)
        g.add_node("finalize", self.finalize)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self.fan_out, ["retrieve"])
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self.route_grade, ["synthesize", "rewrite", "abstain"])
        g.add_conditional_edges("rewrite", self.fan_out, ["retrieve"])
        g.add_conditional_edges("synthesize", self.route_synthesis, ["verify", "abstain"])
        g.add_conditional_edges("verify", self.route_verify, ["finalize", "human_review"])
        g.add_edge("human_review", "finalize")
        g.add_edge("abstain", END)
        g.add_edge("finalize", END)
        return g

    # --- helpers ----------------------------------------------------------------------
    def _context(self, state: AgentState) -> list[Evidence]:
        return list(state.get("evidence", []))[: self.config.max_evidence]

    def _evidence_text(self, state: AgentState) -> str:
        return format_evidence(self._context(state), self.config.passage_chars)

    # --- nodes --------------------------------------------------------------------------
    def plan(self, state: AgentState) -> dict[str, Any]:
        corpus = "; ".join(f"{t}: {sorted(ys)}" for t, ys in sorted(self.corpus.items()))
        prompt = prompts.PLAN.format(
            corpus=corpus or "unknown",
            max_sub=self.config.max_sub_queries,
            question=state["question"],
        )
        plan, calls = complete_json(self.llm, prompt, _Plan)
        subs = [s.to_state() for s in plan.sub_queries][: self.config.max_sub_queries]
        if not subs:
            subs = [SubQuery(query=state["question"], tickers=[], fiscal_years=[], items=[])]
        return {
            "sub_queries": subs,
            "attempts": 0,
            "llm_calls": calls,
            "trace": [f"plan: {len(subs)} sub-queries"],
        }

    def fan_out(self, state: AgentState) -> list[Send]:
        return [Send("retrieve", RetrieveTask(sub_query=q)) for q in state["sub_queries"]]

    def retrieve(self, task: RetrieveTask) -> dict[str, Any]:
        sq = task["sub_query"]
        filters = SearchFilters(
            tickers=sq["tickers"], fiscal_years=sq["fiscal_years"], items=sq["items"]
        )
        hits = self.retriever.search(sq["query"], filters=filters, top_k=self.config.per_query_k)
        evidence = [
            Evidence(
                node_id=h.node_id,
                query=sq["query"],
                score=h.score,
                ticker=h.ticker,
                fiscal_year=h.fiscal_year,
                item=h.item,
                item_title=h.item_title,
                accession=h.accession,
                source_url=h.source_url,
                char_start=h.char_start,
                char_end=h.char_end,
                text=h.text,
            )
            for h in hits
        ]
        return {"evidence": evidence, "trace": [f"retrieve {sq['query']!r}: {len(hits)} hits"]}

    def grade(self, state: AgentState) -> dict[str, Any]:
        if not state.get("evidence"):
            return {
                "sufficient": False,
                "grade_reason": "no evidence retrieved",
                "trace": ["grade: no evidence"],
            }
        prompt = prompts.GRADE.format(
            question=state["question"],
            max_sub=self.config.max_sub_queries,
            evidence=self._evidence_text(state),
        )
        grade, calls = complete_json(self.llm, prompt, _Grade)
        update: dict[str, Any] = {
            "sufficient": grade.sufficient,
            "grade_reason": grade.reason,
            "llm_calls": calls,
            "trace": [f"grade: sufficient={grade.sufficient}"],
        }
        if not grade.sufficient and grade.rewrites:
            update["sub_queries"] = [r.to_state() for r in grade.rewrites][
                : self.config.max_sub_queries
            ]
        return update

    def route_grade(self, state: AgentState) -> str:
        if state.get("sufficient"):
            return "synthesize"
        if state.get("attempts", 0) < self.config.max_attempts:
            return "rewrite"
        return "abstain"

    def rewrite(self, state: AgentState) -> dict[str, Any]:
        attempts = state.get("attempts", 0) + 1
        subs = state["sub_queries"]
        if not state.get("evidence"):
            # Nothing matched the filters at all: retry the original question unfiltered.
            subs = [SubQuery(query=state["question"], tickers=[], fiscal_years=[], items=[])]
        return {
            "attempts": attempts,
            "sub_queries": subs,
            "trace": [f"rewrite #{attempts}: {[s['query'] for s in subs]}"],
        }

    def synthesize(self, state: AgentState) -> dict[str, Any]:
        prompt = prompts.SYNTHESIZE.format(
            question=state["question"], evidence=self._evidence_text(state)
        )
        out, calls = complete_json(self.llm, prompt, _Synthesis)
        claims = [Claim(text=c.text, citations=c.citations) for c in out.claims]
        if not out.answerable or not claims:
            return {
                "claims": [],
                "sufficient": False,
                "grade_reason": out.reason or "model declined",
                "llm_calls": calls,
                "trace": ["synthesize: unanswerable"],
            }
        return {
            "claims": claims,
            "llm_calls": calls,
            "trace": [f"synthesize: {len(claims)} claims"],
        }

    def route_synthesis(self, state: AgentState) -> str:
        return "verify" if state.get("claims") else "abstain"

    def verify(self, state: AgentState) -> dict[str, Any]:
        context = self._context(state)
        valid_ids = {evidence_id(i) for i in range(len(context))}
        claims = state["claims"]
        checks: list[ClaimCheck] = []
        to_ask: list[int] = []
        for i, c in enumerate(claims):
            if not c["citations"] or not set(c["citations"]) <= valid_ids:
                checks.append(
                    ClaimCheck(claim=i, supported=False, reason="missing/invalid citation")
                )
            else:
                to_ask.append(i)
        calls = 0
        if to_ask:
            cited = sorted(
                {cid for i in to_ask for cid in claims[i]["citations"]}, key=lambda s: int(s[1:])
            )
            limit = self.config.passage_chars
            ev_text = "\n".join(
                f'<evidence id="{cid}">\n{context[int(cid[1:]) - 1]["text"][:limit]}\n</evidence>'
                for cid in cited
            )
            claims_text = "\n".join(
                f"Claim {i}: {claims[i]['text']} (cites {', '.join(claims[i]['citations'])})"
                for i in to_ask
            )
            out, calls = complete_json(
                self.llm, prompts.VERIFY.format(claims=claims_text, evidence=ev_text), _Verification
            )
            by_claim = {v.claim: v for v in out.checks}
            for i in to_ask:
                verdict = by_claim.get(i)
                checks.append(
                    ClaimCheck(
                        claim=i,
                        supported=bool(verdict and verdict.supported),
                        reason=verdict.reason if verdict else "verifier gave no verdict",
                    )
                )
        checks.sort(key=lambda c: c["claim"])
        n_ok = sum(c["supported"] for c in checks)
        return {
            "checks": checks,
            "llm_calls": calls,
            "trace": [f"verify: {n_ok}/{len(checks)} supported"],
        }

    def route_verify(self, state: AgentState) -> str:
        policy = self.config.review_policy
        failed = any(not c["supported"] for c in state.get("checks", []))
        if policy == "always" or (policy == "on_failure" and failed):
            return "human_review"
        return "finalize"

    def human_review(self, state: AgentState) -> dict[str, Any]:
        decision = interrupt(
            {
                "question": state["question"],
                "claims": state["claims"],
                "checks": state.get("checks", []),
                "instructions": 'Resume with {"action": "approve" | "reject" | "edit", '
                '"answer": "<text when editing>"}',
            }
        )
        if not isinstance(decision, dict) or decision.get("action") not in (
            "approve",
            "reject",
            "edit",
        ):
            decision = {"action": "reject", "note": f"invalid review payload: {decision!r}"}
        return {"review": decision, "trace": [f"human_review: {decision['action']}"]}

    def abstain(self, state: AgentState) -> dict[str, Any]:
        reason = state.get("grade_reason", "")
        return {
            "status": "abstained",
            "answer": ABSTAIN_TEXT + (f" ({reason})" if reason else ""),
            "trace": ["abstain"],
        }

    def finalize(self, state: AgentState) -> dict[str, Any]:
        claims = state.get("claims", [])
        checks = {c["claim"]: c for c in state.get("checks", [])}
        review = state.get("review")
        if review:
            action = review["action"]
            if action == "reject":
                return {"status": "rejected", "answer": "", "trace": ["finalize: rejected"]}
            if action == "edit":
                return {
                    "status": "reviewed",
                    "answer": str(review.get("answer", "")),
                    "trace": ["finalize: edited"],
                }
            return {
                "status": "reviewed",
                "answer": compose_answer(claims),
                "trace": ["finalize: approved"],
            }
        kept = [c for i, c in enumerate(claims) if checks.get(i, {"supported": True})["supported"]]
        if not kept:
            return {
                "status": "abstained",
                "answer": ABSTAIN_TEXT + " (no claim survived verification)",
                "claims": [],
                "trace": ["finalize: all claims failed"],
            }
        return {
            "status": "answered",
            "claims": kept,
            "answer": compose_answer(kept),
            "trace": [f"finalize: {len(kept)}/{len(claims)} claims kept"],
        }

    # --- running ------------------------------------------------------------------------
    def invoke(self, question: str, thread_id: str | None = None) -> dict[str, Any]:
        config: RunnableConfig | None = (
            {"configurable": {"thread_id": thread_id}} if thread_id else None
        )
        result: dict[str, Any] = self.graph.invoke({"question": question}, config)
        return result

    def resume(self, thread_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self.graph.invoke(
            Command(resume=decision), {"configurable": {"thread_id": thread_id}}
        )
        return result
