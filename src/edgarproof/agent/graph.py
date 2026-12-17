"""The research agent as a LangGraph StateGraph.

    START -> plan --Send x N--> retrieve --> grade --sufficient--> synthesize --> complete
                                  ^            |                      |    ^          |
                                  |       insufficient       unanswerable  |   parts missing (once)
                                  +-- rewrite <+ (attempts left)       |    +-- retrieve_more
                                               +-- (exhausted) --> abstain            |
                                                                       complete --> verify
                                      verify: all ok -> finalize; unsupported -> human_review

"complete" splits the question into its parts, asks for calculations (ratios, changes,
differences, comparisons) that the deterministic calculator in agent/calc.py runs, and
checks that every part and, for comparisons, every company and a verdict are answered.

Dependencies (LLM, retriever) are injected, so tests run fully offline with FakeLLM.
"""

from __future__ import annotations

import functools
import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send, interrupt
from llama_index.core.llms.llm import LLM
from pydantic import BaseModel, Field

from edgarproof.agent import prompts
from edgarproof.agent.calc import CalcSpec, EvidenceInfo, OperandSpec, run_calculations
from edgarproof.agent.enumerate import missing_grown_members
from edgarproof.agent.metric import answers_count, counted_object
from edgarproof.agent.parts import (
    change_gap,
    comparison_company_gaps,
    missing_question_parts,
)
from edgarproof.agent.reconcile import reconcile
from edgarproof.agent.result import RunResult, RunStats
from edgarproof.agent.state import (
    AgentState,
    Claim,
    ClaimCheck,
    Evidence,
    NodeMetric,
    RetrieveTask,
    SubQuery,
    Tool,
    evidence_id,
)
from edgarproof.agent.structured import StructuredOutputError, complete_json, metered
from edgarproof.errors import RunNotPausedError, UnknownThreadError
from edgarproof.facts import METRICS, Fact, FactsStore
from edgarproof.retrieval.filters import SearchFilters
from edgarproof.retrieval.hybrid import HybridRetriever

ReviewPolicy = Literal["never", "on_failure", "always"]
ABSTAIN_TEXT = "I could not find sufficient evidence in the indexed filings to answer this."
#: A streamed graph event: {"event": "node" | "interrupt" | "result", ...}.
AgentEvent = dict[str, Any]
F = TypeVar("F", bound=Callable[..., dict[str, Any]])


# --- structured LLM outputs ---------------------------------------------------------------
class _SubQueryModel(BaseModel):
    query: str = ""
    tickers: list[str] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    items: list[str] = Field(default_factory=list)
    tool: Tool = "text"
    metrics: list[str] = Field(default_factory=list)

    def to_state(self) -> SubQuery:
        sq = SubQuery(
            query=self.query or " ".join(self.metrics),
            tickers=[t.upper() for t in self.tickers],
            fiscal_years=list(self.fiscal_years),
            items=[i.upper() for i in self.items],
            tool=self.tool,
        )
        if self.metrics:
            sq["metrics"] = list(self.metrics)
        return sq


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
    missing: list[str] = Field(default_factory=list)
    claims: list[_ClaimModel] = Field(default_factory=list)


class _Check(BaseModel):
    claim: int
    supported: bool
    reason: str = ""


class _Verification(BaseModel):
    checks: list[_Check] = Field(default_factory=list)


class _OperandModel(BaseModel):
    value: str | float = ""
    source: str = ""
    label: str = ""


class _CalcModel(BaseModel):
    op: str
    label: str = ""
    a: _OperandModel
    b: _OperandModel
    unit: str = ""

    def to_spec(self) -> CalcSpec:
        def side(o: _OperandModel) -> OperandSpec:
            return OperandSpec(value=str(o.value), source=o.source, label=o.label)

        return CalcSpec(
            op=self.op.strip().lower(),
            label=self.label,
            a=side(self.a),
            b=side(self.b),
            unit=self.unit,
        )


class _Part(BaseModel):
    part: str = ""
    answered: bool = True
    search: str = ""


class _Completion(BaseModel):
    parts: list[_Part] = Field(default_factory=list)
    calculations: list[_CalcModel] = Field(default_factory=list)


@dataclass(frozen=True)
class AgentConfig:
    max_sub_queries: int = 5
    max_attempts: int = 2  # rewrite rounds after the first retrieval
    per_query_k: int = 5
    max_evidence: int = 10
    passage_chars: int = 2600  # a 512-token chunk is about 2,200 characters
    facts_default_years: int = 3  # facts lookups without a year return the latest N
    review_policy: ReviewPolicy = "never"
    input_cost_per_mtok: float | None = None
    output_cost_per_mtok: float | None = None


def format_evidence(evidence: Sequence[Evidence], passage_chars: int) -> str:
    blocks = []
    for i, ev in enumerate(evidence):
        kind = ev.get("kind", "text")
        where = 'source="XBRL"' if kind == "fact" else f'item="{ev["item"]}"'
        header = (
            f'<evidence id="{evidence_id(i)}" kind="{kind}" ticker="{ev["ticker"]}" '
            f'fiscal_year="{ev["fiscal_year"]}" {where}>'
        )
        blocks.append(f"{header}\n{ev['text'][:passage_chars]}\n</evidence>")
    return "\n".join(blocks) if blocks else "<evidence>(none found)</evidence>"


def fact_evidence(fact: Fact, query: str) -> Evidence:
    """An XBRL fact as citable evidence (scored 1.0: it is an exact lookup)."""
    return Evidence(
        node_id=f"xbrl:{fact.ticker}:{fact.taxonomy}:{fact.concept}:{fact.unit}:{fact.end}",
        query=query,
        score=1.0,
        ticker=fact.ticker,
        fiscal_year=fact.fiscal_year,
        item="XBRL",
        item_title=fact.label,
        accession=fact.accession,
        source_url=fact.source_url,
        char_start=None,
        char_end=None,
        text=fact.describe(),
        kind="fact",
    )


def compose_answer(claims: Sequence[Claim], missing: Sequence[str] = ()) -> str:
    answer = " ".join(f"{c['text']} [{', '.join(c['citations'])}]" for c in claims)
    gaps = [m.strip() for m in missing if m.strip()]
    if gaps:
        answer += f" Not found in the evidence: {'; '.join(gaps)}."
    return answer


_TRACE_CHARS = 220


def _short(text: str, limit: int = _TRACE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def trace_claims(label: str, claims: Sequence[Claim]) -> list[str]:
    """Compact trace lines listing drafted claims (text and citations)."""
    return [
        f"{label} claim {i}: {_short(c['text'])} [{', '.join(c['citations'])}]"
        + (" (computed)" if c.get("computed") else "")
        for i, c in enumerate(claims)
    ]


def select_context(evidence: Sequence[Evidence], limit: int) -> list[Evidence]:
    """At most "limit" evidence items, taken round-robin across the sub-queries.

    Plain truncation would drop every passage of the last sub-queries, which is exactly
    the second company or year of a comparison.
    """
    if len(evidence) <= limit:
        return list(evidence)
    groups: dict[tuple[str, str, int], list[Evidence]] = {}
    for ev in evidence:
        groups.setdefault((ev["query"], ev["ticker"], ev["fiscal_year"]), []).append(ev)
    picked: list[Evidence] = []
    depth = 0
    while len(picked) < limit:
        layer = [g[depth] for g in groups.values() if depth < len(g)]
        picked.extend(layer[: limit - len(picked)])
        depth += 1
    return picked


_ITEM_NAMED = re.compile(r"\bitem\s*\d", re.IGNORECASE)


#: Words that tie a figure to a business segment, product line or region. The XBRL facts
#: store only holds consolidated company totals, so such questions must use the text.
_SEGMENT_WORDS = re.compile(
    r"\b(segments?|divisions?|business units?|reportable|product lines?|geographic)\b", re.I
)
#: "<Name> segment", "segment <Name>" or a possessive name before a metric ("Reality Labs loss").
_NAMED_SEGMENT = re.compile(r"\b(?:[A-Z][\w&.-]*\s+){1,3}(?:segment|division)\b|\bsegment\s+[A-Z]")


def asks_about_a_segment(question: str) -> bool:
    """True when the question asks for a figure of a segment, not of the whole company."""
    if _SEGMENT_WORDS.search(question) or _NAMED_SEGMENT.search(question):
        return True
    # "Meta's Reality Labs loss": a capitalised name right after the company's possessive
    # that is not itself a metric word.
    for m in re.finditer(
        r"\b([A-Z][\w&.-]*)(?:'s|\u2019s)\s+((?:[A-Z][\w&.-]*\s*){1,3})", question
    ):
        tail = m.group(2).strip()
        first = tail.split()[0] if tail else ""
        if first and first.lower() not in _NOT_SEGMENT and not _YEARISH.match(first):
            return True
    return False


_NOT_SEGMENT = {
    "total",
    "net",
    "diluted",
    "basic",
    "consolidated",
    "annual",
    "fiscal",
    "item",
    "form",
    "the",
    "its",
    "and",
    "gaap",
    "usd",
    "us",
    "u.s.",
    "sec",
    "10-k",
    "md&a",
}
_YEARISH = re.compile(r"^(?:FY)?\d{4}$|^Q[1-4]$", re.I)


def route_segment_questions_to_text(subs: Sequence[SubQuery], question: str) -> list[SubQuery]:
    """Send facts sub-queries of a segment question to text search instead."""
    if not asks_about_a_segment(question):
        return list(subs)
    return [
        SubQuery({**sq, "tool": "text", "query": sq["query"] or question})
        if sq.get("tool") == "facts"
        else sq
        for sq in subs
    ]


#: Questions whose answer may need arithmetic or has several parts get a completeness check.
_NEEDS_CHECK = re.compile(
    r"\b(margin|share|percent(?:age)?|ratio|proportion|grow(?:th|n)?|grew|increase[ds]?|"
    r"decrease[ds]?|decline[ds]?|fell|fall|drop(?:ped)?|change[ds]?|difference|how much|"
    r"how large|higher|lower|larger|smaller|more|less|faster|slower|bigger|greater|"
    r"compare[ds]?|versus|vs)\b",
    re.I,
)
_QUESTION_WORDS = re.compile(
    r"\b(what|which|how|who|when|where|why|did|does|do|was|were|is|are)\b", re.I
)
_COMPARATIVE_Q = re.compile(
    r"\b(which|higher|lower|larger|smaller|more|less|faster|slower|bigger|greater|"
    r"compare[ds]?|versus|vs|or)\b",
    re.I,
)
_VERDICT = re.compile(
    r"\b(higher|lower|larger|smaller|more|less|faster|slower|bigger|greater|exceed\w*|"
    r"outpac\w*|about the same|than)\b",
    re.I,
)
#: A figure in prose: has a thousands separator, a decimal point, a currency sign or 5+ digits.
_FIGURE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{5,}")


def needs_completion_check(question: str) -> bool:
    """True when an answer may need a calculation or has several parts to cover."""
    return bool(_NEEDS_CHECK.search(question)) or len(_QUESTION_WORDS.findall(question)) >= 2


def figures_in(text: str) -> set[str]:
    """Figures quoted in prose, normalised ("$713,163" -> "713163"); bare years are skipped."""
    return {re.sub(r"[^\d.]", "", m.group(0)) for m in _FIGURE.finditer(text)}


def reason_quotes_evidence(reason: str, evidence_text: str) -> bool:
    """True if a refusal's own reason quotes a figure that is in the evidence: then the
    evidence had something to say, and a partial answer beats an abstention."""
    quoted = figures_in(reason)
    if not quoted:
        return False
    have = figures_in(evidence_text) | {
        re.sub(r"[^\d.]", "", n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", evidence_text)
    }
    return bool(quoted & have)


_PERCENT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*%")


def uncited_percentages(claim: Claim, evidence_text: dict[str, str]) -> bool:
    """True if the claim states a percentage that none of its cited passages contains."""
    cited = " ".join(evidence_text.get(c, "") for c in claim["citations"])
    have = {m.group(1).replace(",", "") for m in _PERCENT.finditer(cited)}
    stated = {m.group(1).replace(",", "") for m in _PERCENT.finditer(claim["text"])}
    return bool(stated - have)


_STOP = {"the", "and", "for", "was", "were", "what", "which", "how", "its", "with", "from", "that"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def covers(claim_text: str, part: str, share: float = 0.6) -> bool:
    """True if a claim mentions most content words of a question part (a calculation the
    model requested answers the part it flagged as missing in the same reply)."""
    want = _words(part)
    return bool(want) and len(want & _words(claim_text)) >= share * len(want)


def comparison_gaps(
    question: str, tickers: Sequence[str], claims: Sequence[Claim], context: Sequence[Evidence]
) -> list[str]:
    """Deterministic checks for a comparison of companies: a value for each company and an
    explicit verdict."""
    if len(tickers) < 2 or not _COMPARATIVE_Q.search(question):
        return []
    gaps: list[str] = []
    by_id = {evidence_id(i): ev for i, ev in enumerate(context)}
    cited = {by_id[c]["ticker"] for cl in claims for c in cl["citations"] if c in by_id}
    gaps.extend(f"the figure for {t}" for t in tickers if t not in cited)
    if not any(_VERDICT.search(cl["text"]) for cl in claims):
        gaps.append("an explicit verdict comparing " + " and ".join(tickers))
    return gaps


#: Capitalised words that start or join names but are not companies by themselves.
#: Common company names for tickers, used only to recognise a company the question names.
#: A ticker missing here is still recognised by its evidence text.
COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "AAPL": ("apple",),
    "MSFT": ("microsoft",),
    "NVDA": ("nvidia",),
    "AMZN": ("amazon",),
    "GOOGL": ("alphabet", "google"),
    "GOOG": ("alphabet", "google"),
    "META": ("meta", "facebook"),
    "TSLA": ("tesla",),
    "NFLX": ("netflix",),
    "AMD": ("amd", "advanced micro devices"),
    "KO": ("coca cola", "coca-cola"),
    "PEP": ("pepsico", "pepsi"),
    "JNJ": ("johnson johnson", "johnson"),
    "PFE": ("pfizer",),
    "CVX": ("chevron",),
    "WMT": ("walmart",),
    "COST": ("costco",),
    "NKE": ("nike",),
    "DIS": ("disney", "walt disney"),
    "INTC": ("intel",),
    "ORCL": ("oracle",),
}

#: Capitalised words that are not part of a company name.
_NAME_STOP = {
    "what", "which", "how", "who", "when", "where", "why", "did", "does", "do", "was", "were",
    "is", "are", "the", "in", "on", "of", "for", "and", "or", "a", "an", "item", "form",
    "fiscal", "fy", "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "year", "ended", "according", "compare",
    "compared", "between", "total", "its", "by", "to", "from", "at", "as", "with", "than",
    "much", "many", "if", "during", "after", "before", "about", "over", "per", "sec", "gaap",
    "us", "u.s.", "united", "states", "10-k", "annual", "report", "company", "companies",
    "approximately", "within", "u.s", "u.k", "uk", "eu",
}  # fmt: skip
_POSS = re.compile(r"(?:'s|\u2019s)$")


def _norm_name(text: str) -> str:
    text = _POSS.sub("", text.lower().replace("\u2019", "'"))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


#: Legal-name words that are not part of the company's common name.
_LEGAL_WORDS = {
    "inc", "corp", "corporation", "co", "company", "companies", "ltd", "plc", "llc",
    "lp", "holdings", "holding", "group", "the", "new", "sa", "nv", "ag", "se",
}  # fmt: skip


def _strip_legal(name: str) -> str:
    words = _norm_name(name.replace("/", " ")).split()
    while words and words[-1] in _LEGAL_WORDS:
        words.pop()
    while words and words[0] == "the":
        words.pop(0)
    return " ".join(words)


def _company_keys(tickers: set[str], companies: dict[str, str] | None = None) -> set[str]:
    """Names that identify a corpus company: ticker, filing company name, common aliases."""
    keys: set[str] = set()
    companies = companies or {}
    for t in tickers:
        keys.add(_norm_name(t))
        keys.update(_norm_name(a) for a in COMPANY_ALIASES.get(t.upper(), ()))
        legal = companies.get(t) or companies.get(t.upper()) or ""
        if legal:
            keys.add(_norm_name(legal))
            short = _strip_legal(legal)
            keys.add(short)
            first = short.split()
            # "amazon com" -> "amazon"; "alphabet" stays; skip very short first words
            if first and len(first[0]) >= 3 and first[0] not in _LEGAL_WORDS:
                keys.add(first[0])
    return {k for k in keys if k}


def _is_known_company(phrase: str, keys: set[str]) -> bool:
    """The phrase is a known company, or a known company followed by a segment or other words."""
    n = _norm_name(phrase)
    if not n:
        return True
    if n in keys:
        return True
    return any(n.startswith(k + " ") for k in keys)


_COMPARISON = re.compile(r"\b(or|versus|vs|compare[ds]?|between)\b", re.I)
_CAP_PHRASE = re.compile(
    r"\b[A-Z][\w.'\u2019-]*(?:\s+(?:&|Dr\.?)\s+[A-Z][\w.'\u2019-]*"
    r"|\s+[A-Z][\w.'\u2019-]*)*"
)


_TEMPORAL_BETWEEN = re.compile(
    r"\bbetween\s+(?:the\s+)?(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december|fy\s?\d{4}|(?:19|20)\d{2}|\d{4})\b",
    re.I,
)


def _is_comparison(question: str) -> bool:
    """A comparison of entities; "between January 2023 and January 2024" is a period, not one."""
    for m in _COMPARISON.finditer(question):
        if m.group(1).lower() == "between" and _TEMPORAL_BETWEEN.match(question, m.start()):
            continue
        return True
    return False


def missing_named_entities(
    question: str,
    corpus: dict[str, list[int]],
    evidence_tickers: set[str],
    evidence_text: str = "",
    corpus_companies: dict[str, str] | None = None,
) -> list[str]:
    """Companies a comparison question names that have no filings in the corpus.

    Only comparison questions ("X or Y", "versus") are checked: there a company without
    data makes the comparison impossible. An entity counts as covered only if the corpus
    index holds its filings, recognised by its ticker, the company name of its filings, or
    a common alias of a corpus ticker. A mention of its name inside another company's
    filing does not count, so the evidence text is not used. ``evidence_text`` is kept
    for compatibility and ignored.
    """
    del evidence_text
    if not _is_comparison(question):
        return []
    if re.search(r"\b(segments?|divisions?|product lines?|categor(?:y|ies))\b", question, re.I):
        return []
    keys = _company_keys(
        {t.upper() for t in corpus} | {t.upper() for t in evidence_tickers}, corpus_companies
    )
    missing: list[str] = []
    for m in _CAP_PHRASE.finditer(question):
        phrase = m.group(0).strip(" ,;:?")
        if re.fullmatch(r"(?:[A-Z]\.){2,}", phrase):
            continue  # an abbreviation such as U.S.
        words = phrase.split()
        while words and _norm_name(words[0]) in _NAME_STOP:
            words.pop(0)
        while words and _norm_name(words[-1]) in _NAME_STOP | {"and", "or"}:
            words.pop()
        phrase = " ".join(words)
        n = _norm_name(phrase)
        if len(n) < 3 or n in _NAME_STOP or re.fullmatch(r"(fy )?\d{4}", n):
            continue
        if _is_known_company(phrase, keys):
            continue
        if phrase not in missing:
            missing.append(phrase)
    return missing


def normalize_plan(subs: Sequence[SubQuery], question: str, max_sub: int) -> list[SubQuery]:
    """Make a planner's output robust, whatever model wrote it.

    * Item filters are dropped unless the question names an Item: small models guess them
      wrong (production figures are not in Item 5) and a wrong filter hides the answer.
    * A text sub-query that spans several companies or fiscal years is split into one
      sub-query per company and year, so a comparison retrieves every side of it.
    """
    out: list[SubQuery] = []
    keep_items = bool(_ITEM_NAMED.search(question))
    for orig in subs:
        sq: SubQuery = orig if keep_items else {**orig, "items": []}
        tickers, years = sq["tickers"], sq["fiscal_years"]
        if sq.get("tool", "text") != "text" or len(tickers) * max(len(years), 1) <= 1:
            out.append(sq)
            continue
        spans: list[int | None] = list(years) if years else [None]
        combos = [(t, [] if y is None else [y]) for t in tickers for y in spans]
        if len(combos) > max_sub:
            out.append(sq)
            continue
        out.extend({**sq, "tickers": [t], "fiscal_years": ys} for t, ys in combos)
    return out[:max_sub]


class ResearchAgent:
    """Builds and runs the compiled graph."""

    def __init__(
        self,
        llm: LLM,
        retriever: HybridRetriever,
        config: AgentConfig | None = None,
        corpus: dict[str, list[int]] | None = None,
        corpus_companies: dict[str, str] | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        callbacks: Sequence[Any] = (),
        facts: FactsStore | None = None,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.facts = facts
        self.config = config or AgentConfig()
        self.corpus = corpus or {}
        self.corpus_companies = corpus_companies or {}
        self.callbacks = list(callbacks)  # LangChain callback handlers, e.g. Langfuse
        self.graph: CompiledStateGraph[Any, Any, Any, Any] = self._build().compile(
            checkpointer=checkpointer
        )

    # --- graph ------------------------------------------------------------------------
    def _build(self) -> StateGraph[Any, Any, Any, Any]:
        g: StateGraph[Any, Any, Any, Any] = StateGraph(AgentState)
        g.add_node("plan", self._instrument("plan", self.plan))
        g.add_node("retrieve", self._instrument("retrieve", self.retrieve))  # type: ignore[arg-type]  # Send payload schema
        g.add_node("grade", self._instrument("grade", self.grade))
        g.add_node("rewrite", self._instrument("rewrite", self.rewrite))
        g.add_node("synthesize", self._instrument("synthesize", self.synthesize))
        g.add_node("complete", self._instrument("complete", self.complete))
        g.add_node("retrieve_more", self._instrument("retrieve_more", self.retrieve_more))
        g.add_node("verify", self._instrument("verify", self.verify))
        g.add_node("human_review", self._instrument("human_review", self.human_review))
        g.add_node("abstain", self._instrument("abstain", self.abstain))
        g.add_node("finalize", self._instrument("finalize", self.finalize))
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self.fan_out, ["retrieve"])
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self.route_grade, ["synthesize", "rewrite", "abstain"])
        g.add_conditional_edges("rewrite", self.fan_out, ["retrieve"])
        g.add_conditional_edges("synthesize", self.route_synthesis, ["complete", "abstain"])
        g.add_conditional_edges("complete", self.route_complete, ["retrieve_more", "verify"])
        g.add_edge("retrieve_more", "synthesize")
        g.add_conditional_edges("verify", self.route_verify, ["finalize", "human_review"])
        g.add_edge("human_review", "finalize")
        g.add_edge("abstain", END)
        g.add_edge("finalize", END)
        return g

    # --- helpers ----------------------------------------------------------------------
    @staticmethod
    def _instrument(name: str, fn: F) -> F:
        """Wrap a node to record wall time and LLM usage into ``state["metrics"]``."""

        @functools.wraps(fn)
        def node(state: Any) -> dict[str, Any]:
            start = time.perf_counter()
            with metered() as meter:
                update = fn(state)
            metric = NodeMetric(
                node=name,
                ms=round((time.perf_counter() - start) * 1000, 2),
                llm_calls=meter.calls,
                prompt_tokens=meter.prompt_tokens,
                completion_tokens=meter.completion_tokens,
                estimated=meter.estimated,
            )
            return {**update, "metrics": [metric]}

        return cast(F, node)

    def _context(self, state: AgentState | dict[str, Any]) -> list[Evidence]:
        """The evidence the claims' E-ids refer to: fixed when the claims were written."""
        evidence = state.get("evidence", [])
        ids = state.get("context_ids")
        if ids:
            by_id = {e["node_id"]: e for e in evidence}
            return [by_id[i] for i in ids if i in by_id]
        return select_context(evidence, self.config.max_evidence)

    def _evidence_text(self, state: AgentState) -> str:
        return format_evidence(self._context(state), self.config.passage_chars)

    # --- nodes --------------------------------------------------------------------------
    def plan(self, state: AgentState) -> dict[str, Any]:
        corpus = "; ".join(f"{t}: {sorted(ys)}" for t, ys in sorted(self.corpus.items()))
        prompt = prompts.PLAN.format(
            corpus=corpus or "unknown",
            metrics=", ".join(METRICS),
            max_sub=self.config.max_sub_queries,
            question=state["question"],
        )
        plan, calls = complete_json(self.llm, prompt, _Plan)
        subs = normalize_plan(
            [s.to_state() for s in plan.sub_queries],
            state["question"],
            self.config.max_sub_queries,
        )
        if not subs:
            subs = [SubQuery(query=state["question"], tickers=[], fiscal_years=[], items=[])]
        subs = route_segment_questions_to_text(subs, state["question"])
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
        if sq.get("tool") == "facts":
            facts = self._lookup_facts(sq)
            if facts:
                return {
                    "evidence": [fact_evidence(f, sq["query"]) for f in facts],
                    "trace": [
                        f"facts {sq.get('metrics', [])} {sq['tickers']}: {len(facts)} values"
                    ],
                }
            # No structured data (not synced, unknown metric): fall back to text search.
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
        top = ", ".join(
            f"{e['ticker']} FY{e['fiscal_year']} Item {e['item']} {e['node_id'][:8]}"
            for e in evidence[:8]
        )
        return {
            "evidence": evidence,
            "trace": [
                f"retrieve {sq['query']!r}: {len(hits)} hits" + (f"; top: {top}" if top else "")
            ],
        }

    def _lookup_facts(self, sq: SubQuery) -> list[Fact]:
        if self.facts is None or not sq["tickers"]:
            return []
        out: list[Fact] = []
        for ticker in sq["tickers"]:
            for metric in sq.get("metrics") or []:
                found = self.facts.lookup(ticker, metric, sq["fiscal_years"])
                if not sq["fiscal_years"]:
                    found = found[-self.config.facts_default_years :]
                out.extend(found)
        return out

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
        if (
            state.get("evidence")
            and reason_quotes_evidence(state.get("grade_reason", ""), self._evidence_text(state))
            and not self.missing_entities(state)
        ):
            # The grader's own reason quotes figures from the evidence: attempt a partial
            # answer instead of abstaining outright.
            return "synthesize"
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
        context = select_context(state.get("evidence", []), self.config.max_evidence)
        evidence_text = format_evidence(context, self.config.passage_chars)
        hint = ""
        if state.get("missing_hint"):
            hint = prompts.MISSING_HINT.format(
                parts="\n".join(f"- {p}" for p in state.get("missing_hint", []))
            )
        out, calls = self._synthesize(state["question"], evidence_text, hint)
        trace: list[str] = []
        if (
            (not out.answerable or not out.claims)
            and reason_quotes_evidence(out.reason, evidence_text)
            and not self.missing_entities(state, context)
        ):
            # The refusal itself quotes figures from the evidence: try a partial answer.
            retry_hint = hint + prompts.RETRY_PARTIAL.format(reason=out.reason[:500])
            out, more = self._synthesize(state["question"], evidence_text, retry_hint)
            calls += more
            trace.append("synthesize: refusal quoted the evidence, retried for a partial answer")
        claims = [Claim(text=c.text, citations=c.citations) for c in out.claims]
        if not out.answerable or not claims:
            if state.get("completion_round", 0) > 0 and state.get("claims"):
                # A second draft failed: keep the first one (and the context it cites).
                return {
                    "llm_calls": calls,
                    "trace": [*trace, "synthesize: second draft declined, keeping the first"],
                }
            return {
                "claims": [],
                "sufficient": False,
                "grade_reason": out.reason or "model declined",
                "llm_calls": calls,
                "trace": [*trace, "synthesize: unanswerable"],
            }
        return {
            "claims": claims,
            "missing": out.missing,
            "context_ids": [e["node_id"] for e in context],
            "llm_calls": calls,
            "trace": [
                *trace,
                f"synthesize: {len(claims)} claims"
                + (f", {len(out.missing)} part(s) missing" if out.missing else ""),
                *trace_claims("synthesize", claims),
                *([f"synthesize missing: {_short('; '.join(out.missing))}"] if out.missing else []),
            ],
        }

    def _synthesize(self, question: str, evidence_text: str, hint: str) -> tuple[_Synthesis, int]:
        prompt = prompts.SYNTHESIZE.format(question=question, evidence=evidence_text)
        if hint:
            prompt = prompt.replace("\nQuestion: ", hint + "\nQuestion: ", 1)
        return complete_json(self.llm, prompt, _Synthesis)

    def route_synthesis(self, state: AgentState) -> str:
        return "complete" if state.get("claims") else "abstain"

    def missing_entities(
        self, state: AgentState, context: Sequence[Evidence] | None = None
    ) -> list[str]:
        """Companies the question names that are not in the corpus and not in the evidence.

        A comparison with such a company cannot be answered, so an abstention stays one.
        """
        evidence = state.get("evidence", []) if context is None else context
        tickers = {ev["ticker"] for ev in state.get("evidence", [])}
        return missing_named_entities(
            state["question"],
            self.corpus,
            tickers,
            " ".join(ev["text"] for ev in evidence),
            self.corpus_companies,
        )

    def _planned_tickers(self, state: AgentState) -> list[str]:
        known = {t.upper() for t in self.corpus}
        seen: list[str] = []
        for sq in state.get("sub_queries", []):
            for t in sq["tickers"]:
                if t.upper() not in seen and (not known or t.upper() in known):
                    seen.append(t.upper())
        return seen

    def complete(self, state: AgentState) -> dict[str, Any]:
        """Run requested calculations and find parts of the question left unanswered."""
        question = state["question"]
        rnd = state.get("completion_round", 0) + 1
        claims = [c for c in state.get("claims", []) if not c.get("computed")]
        draft_before = list(claims)
        if not needs_completion_check(question):
            return {"completion_round": rnd, "trace": ["complete: single-part question"]}
        context = self._context(state)
        claims_text = "\n".join(
            f"{i}. {c['text']} (cites {', '.join(c['citations'])})" for i, c in enumerate(claims)
        )
        prompt = prompts.COMPLETE.format(
            question=question,
            claims=claims_text or "(none)",
            evidence=format_evidence(context, self.config.passage_chars),
        )
        try:
            out, calls = complete_json(self.llm, prompt, _Completion)
        except StructuredOutputError:
            return {
                "completion_round": rnd,
                "llm_calls": 2,
                "trace": ["complete: no valid reply, draft kept"],
            }
        texts = {
            evidence_id(i): EvidenceInfo(
                text=ev["text"],
                ticker=ev["ticker"],
                fiscal_year=ev["fiscal_year"] if ev.get("kind") == "fact" else None,
                concept=ev["item"] if ev.get("kind") == "fact" else "",
            )
            for i, ev in enumerate(context)
        }
        computed, notes = run_calculations(
            [c.to_spec() for c in out.calculations], texts, question=question
        )
        if computed:
            # A figure the draft computed itself is replaced by the calculator's.
            claims = [
                c
                for c in claims
                if not uncited_percentages(c, {k: v.text for k, v in texts.items()})
            ]
        new_claims = claims + [
            Claim(text=c.text, citations=c.citations, computed=True) for c in computed
        ]
        if computed:
            # The calculator's result is the one stated: drop the draft's own unevaluated
            # formulas and verdicts that contradict the computed comparison.
            new_claims, dropped = reconcile(new_claims)
            if dropped:
                notes.append(f"{len(dropped)} draft claim(s) superseded by the calculator")
        missing = [
            p
            for p in out.parts
            if not p.answered
            and p.part.strip()
            and not any(covers(c.text, p.part) for c in computed)
        ]
        gaps = comparison_gaps(question, self._planned_tickers(state), new_claims, context)
        draft = compose_answer(new_claims)
        by_id = {evidence_id(i): ev for i, ev in enumerate(context)}
        cited = {by_id[c]["ticker"] for cl in new_claims for c in cl["citations"] if c in by_id}
        # Deterministic checks: parts the question itself names that the draft leaves out,
        # even if the model's own part list marks them answered.
        checked = missing_question_parts(question, draft)
        checked += comparison_company_gaps(
            question, self.corpus, COMPANY_ALIASES, [c["text"] for c in new_claims], cited
        )
        change = change_gap(question, draft)
        if change:
            checked.append(change)
        grown = missing_grown_members(question, draft, [ev["text"] for ev in context])
        if grown:
            checked.append(
                "the other items that grew: " + ", ".join(grown) + " (and how much each grew)"
            )
        hint = [p.part.strip() for p in missing] + gaps
        hint += [c for c in checked if c not in hint]
        searches = [(p.search or p.part).strip() for p in missing]
        searches += [f"{question} {c}" for c in checked]
        trace = (
            f"complete: {len(computed)} calculation(s)"
            + (f", {len(notes)} rejected" if notes else "")
            + (f", missing: {hint}" if hint else "")
        )
        kept_ids = {id(c) for c in new_claims}
        removed = [c for c in draft_before if id(c) not in kept_ids]
        update = {
            "claims": new_claims,
            "completion_round": rnd,
            "missing_hint": hint,
            "llm_calls": calls,
            "trace": [
                trace,
                *trace_claims("complete", new_claims),
                *(
                    f"complete dropped: {_short(c['text'])} [{', '.join(c['citations'])}]"
                    for c in removed
                ),
            ],
        }
        if hint:
            update["sub_queries"] = self._queries_for_gaps(state, searches, gaps)
        return update

    def _queries_for_gaps(
        self, state: AgentState, searches: Sequence[str], gaps: Sequence[str]
    ) -> list[SubQuery]:
        tickers = self._planned_tickers(state)
        years = sorted({y for sq in state.get("sub_queries", []) for y in sq["fiscal_years"]})
        subs: list[SubQuery] = []
        for gap in gaps:
            for t in tickers:
                if gap == f"the figure for {t}":
                    subs.append(
                        SubQuery(query=state["question"], tickers=[t], fiscal_years=years, items=[])
                    )
        for q in searches:
            if not q:
                continue
            named = [t for t in tickers if t.lower() in q.lower()]
            for t in named or tickers or [""]:
                subs.append(
                    SubQuery(query=q, tickers=[t] if t else [], fiscal_years=years, items=[])
                )
        return subs[: self.config.max_sub_queries]

    def route_complete(self, state: AgentState) -> str:
        first_round = state.get("completion_round", 0) <= 1
        if first_round and state.get("missing_hint") and state.get("sub_queries"):
            return "retrieve_more"
        return "verify"

    def retrieve_more(self, state: AgentState) -> dict[str, Any]:
        """Targeted text search for the parts a first draft left unanswered."""
        evidence: list[Evidence] = []
        trace: list[str] = []
        for sq in state.get("sub_queries", []):
            out = self.retrieve(RetrieveTask(sub_query=SubQuery({**sq, "tool": "text"})))
            evidence.extend(out["evidence"])
            trace.extend(out["trace"])
        return {"evidence": evidence, "trace": [f"retrieve_more: {len(evidence)} hits", *trace]}

    def verify(self, state: AgentState) -> dict[str, Any]:
        context = self._context(state)
        valid_ids = {evidence_id(i) for i in range(len(context))}
        claims = state["claims"]
        checks: list[ClaimCheck] = []
        to_ask: list[int] = []
        for i, c in enumerate(claims):
            if c.get("computed"):
                # Operands were checked against the cited evidence; the arithmetic is exact.
                checks.append(
                    ClaimCheck(claim=i, supported=True, reason="calculated from cited figures")
                )
            elif not c["citations"] or not set(c["citations"]) <= valid_ids:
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
            "trace": [
                f"verify: {n_ok}/{len(checks)} supported",
                *(
                    f"verify claim {c['claim']}: "
                    + ("supported" if c["supported"] else "DROPPED")
                    + f" ({_short(c['reason'], 160)})"
                    for c in checks
                ),
            ],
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
                "answer": compose_answer(claims, state.get("missing", [])),
                "trace": ["finalize: approved"],
            }
        kept = [c for i, c in enumerate(claims) if checks.get(i, {"supported": True})["supported"]]
        if kept and not answers_count(
            state["question"], compose_answer(kept, state.get("missing", []))
        ):
            # The question asks for a count, but the answer only gives another kind of
            # quantity (for example dollar sales instead of units sold).
            obj = counted_object(state["question"])
            return {
                "status": "abstained",
                "answer": ABSTAIN_TEXT
                + f" (the evidence does not give the number of {obj} the question asks for)",
                "claims": [],
                "trace": [f"finalize: answer does not give the requested count ({obj})"],
            }
        missing_companies = self.missing_entities(state) if self.corpus and kept else []
        if missing_companies:
            # A comparison that names a company without filings in the corpus cannot be
            # decided; answering with only the other company's figure is a partial answer.
            names = ", ".join(missing_companies)
            return {
                "status": "abstained",
                "answer": ABSTAIN_TEXT
                + f" (the comparison cannot be made: no filings of {names} are in the corpus)",
                "claims": [],
                "trace": [f"finalize: comparison names a company outside the corpus ({names})"],
            }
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
            "answer": compose_answer(kept, state.get("missing", [])),
            "trace": [f"finalize: {len(kept)}/{len(claims)} claims kept"],
        }

    # --- running ------------------------------------------------------------------------
    def _run_config(self, thread_id: str | None) -> RunnableConfig:
        config: RunnableConfig = {
            "run_name": "edgarproof.ask",
            "metadata": {"thread_id": thread_id},
        }
        if thread_id:
            config["configurable"] = {"thread_id": thread_id}
        if self.callbacks:
            config["callbacks"] = self.callbacks
        return config

    def _events(self, payload: Any, thread_id: str | None) -> Iterator[AgentEvent]:
        start = time.perf_counter()
        final: dict[str, Any] = {}
        pending: dict[str, Any] | None = None
        for item in self.graph.stream(
            payload, self._run_config(thread_id), stream_mode=["updates", "values"]
        ):
            mode, chunk = cast(tuple[str, dict[str, Any]], item)
            if mode == "values":
                final = chunk
                continue
            for node, update in chunk.items():
                if node == "__interrupt__":
                    pending = dict(update[0].value)
                    yield {"event": "interrupt", "thread_id": thread_id, "pending_review": pending}
                    continue
                data = update or {}
                metrics = data.get("metrics") or [{}]
                yield {
                    "event": "node",
                    "node": node,
                    "trace": data.get("trace", []),
                    "ms": metrics[-1].get("ms"),
                }
        latency = (time.perf_counter() - start) * 1000
        yield {"event": "result", "result": self._result(final, thread_id, pending, latency)}

    def _result(
        self,
        state: dict[str, Any],
        thread_id: str | None,
        pending: dict[str, Any] | None,
        latency_ms: float,
    ) -> RunResult:
        stats = RunStats.from_metrics(
            state.get("metrics", []),
            latency_ms,
            self.config.input_cost_per_mtok,
            self.config.output_cost_per_mtok,
        )
        status = "pending_review" if pending is not None else state.get("status", "abstained")
        return RunResult(
            thread_id=thread_id,
            question=state.get("question", ""),
            status=status,
            answer=state.get("answer", ""),
            claims=state.get("claims", []),
            checks=state.get("checks", []),
            evidence=self._context(state),
            pending_review=pending,
            reason=state.get("grade_reason", ""),
            attempts=state.get("attempts", 0),
            trace=state.get("trace", []),
            stats=stats,
        )

    def stream(self, question: str, thread_id: str | None = None) -> Iterator[AgentEvent]:
        """Run the graph, yielding node/interrupt events and finally a ``result`` event."""
        yield from self._events({"question": question}, thread_id)

    def stream_resume(self, thread_id: str, decision: dict[str, Any]) -> Iterator[AgentEvent]:
        """Resume a paused thread; raises if it is unknown or not awaiting review."""
        run = self.get_run(thread_id)
        if run is None:
            raise UnknownThreadError(f"unknown thread {thread_id!r}")
        if run.status != "pending_review":
            raise RunNotPausedError(f"thread {thread_id!r} is {run.status}, not paused")
        yield from self._events(Command(resume=decision), thread_id)

    @staticmethod
    def _last(events: Iterator[AgentEvent]) -> RunResult:
        result: RunResult | None = None
        for event in events:
            if event["event"] == "result":
                result = event["result"]
        if result is None:  # pragma: no cover - the stream always ends with a result
            raise RuntimeError("agent stream ended without a result")
        return result

    def invoke(self, question: str, thread_id: str | None = None) -> RunResult:
        """Answer ``question``. With a review policy, may return ``status="pending_review"``."""
        return self._last(self.stream(question, thread_id))

    def resume(self, thread_id: str, decision: dict[str, Any]) -> RunResult:
        """Resume a paused thread with ``{"action": "approve" | "reject" | "edit", ...}``."""
        return self._last(self.stream_resume(thread_id, decision))

    def get_run(self, thread_id: str) -> RunResult | None:
        """Saved state of a thread (needs a checkpointer); ``None`` if unknown."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.values:
            return None
        pending = next((dict(i.value) for task in snapshot.tasks for i in task.interrupts), None)
        return self._result(dict(snapshot.values), thread_id, pending, 0.0)
