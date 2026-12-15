"""Request/response models of the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from edgarproof.retrieval.filters import SearchFilters
from edgarproof.retrieval.hybrid import RetrievalMode, SearchHit


class Filters(BaseModel):
    tickers: list[str] = Field(default_factory=list, max_length=20, examples=[["MSFT"]])
    fiscal_years: list[int] = Field(default_factory=list, max_length=20, examples=[[2025]])
    items: list[str] = Field(default_factory=list, max_length=20, examples=[["7"]])

    def to_search_filters(self) -> SearchFilters:
        return SearchFilters(tickers=self.tickers, fiscal_years=self.fiscal_years, items=self.items)


class SearchRequest(Filters):
    query: str = Field(min_length=1, max_length=2000, examples=["cloud revenue growth drivers"])
    top_k: int = Field(default=5, ge=1, le=50)
    mode: RetrievalMode = "hybrid"


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, examples=["How did Tesla's deliveries change in 2025?"])
    thread_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_.-]{1,64}$", description="Reuse to resume later."
    )


class ResumeRequest(BaseModel):
    action: Literal["approve", "reject", "edit"]
    answer: str | None = Field(default=None, description="Replacement answer for 'edit'.")

    def decision(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.action}
        if self.answer is not None:
            out["answer"] = self.answer
        return out


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    chunks: int
    vector_backend: str
    llm_configured: bool
    detail: str = ""
    index_generation: str | None = None
    facts: int = 0


class FactOut(BaseModel):
    """One XBRL value with provenance (see edgarproof.facts.Fact)."""

    ticker: str
    concept: str
    label: str
    fiscal_year: int
    period_start: str | None
    period_end: str
    value: float
    unit: str
    display: str
    form: str
    accession: str
    filed: str
    source_url: str
    api_url: str


class FactsResponse(BaseModel):
    ticker: str
    metric: str
    facts: list[FactOut]
