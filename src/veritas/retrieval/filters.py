"""User-facing metadata filters, translated to LlamaIndex ``MetadataFilters``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)


@dataclass(frozen=True)
class SearchFilters:
    """Restrict search by ticker, fiscal year, 10-K item and form type."""

    tickers: Sequence[str] = ()
    fiscal_years: Sequence[int] = ()
    items: Sequence[str] = ()
    forms: Sequence[str] = ()

    def to_metadata_filters(self) -> MetadataFilters | None:
        clauses: list[MetadataFilter | MetadataFilters] = []
        fields: list[tuple[str, list[str] | list[int]]] = [
            ("ticker", [t.upper() for t in self.tickers]),
            ("fiscal_year", [int(y) for y in self.fiscal_years]),
            ("item", [i.upper().removeprefix("ITEM").strip() for i in self.items]),
            ("form", [f.upper() for f in self.forms]),
        ]
        for key, values in fields:
            if len(values) == 1:
                clauses.append(MetadataFilter(key=key, value=values[0], operator=FilterOperator.EQ))
            elif values:
                clauses.append(MetadataFilter(key=key, value=values, operator=FilterOperator.IN))
        if not clauses:
            return None
        return MetadataFilters(filters=clauses, condition=FilterCondition.AND)
