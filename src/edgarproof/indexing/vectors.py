"""Pluggable vector backends behind LlamaIndex's `BasePydanticVectorStore` interface.

* ``lancedb`` (default when installed: ``pip install 'edgarproof[lancedb]'``; code in
  :mod:`edgarproof.indexing.lance`): an embedded, columnar, on-disk table. Opening is instant,
  writes are incremental (no full-file rewrite) and metadata filters run as SQL
  pre-filters, so several processes (CLI, API, MCP) can read the same index.
* ``simple``: LlamaIndex's in-memory ``SimpleVectorStore`` persisted as JSON.
  Dependency-free; handy for tiny corpora and tests.

Why a first-party LanceDB adapter instead of ``llama-index-vector-stores-lancedb``
(0.7.1, checked against lancedb 0.42)? That integration imports pandas without declaring
it, raises ``Warning`` on an empty result, interpolates filter values into SQL
unescaped, infers the metadata schema from the first batch and scores by L2. This
adapter has an explicit schema, cosine similarity, escaped and whitelisted filters,
and stores no chunk text (the docstore owns it). See docs/adr/0002-vector-store.md.
"""

from __future__ import annotations

import importlib.util
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    SimpleVectorStore,
    VectorStoreQuery,
)
from llama_index.core.vector_stores.types import BasePydanticVectorStore

from edgarproof.errors import ConfigError

VectorBackendName = Literal["lancedb", "simple"]
#: What users configure; "auto" = the index's recorded backend, else lancedb if installed.
VectorBackendSetting = Literal["auto", "lancedb", "simple"]

#: Metadata columns stored next to each vector (the only keys filters may use).
FILTER_KEYS: tuple[str, ...] = ("ticker", "fiscal_year", "item", "form", "accession")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sql_literal(value: object) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int | float):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def filters_to_sql(filters: MetadataFilters) -> str:
    """Translate LlamaIndex filters into a safe LanceDB SQL predicate.

    Keys are whitelisted (:data:`FILTER_KEYS`) and values escaped, so user- or
    LLM-supplied filter values cannot inject SQL.
    """
    parts: list[str] = []
    for f in filters.filters:
        if isinstance(f, MetadataFilters):
            parts.append(f"({filters_to_sql(f)})")
            continue
        parts.append(_clause(f))
    joiner = " OR " if filters.condition == FilterCondition.OR else " AND "
    return joiner.join(parts) if parts else "TRUE"


def _clause(f: MetadataFilter) -> str:
    if f.key not in FILTER_KEYS or not _IDENT.match(f.key):
        raise ValueError(f"Unsupported filter key {f.key!r}; allowed: {sorted(FILTER_KEYS)}")
    col = f.key
    op = f.operator
    if op in (FilterOperator.IN, FilterOperator.NIN):
        values = f.value if isinstance(f.value, list) else [f.value]
        if not values:
            return "FALSE" if op == FilterOperator.IN else "TRUE"
        inner = ", ".join(_sql_literal(v) for v in values)
        return f"{col} {'IN' if op == FilterOperator.IN else 'NOT IN'} ({inner})"
    sql_ops = {
        FilterOperator.EQ: "=",
        FilterOperator.NE: "!=",
        FilterOperator.GT: ">",
        FilterOperator.GTE: ">=",
        FilterOperator.LT: "<",
        FilterOperator.LTE: "<=",
    }
    if op not in sql_ops:
        raise ValueError(f"Unsupported filter operator {op!r}")
    return f"{col} {sql_ops[op]} {_sql_literal(f.value)}"


def node_row(
    node_id: str, ref_doc_id: str | None, vector: Sequence[float], metadata: dict[str, Any]
) -> dict[str, Any]:
    row: dict[str, Any] = {"id": node_id, "ref_doc_id": ref_doc_id, "vector": list(vector)}
    for key in FILTER_KEYS:
        value = metadata.get(key)
        row[key] = int(value) if key == "fiscal_year" and value is not None else value
    return row


# --- backend wrappers (persistence + search) ---------------------------------------------
class VectorBackend(ABC):
    """Owns one LlamaIndex vector store and how it is persisted and searched."""

    name: VectorBackendName
    store: BasePydanticVectorStore

    @abstractmethod
    def persist(self) -> None: ...

    @abstractmethod
    def count(self) -> int: ...

    def delete(self, ref_doc_id: str) -> None:
        self.store.delete(ref_doc_id)

    def search(
        self, embedding: list[float], k: int, filters: MetadataFilters | None = None
    ) -> list[tuple[str, float]]:
        result = self.store.query(
            VectorStoreQuery(query_embedding=embedding, similarity_top_k=k, filters=filters)
        )
        ids = result.ids or []
        sims = result.similarities or [0.0] * len(ids)
        return list(zip(ids, (float(s) for s in sims), strict=False))


class SimpleBackend(VectorBackend):
    name: VectorBackendName = "simple"

    def __init__(self, index_dir: Path) -> None:
        self.path = index_dir / "vectors.json"
        self.store: SimpleVectorStore = (
            SimpleVectorStore.from_persist_path(str(self.path))
            if self.path.exists()
            else SimpleVectorStore()
        )

    def persist(self) -> None:
        self.store.persist(str(self.path))

    def count(self) -> int:
        return len(self.store.data.embedding_dict)


def lancedb_available() -> bool:
    return importlib.util.find_spec("lancedb") is not None


def open_vector_backend(name: VectorBackendName, index_dir: Path) -> VectorBackend:
    if name == "simple":
        return SimpleBackend(index_dir)
    if name == "lancedb":
        if not lancedb_available():
            raise ConfigError(
                f"The index at {index_dir} uses LanceDB, which is not installed. "
                "Run: pip install 'edgarproof[lancedb]' (or set EDGARPROOF_VECTOR_BACKEND=simple "
                "and re-ingest with --rebuild)."
            )
        from edgarproof.indexing.lance import LanceBackend

        return LanceBackend(index_dir)
    raise ValueError(f"Unknown vector backend {name!r}")
