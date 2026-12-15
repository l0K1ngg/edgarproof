"""Pluggable vector backends behind LlamaIndex's `BasePydanticVectorStore` interface.

* ``lancedb`` (default): an embedded, columnar, on-disk table. Opening is instant,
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

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import lancedb
import pyarrow as pa
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    SimpleVectorStore,
    VectorStoreQuery,
    VectorStoreQueryResult,
)
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from pydantic import PrivateAttr

VectorBackendName = Literal["lancedb", "simple"]

#: Metadata columns stored next to each vector (the only keys filters may use).
FILTER_FIELDS: dict[str, pa.DataType] = {
    "ticker": pa.string(),
    "fiscal_year": pa.int32(),
    "item": pa.string(),
    "form": pa.string(),
    "accession": pa.string(),
}
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sql_literal(value: object) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int | float):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def filters_to_sql(filters: MetadataFilters) -> str:
    """Translate LlamaIndex filters into a safe LanceDB SQL predicate.

    Keys are whitelisted (:data:`FILTER_FIELDS`) and values escaped, so user- or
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
    if f.key not in FILTER_FIELDS or not _IDENT.match(f.key):
        raise ValueError(f"Unsupported filter key {f.key!r}; allowed: {sorted(FILTER_FIELDS)}")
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


class LanceVectorStore(BasePydanticVectorStore):
    """Minimal LanceDB-backed vector store (exact cosine search, SQL pre-filters)."""

    stores_text: bool = False
    flat_metadata: bool = True
    uri: str
    table_name: str = "chunks"

    _db: Any = PrivateAttr(default=None)
    _table: Any = PrivateAttr(default=None)

    def __init__(self, uri: str | Path, table_name: str = "chunks") -> None:
        super().__init__(stores_text=False, uri=str(uri), table_name=table_name)
        Path(self.uri).mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(self.uri)
        self._table = self._db.open_table(table_name) if self._exists() else None

    def _exists(self) -> bool:
        return self.table_name in self._db.list_tables().tables

    @property
    def client(self) -> Any:
        return self._db

    # -- writes ----------------------------------------------------------------------------
    @staticmethod
    def _schema(dim: int) -> pa.Schema:
        fields = [
            pa.field("id", pa.string(), nullable=False),
            pa.field("ref_doc_id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ]
        fields += [pa.field(k, t) for k, t in FILTER_FIELDS.items()]
        return pa.schema(fields)

    def add_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        """Append pre-built rows (id, ref_doc_id, vector + filter fields)."""
        if not rows:
            return
        if self._table is None:
            schema = self._schema(len(rows[0]["vector"]))
            self._table = self._db.create_table(self.table_name, schema=schema)
        batch = pa.Table.from_pylist(list(rows), schema=self._table.schema)
        self._table.add(batch)

    def add(self, nodes: Sequence[BaseNode], **add_kwargs: Any) -> list[str]:
        rows = [node_row(n.node_id, n.ref_doc_id, n.get_embedding(), n.metadata) for n in nodes]
        self.add_rows(rows)
        return [n.node_id for n in nodes]

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        if self._table is not None:
            self._table.delete(f"ref_doc_id = {_sql_literal(ref_doc_id)}")

    def optimize(self) -> None:
        """Compact fragments created by incremental writes and drop old versions."""
        if self._table is not None:
            self._table.optimize()

    # -- reads -----------------------------------------------------------------------------
    def count(self) -> int:
        return 0 if self._table is None else int(self._table.count_rows())

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        if self._table is None or query.query_embedding is None:
            return VectorStoreQueryResult(nodes=[], similarities=[], ids=[])
        q = (
            self._table.search(list(query.query_embedding), vector_column_name="vector")
            .distance_type("cosine")
            .select(["id"])
            .limit(query.similarity_top_k)
        )
        if query.filters is not None:
            q = q.where(filters_to_sql(query.filters), prefilter=True)
        result = q.to_arrow()
        ids = [str(i) for i in result.column("id").to_pylist()]
        sims = [1.0 - float(d) for d in result.column("_distance").to_pylist()]
        return VectorStoreQueryResult(nodes=None, similarities=sims, ids=ids)


def node_row(
    node_id: str, ref_doc_id: str | None, vector: Sequence[float], metadata: dict[str, Any]
) -> dict[str, Any]:
    row: dict[str, Any] = {"id": node_id, "ref_doc_id": ref_doc_id, "vector": list(vector)}
    for key in FILTER_FIELDS:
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


class LanceBackend(VectorBackend):
    name: VectorBackendName = "lancedb"

    def __init__(self, index_dir: Path) -> None:
        self.store: LanceVectorStore = LanceVectorStore(index_dir / "lancedb")
        legacy = index_dir / "vectors.json"
        if self.store.count() == 0 and legacy.exists():
            migrate_simple_json(legacy, self.store)

    def persist(self) -> None:
        self.store.optimize()

    def count(self) -> int:
        return self.store.count()


def migrate_simple_json(path: Path, target: LanceVectorStore, batch: int = 2000) -> int:
    """One-off import of a milestone-1/2 ``vectors.json`` (kept as ``.bak``)."""
    data = json.loads(path.read_text())
    emb: dict[str, list[float]] = data["embedding_dict"]
    refs: dict[str, str] = data.get("text_id_to_ref_doc_id", {})
    meta: dict[str, dict[str, Any]] = data.get("metadata_dict", {})
    rows = [node_row(nid, refs.get(nid), vec, meta.get(nid, {})) for nid, vec in emb.items()]
    for i in range(0, len(rows), batch):
        target.add_rows(rows[i : i + batch])
    path.rename(path.with_name(path.name + ".bak"))
    return len(rows)


def open_vector_backend(name: VectorBackendName, index_dir: Path) -> VectorBackend:
    if name == "simple":
        return SimpleBackend(index_dir)
    if name == "lancedb":
        return LanceBackend(index_dir)
    raise ValueError(f"Unknown vector backend {name!r}")
