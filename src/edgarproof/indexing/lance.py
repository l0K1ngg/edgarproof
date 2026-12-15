"""LanceDB vector backend (optional extra: ``pip install 'edgarproof[lancedb]'``)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores import VectorStoreQuery, VectorStoreQueryResult
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from pydantic import PrivateAttr

from edgarproof.indexing.vectors import (
    FILTER_KEYS,
    VectorBackend,
    VectorBackendName,
    _sql_literal,
    filters_to_sql,
    node_row,
)

#: Arrow types of the metadata columns stored next to each vector.
FILTER_FIELDS: dict[str, pa.DataType] = {
    "ticker": pa.string(),
    "fiscal_year": pa.int32(),
    "item": pa.string(),
    "form": pa.string(),
    "accession": pa.string(),
}
assert tuple(FILTER_FIELDS) == FILTER_KEYS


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
            .select(["id", "_distance"])
            .limit(query.similarity_top_k)
        )
        if query.filters is not None:
            q = q.where(filters_to_sql(query.filters), prefilter=True)
        result = q.to_arrow()
        ids = [str(i) for i in result.column("id").to_pylist()]
        sims = [1.0 - float(d) for d in result.column("_distance").to_pylist()]
        return VectorStoreQueryResult(nodes=None, similarities=sims, ids=ids)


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
