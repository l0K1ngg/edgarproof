"""Vector backend contract tests: every backend must behave the same."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

from edgarproof.indexing.lance import LanceBackend
from edgarproof.indexing.store import IndexStore
from edgarproof.indexing.vectors import (
    VectorBackendName,
    filters_to_sql,
    open_vector_backend,
)
from edgarproof.ingestion.pipeline import Ingestor

BACKENDS: list[VectorBackendName] = ["lancedb", "simple"]


def _node(nid: str, ref: str, vec: list[float], ticker: str, year: int) -> TextNode:
    node = TextNode(
        id_=nid,
        text="",
        embedding=vec,
        metadata={"ticker": ticker, "fiscal_year": year, "item": "7", "form": "10-K"},
    )
    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=ref)
    return node


NODES = [
    _node("a1", "docA", [1.0, 0.0, 0.0], "AAA", 2024),
    _node("a2", "docA", [0.9, 0.1, 0.0], "AAA", 2025),
    _node("b1", "docB", [0.0, 1.0, 0.0], "BBB", 2025),
    _node("c1", "docC", [0.0, 0.0, 1.0], "O'NEIL", 2025),
]


def _eq(key: str, value: str | int) -> MetadataFilters:
    return MetadataFilters(filters=[MetadataFilter(key=key, value=value)])


@pytest.mark.parametrize("name", BACKENDS)
def test_backend_contract(name: VectorBackendName, tmp_path: Path) -> None:
    backend = open_vector_backend(name, tmp_path)
    assert backend.search([1.0, 0.0, 0.0], 3) == []  # empty store is not an error
    backend.store.add(NODES)
    assert backend.count() == 4

    ids = [nid for nid, _ in backend.search([1.0, 0.0, 0.0], 2)]
    assert ids == ["a1", "a2"]
    top_id, top_sim = backend.search([1.0, 0.0, 0.0], 1)[0]
    assert top_id == "a1"
    assert top_sim == pytest.approx(1.0, abs=1e-5)  # cosine similarity

    in_filter = MetadataFilters(
        filters=[
            MetadataFilter(key="ticker", value=["BBB", "O'NEIL"], operator=FilterOperator.IN),
            MetadataFilter(key="fiscal_year", value=2025),
        ],
        condition=FilterCondition.AND,
    )
    assert {nid for nid, _ in backend.search([1.0, 0.0, 0.0], 10, in_filter)} == {"b1", "c1"}
    assert [nid for nid, _ in backend.search([1.0, 0.0, 0.0], 10, _eq("ticker", "O'NEIL"))] == [
        "c1"
    ]
    assert backend.search([1.0, 0.0, 0.0], 10, _eq("ticker", "ZZZ")) == []

    backend.delete("docA")
    assert backend.count() == 2
    backend.persist()
    reopened = open_vector_backend(name, tmp_path)
    assert reopened.count() == 2
    assert {nid for nid, _ in reopened.search([1.0, 0.0, 0.0], 10)} == {"b1", "c1"}


def test_filters_are_escaped_and_whitelisted() -> None:
    sql = filters_to_sql(_eq("ticker", "x' OR '1'='1"))
    assert sql == "ticker = 'x'' OR ''1''=''1'"
    with pytest.raises(ValueError, match="Unsupported filter key"):
        filters_to_sql(_eq("ticker = 1 OR 1", "x"))
    with pytest.raises(ValueError, match="Unsupported filter key"):
        filters_to_sql(_eq("text", "x"))
    nested = MetadataFilters(
        filters=[_eq("ticker", "A"), _eq("fiscal_year", 2025)], condition=FilterCondition.OR
    )
    assert filters_to_sql(nested) == "(ticker = 'A') OR (fiscal_year = 2025)"


def test_legacy_json_index_is_migrated(tmp_path: Path) -> None:
    simple = open_vector_backend("simple", tmp_path)
    simple.store.add(NODES)
    simple.persist()
    assert (tmp_path / "vectors.json").exists()

    lance = LanceBackend(tmp_path)
    assert lance.count() == 4
    assert not (tmp_path / "vectors.json").exists()
    assert (tmp_path / "vectors.json.bak").exists()  # original kept, never deleted
    assert [nid for nid, _ in lance.search([0.0, 1.0, 0.0], 1)] == ["b1"]


@pytest.mark.parametrize("name", BACKENDS)
def test_index_store_end_to_end(name: VectorBackendName, populated: Ingestor) -> None:
    """Same ingest through either backend gives identical vector rankings."""
    store = populated.store
    other = IndexStore(store.path.parent / f"idx-{name}", store.embed_id, name)
    nodes = list(store.nodes.docs.values())
    query = [0.1] * 256
    base = store.vector_search(query, 5)
    emb = _embeddings(store)
    other.vectors.add(
        [n.model_copy(update={"embedding": emb[n.node_id]}) for n in nodes if n.node_id in emb]
    )
    assert [i for i, _ in other.vector_search(query, 5)] == [i for i, _ in base]
    other.persist()
    manifest = json.loads(other.manifest_path.read_text())
    assert manifest["vector_backend"] == name


def _embeddings(store: IndexStore) -> dict[str, list[float]]:
    table = store.backend.store.client.open_table("chunks").to_arrow()
    return dict(
        zip(table.column("id").to_pylist(), table.column("vector").to_pylist(), strict=True)
    )
