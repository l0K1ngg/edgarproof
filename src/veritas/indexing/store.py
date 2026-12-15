"""On-disk index: chunk docstore, vector store, BM25 and a manifest.

Layout under ``<data_dir>/index``::

    manifest.json   embedding space id + schema version (guards against mixing models)
    docs.json       pipeline docstore: one content hash per source Document (dedupe)
    nodes.json      chunk docstore: text + metadata of every chunk (citations, BM25)
    vectors.json    LlamaIndex SimpleVectorStore (embeddings + filterable metadata)
    bm25/           bm25s index, rebuilt from nodes.json after each ingest

``SimpleVectorStore`` keeps milestone 1 dependency-free; the store boundary is
where Qdrant/pgvector plug in later.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import MetadataFilters, SimpleVectorStore, VectorStoreQuery
from llama_index.retrievers.bm25 import BM25Retriever

from veritas.errors import IndexMismatchError

SCHEMA_VERSION = 1


class IndexStore:
    """Load, mutate and persist the local index."""

    def __init__(self, path: Path, embed_id: str) -> None:
        self.path = path
        self.embed_id = embed_id
        self._check_manifest()
        self.docs = self._load_docstore(path / "docs.json")
        self.nodes = self._load_docstore(path / "nodes.json")
        vec_path = path / "vectors.json"
        self.vectors = (
            SimpleVectorStore.from_persist_path(str(vec_path))
            if vec_path.exists()
            else SimpleVectorStore()
        )
        self._bm25: BM25Retriever | None = None
        self._bm25_loaded = False

    # -- lifecycle -----------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    def _check_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get("embed_id") != self.embed_id:
            raise IndexMismatchError(
                f"Index at {self.path} was built with {manifest.get('embed_id')!r} but the "
                f"current embedding model is {self.embed_id!r}. Re-ingest with --rebuild."
            )

    @staticmethod
    def _load_docstore(p: Path) -> SimpleDocumentStore:
        return (
            SimpleDocumentStore.from_persist_path(str(p)) if p.exists() else SimpleDocumentStore()
        )

    def persist(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self.docs.persist(str(self.path / "docs.json"))
        self.nodes.persist(str(self.path / "nodes.json"))
        self.vectors.persist(str(self.path / "vectors.json"))
        if self._bm25 is not None:
            self._bm25.persist(str(self.path / "bm25"), show_progress=False)
        manifest = {"schema_version": SCHEMA_VERSION, "embed_id": self.embed_id}
        self.manifest_path.write_text(json.dumps(manifest, indent=2))

    # -- writes --------------------------------------------------------------------
    def upsert_nodes(self, nodes: Sequence[BaseNode]) -> int:
        """Replace all chunks of each affected source document with ``nodes``."""
        for ref_id in {n.ref_doc_id for n in nodes if n.ref_doc_id}:
            self.nodes.delete_ref_doc(ref_id, raise_error=False)
        # Embeddings live in the vector store; keep the docstore lean.
        lean = [n.model_copy(update={"embedding": None}) for n in nodes]
        self.nodes.add_documents(lean, allow_update=True)
        self._bm25 = None
        self._bm25_loaded = False
        return len(lean)

    def remove_stale_documents(self, accession: str, keep: set[str]) -> int:
        """Delete documents of a filing that a re-parse no longer produces.

        The pipeline's UPSERTS strategy never deletes, so without this a parser change
        (e.g. an Item that disappears) would leave orphaned chunks in the index.
        """
        stale = [
            doc_id
            for doc_id, doc in self.docs.docs.items()
            if doc.metadata.get("accession") == accession and doc_id not in keep
        ]
        for doc_id in stale:
            self.vectors.delete(doc_id)
            self.nodes.delete_ref_doc(doc_id, raise_error=False)
            self.docs.delete_document(doc_id, raise_error=False)
        if stale:
            self._bm25 = None
            self._bm25_loaded = False
        return len(stale)

    def rebuild_bm25(self) -> None:
        all_nodes = list(self.nodes.docs.values())
        self._bm25 = BM25Retriever.from_defaults(nodes=all_nodes) if all_nodes else None
        if self._bm25 is not None:
            # Gotcha (llama-index-retrievers-bm25 0.9): a freshly built retriever keeps
            # the corpus on the retriever, not on the bm25s object, so views created
            # with ``existing_bm25=`` would see ``corpus=None``. Loading from disk sets it.
            self._bm25.bm25.corpus = self._bm25.corpus
        self._bm25_loaded = True

    # -- reads ---------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.nodes.docs)

    def get_nodes(self, node_ids: Iterable[str]) -> list[TextNode]:
        out: list[TextNode] = []
        for nid in node_ids:
            node = self.nodes.get_node(nid, raise_error=False)
            if isinstance(node, TextNode):
                out.append(node)
        return out

    def _bm25_retriever(self) -> BM25Retriever | None:
        if not self._bm25_loaded:
            bm25_dir = self.path / "bm25"
            if bm25_dir.exists():
                self._bm25 = BM25Retriever.from_persist_dir(str(bm25_dir), show_progress=False)
            elif len(self):
                self.rebuild_bm25()
            self._bm25_loaded = True
        return self._bm25

    def bm25_search(
        self, query: str, k: int, filters: MetadataFilters | None = None
    ) -> list[tuple[str, float]]:
        """Top-``k`` ``(node_id, score)`` by BM25, restricted by metadata filters."""
        base = self._bm25_retriever()
        if base is None:
            return []
        try:
            # Cheap per-query view: shares the bm25s index, applies a filter mask.
            retriever = BM25Retriever(
                existing_bm25=base.bm25,
                similarity_top_k=min(k, len(base.corpus)),
                filters=filters,
            )
        except ValueError:  # every document filtered out
            return []
        hits = retriever.retrieve(query)
        return [(h.node.node_id, float(h.score or 0.0)) for h in hits if (h.score or 0.0) > 0]

    def vector_search(
        self, query_embedding: list[float], k: int, filters: MetadataFilters | None = None
    ) -> list[tuple[str, float]]:
        result = self.vectors.query(
            VectorStoreQuery(query_embedding=query_embedding, similarity_top_k=k, filters=filters)
        )
        ids = result.ids or []
        sims = result.similarities or [0.0] * len(ids)
        return list(zip(ids, (float(s) for s in sims), strict=False))

    def corpus(self) -> dict[str, list[int]]:
        """Indexed tickers and their fiscal years (shown to the planner)."""
        years: dict[str, set[int]] = {}
        for node in self.nodes.docs.values():
            m = node.metadata
            years.setdefault(str(m.get("ticker")), set()).add(int(m.get("fiscal_year", 0)))
        return {t: sorted(ys) for t, ys in sorted(years.items())}

    def stats(self) -> dict[str, Any]:
        by_filing: dict[str, int] = {}
        for node in self.nodes.docs.values():
            m = node.metadata
            key = (
                f"{m.get('ticker')} {m.get('form')} FY{m.get('fiscal_year')} ({m.get('accession')})"
            )
            by_filing[key] = by_filing.get(key, 0) + 1
        return {
            "path": str(self.path),
            "embed_id": self.embed_id,
            "source_documents": len(self.docs.docs),
            "chunks": len(self),
            "filings": dict(sorted(by_filing.items())),
        }
