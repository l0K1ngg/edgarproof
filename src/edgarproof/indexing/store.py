"""On-disk index: chunk docstore, vector store, BM25 and a manifest.

Layout under ``<data_dir>/index``::

    manifest.json   embedding space id, vector backend, schema version, generation id
    docs.json       pipeline docstore: one content hash per source Document (dedupe)
    nodes.json      chunk docstore: text + metadata of every chunk (citations, BM25)
    lancedb/        vectors + filter columns (default backend; ``vectors.json`` for "simple")
    bm25/           bm25s index, rebuilt from nodes.json after each ingest

The vector backend is pluggable (see :mod:`edgarproof.indexing.vectors`).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import MetadataFilters
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.retrievers.bm25 import BM25Retriever

from edgarproof.errors import IndexMismatchError
from edgarproof.indexing.vectors import (
    VectorBackend,
    VectorBackendName,
    VectorBackendSetting,
    lancedb_available,
    open_vector_backend,
)

SCHEMA_VERSION = 2


def _atomic(path: Path, write: Callable[[str], object]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(str(tmp))
    os.replace(tmp, path)


def index_generation(index_dir: Path) -> str | None:
    """Id of the last persisted state of an index (changes on every persist)."""
    manifest_path = index_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text())
        return str(manifest.get("generation") or manifest_path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


class IndexStore:
    """Load, mutate and persist the local index."""

    def __init__(
        self, path: Path, embed_id: str, vector_backend: VectorBackendSetting = "auto"
    ) -> None:
        self.path = path
        self.embed_id = embed_id
        recorded = self._check_manifest()
        self.docs = self._load_docstore(path / "docs.json")
        self.nodes = self._load_docstore(path / "nodes.json")
        name: VectorBackendName
        if vector_backend != "auto":
            name = vector_backend
        elif recorded in ("lancedb", "simple"):
            name = recorded  # type: ignore[assignment]
        else:
            name = "lancedb" if lancedb_available() else "simple"
        self.backend: VectorBackend = open_vector_backend(name, path)
        self._bm25: BM25Retriever | None = None
        self._bm25_loaded = False

    # -- lifecycle -----------------------------------------------------------------
    @property
    def vectors(self) -> BasePydanticVectorStore:
        """The LlamaIndex vector store (handed to the ingestion pipeline)."""
        return self.backend.store

    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    def _check_manifest(self) -> str | None:
        """Validate the embedding space; return the recorded vector backend, if any."""
        if not self.manifest_path.exists():
            return None
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get("embed_id") != self.embed_id:
            raise IndexMismatchError(
                f"Index at {self.path} was built with {manifest.get('embed_id')!r} but the "
                f"current embedding model is {self.embed_id!r}. Re-ingest with --rebuild."
            )
        backend = manifest.get("vector_backend")
        return str(backend) if backend else None

    @staticmethod
    def _load_docstore(p: Path) -> SimpleDocumentStore:
        return (
            SimpleDocumentStore.from_persist_path(str(p)) if p.exists() else SimpleDocumentStore()
        )

    def persist(self) -> None:
        """Write everything; the manifest goes last with a new generation id.

        JSON files are replaced atomically, so a server hot-reloading on a generation
        change never reads a half-written docstore.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        _atomic(self.path / "docs.json", self.docs.persist)
        _atomic(self.path / "nodes.json", self.nodes.persist)
        self.backend.persist()
        if self._bm25 is not None:
            self._bm25.persist(str(self.path / "bm25"), show_progress=False)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "embed_id": self.embed_id,
            "vector_backend": self.backend.name,
            "generation": uuid.uuid4().hex,
            "updated_at": time.time(),
        }
        text = json.dumps(manifest, indent=2) + "\n"
        _atomic(self.manifest_path, lambda p: Path(p).write_text(text))

    @property
    def generation(self) -> str | None:
        return index_generation(self.path)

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
            self.backend.delete(doc_id)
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
        return self.backend.search(query_embedding, k, filters)

    def corpus(self) -> dict[str, list[int]]:
        """Indexed tickers and their fiscal years (shown to the planner)."""
        years: dict[str, set[int]] = {}
        for node in self.nodes.docs.values():
            m = node.metadata
            years.setdefault(str(m.get("ticker")), set()).add(int(m.get("fiscal_year", 0)))
        return {t: sorted(ys) for t, ys in sorted(years.items())}

    def corpus_companies(self) -> dict[str, str]:
        """Indexed tickers and the company names of their filings."""
        names: dict[str, str] = {}
        for node in self.nodes.docs.values():
            m = node.metadata
            ticker = str(m.get("ticker"))
            if ticker not in names and m.get("company"):
                names[ticker] = str(m.get("company"))
        return dict(sorted(names.items()))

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
            "vector_backend": self.backend.name,
            "vectors": self.backend.count(),
            "filings": dict(sorted(by_filing.items())),
        }
