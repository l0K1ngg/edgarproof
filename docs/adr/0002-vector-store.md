# ADR 0002: Embedded LanceDB vector store behind a pluggable backend

- Status: accepted (milestone 3)
- Date: 2026-12-15

## Context

Milestones 1-2 used LlamaIndex's `SimpleVectorStore`, persisted as one JSON file. On the
evaluation corpus (13,462 chunks, 384-d bge-small vectors) that file was 124 MB:
**opening the index took 22.6 s** (21 s of it parsing `vectors.json`) and every persist
rewrote the whole file (**11 s**). That cost was paid on every CLI call, every API start
and after every ticker during ingestion.

## Options measured

Same 13,462 vectors and the same machine (8 vCPU, no GPU). 20 random queries were checked
against an exact NumPy cosine top-10, with and without a `ticker IN (...) AND fiscal_year = 2025`
filter.

| Option (versions) | Bulk add | Open | Query open / filtered | Disk | Top-10 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| SimpleVectorStore JSON (llama-index-core 0.14.26) | n/a | 21.0 s | brute force in Python | 124 MB | 1.0 |
| Qdrant local mode (qdrant-client 1.20.1, llama-index-vector-stores-qdrant 0.11.0) | 8.1 s | 1.41 s | 15.9 / **179** ms | 73 MB | 1.0 |
| LanceDB (lancedb 0.42.1, llama-index-vector-stores-lancedb 0.7.1) | 0.8 s | ~0 s | 34 / 28 ms | 27 MB | 1.0 |

Qualitative findings:

* **Qdrant**'s LlamaIndex integration is the cleaner of the two (cosine scores, rich filter
  support, the same code works against a Qdrant server). But *local mode* filters in Python,
  so filtered queries were 6x slower than LanceDB's. It also locks its storage folder, so only
  one process can open it at a time: the API server, MCP server and CLI could not share an index.
* **LanceDB** is fast and multi-process safe. Its LlamaIndex integration (0.7.1) has sharp
  edges, though:
  - it imports `pandas` without declaring the dependency;
  - it raises `Warning` on an empty result;
  - it interpolates string filter values into SQL without escaping;
  - it infers the metadata schema from the first batch;
  - it scores by L2.

## Decision

Use **LanceDB** with a small first-party adapter (`edgarproof.indexing.vectors.LanceVectorStore`,
about 120 lines) that implements LlamaIndex's `BasePydanticVectorStore`. The adapter has:

* an explicit Arrow schema with `id`, `ref_doc_id`, `vector`, and the filter columns
  `ticker`, `fiscal_year`, `item`, `form` and `accession`. It stores no chunk text,
  because the docstore owns the text;
* exact cosine search with SQL **pre-filters**. Filter keys are whitelisted and values
  escaped, so planner- or user-supplied filters cannot inject SQL (covered by a test);
* empty results instead of exceptions, and `optimize()` compaction on persist.

The backend stays pluggable (`EDGARPROOF_VECTOR_BACKEND=lancedb|simple`). The same contract
test suite runs against every backend. A legacy `vectors.json` is migrated automatically on
first open and kept as `vectors.json.bak`.

## Results on the evaluation corpus

| | Before (JSON) | After (LanceDB) |
| --- | ---: | ---: |
| Open full index (docstores + vectors + BM25) | 22.6 s | **0.54 s** |
| Persist | 11 s (vectors only) | **0.65 s** (everything) |
| Vector store on disk | 124 MB | 41 MB |
| Dense retrieval latency (eval, per query, includes query embedding) | 193 ms | **21 ms** |
| Retrieval quality (Recall, MRR, nDCG @5/@10, all modes) | baseline | **identical** |

Search is still exact (no ANN index). At about 1M chunks we would add an IVF-PQ index or
move to a Qdrant or pgvector server. Either is a new `VectorBackend` subclass.
