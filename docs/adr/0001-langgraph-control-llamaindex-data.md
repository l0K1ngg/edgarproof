# ADR 0001: LangGraph for control flow, LlamaIndex for data

- Status: accepted (milestone 1-2)
- Date: 2026-12-15

## Context

EdgarProof needs (a) document ingestion, chunking, embeddings, hybrid retrieval and an index
that can be updated incrementally, and (b) a multi-step agent with branches, retries,
parallel fan-out, durable pauses for human review and resumability.

## Decision

* **LlamaIndex** owns the data plane: `IngestionPipeline` (content-hash upserts), node
  parsers, `BaseEmbedding`, `BasePydanticVectorStore`, the BM25 retriever, and the
  `BaseRetriever` interface our `HybridRetriever` implements.
* **LangGraph** owns the control plane: a `StateGraph` with `Send` fan-out, conditional
  edges for the CRAG-style retry loop, `interrupt()` for review, and a SQLite checkpointer.
* Nodes call LlamaIndex objects through narrow, injected interfaces (`LLM.complete`,
  `HybridRetriever.search`), so the graph is tested fully offline with `FakeLLM`.

## Consequences

* The two libraries never share state objects. Graph state is plain `TypedDict`s, which
  keeps checkpoints serializable and versionable.
* LangChain callbacks (e.g. Langfuse) see graph and node spans. LLM calls made through
  LlamaIndex are not LangChain runs, so per-call usage is accounted by EdgarProof itself
  (`RunStats`), not by the tracer.
