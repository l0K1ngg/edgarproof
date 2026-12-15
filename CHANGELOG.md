# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added (milestone 3)
- **Embedded LanceDB vector store** behind a pluggable `VectorBackend` (`lancedb` default, `simple` JSON);
  explicit schema, cosine similarity, escaped and whitelisted SQL pre-filters; automatic one-off migration of
  a legacy `vectors.json` (kept as `.bak`). Opening the 13k-chunk index went from 22.6 s to 0.54 s,
  persisting from 11 s to 0.65 s; retrieval metrics are unchanged (see docs/adr/0002-vector-store.md).
- **HTTP API** (`veritas serve`, FastAPI): `/health`, `/v1/sources`, `/v1/search`, `/v1/ask`, `/v1/ask/stream`
  (SSE graph events), `/v1/runs/{id}` and `/v1/runs/{id}/resume`; optional bearer API key, CORS, input limits.
- **MCP server** (`veritas mcp`, official `mcp` SDK v2): `list_sources`, `search_filings`, `ask`, `review_run`.
- **Run accounting**: every result reports latency, LLM calls, prompt/completion tokens (provider-reported or
  estimated), optional USD cost and per-node timings. Optional Langfuse tracing (`[langfuse]` extra), off by default.
- `ResearchAgent.stream()` / `stream_resume()` / `get_run()` and a typed `RunResult`.
- Dockerfile (multi-stage, uv, non-root, healthcheck) and docker-compose; hadolint and image build in CI.
- Docs: `docs/api.md`, ADRs, a full Chinese README, SECURITY.md, CONTRIBUTING.md, real CLI screenshot.

### Changed (milestone 3)
- `ResearchAgent.invoke/resume` return `RunResult` instead of a raw state dict (`status="pending_review"`
  replaces the `__interrupt__` key).
- CLI imports heavy modules lazily: `veritas --help` went from 3.4 s to 0.45 s.
- Project description no longer says "GraphRAG" (planned, not implemented yet).

### Added (milestone 2)
- `veritas ingest --tickers/--preset/--years`, built-in corpus presets, paginated EDGAR history, and
  persistence after each ticker.
- Company-declared fiscal year from inline XBRL (`dei:DocumentFiscalYearFocus`), a cover-page section,
  a whole-document fallback for non-standard 10-K layouts, and removal of stale sections on re-parse.
- LangGraph research agent: planner, parallel `Send` retrieval, CRAG-style grading with query rewrite,
  cited claim synthesis, claim-level verification, `interrupt()` human review, SQLite checkpointer;
  `veritas ask` / `veritas resume`.
- Evaluation: a 78-question golden set with verified gold spans (`eval/`), span-based retrieval metrics,
  `veritas eval check-dataset|retrieval|generation`, and the first retrieval ablation (`eval/results/`).
- `FakeLLM` scripting by prompt marker for offline graph tests.

### Added (milestone 1)
- Milestone 1: SEC EDGAR client (fair-access rate limiting, disk cache, retries), iXBRL to text, 10-K Item splitter,
  incremental LlamaIndex ingestion, hybrid BM25 + dense retrieval with weighted RRF, cross-encoder rerank,
  metadata filters, character-span citations, typer CLI, offline test suite and CI.
