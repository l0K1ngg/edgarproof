# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-12-18

First tagged release.

- Generation evaluation on the local Qwen3-4B-Instruct-2507 (Q4_K_M) model, audited question by question
  by an AI agent (not a human): main sample 45/50 (v7; local judge 44/50, strict re-judge 44/50);
  hard set 23/28 (hard_v4; local judge 21/28, strict re-judge 21/28). The hard set was written by an AI agent.
- README: demo GIF at the top (`docs/demo.gif`), short quickstart, CI badge in the Chinese README.

### Added
- Hard-set generation run on the local model with a per-question audit (AI agent, not a human):
  audited 20/28, judge and strict re-judge 18/28.
- Gzipped filing texts under `tests/fixtures/filings/` so the golden-span test runs on a clean checkout.

### Fixed
- CI: `UV_LINK_MODE=copy` so NLTK does not refuse hardlinked stopword files; hadolint DL4006 in the
  Dockerfile (`SHELL` with pipefail); actions moved off Node 20.

### Added
- Harder question set `eval/datasets/golden_hard.jsonl` (28 questions, AI-authored), not yet run for generation at that point.
- v3 generation run on the local model with a per-question audit (AI agent, not a human):
  audited 42/50, judge and strict re-judge 41/50.

### Changed (post-baseline optimisation round)
- **Agent**: planner rules for comparisons (one sub-query per company and period, split in code when the model does
  not), guessed Item filters dropped unless the question names an Item, partial answers with an explicit
  "Not found in the evidence" list instead of all-or-nothing abstention, round-robin evidence selection across
  sub-queries, full-chunk passages (10 x 2,600 characters instead of 15 x 1,500), first-JSON-object parsing.
- **LLM calls**: hard wall-clock timeout per call (default 180 s), bounded retries with backoff
  (EDGARPROOF_LLM_TIMEOUT_S, _MAX_RETRIES, _RETRY_BACKOFF_S). Client-side retries are off.
- **Eval**: generation --resume, --question-timeout-s, judge failures become error rows, eval rescore,
  scripts/watch_eval.sh watchdog.
- **Parser**: PepsiCo (statements inside Item 7) and Intel (cross-reference layout) financial statements are
  labelled Item 8. Re-run: edgarproof ingest PEP INTC --years 3 --no-facts.
- **SEC User-Agent** has no default and placeholder values are rejected with a help message.
- XBRL fact evidence states that values are as first reported.

### Changed (rename)
- **The project is now EdgarProof.** PyPI distribution, import package and CLI are all `edgarproof`
  (was `veritas-rag` / `veritas`). Environment variables use the `EDGARPROOF_` prefix; legacy
  `VERITAS_*` variables are still read (the new prefix wins) and emit a `FutureWarning`. `.env` files
  must use the new prefix. Docker image, compose service and volume, MCP server name and API title follow.

### Added (milestone 4)
- **Exact financial facts from XBRL** (edgarproof.facts): annual values from SEC companyfacts in a local
  SQLite store (86k facts for the 20-company corpus), friendly metric aliases (revenue, net_income,
  eps_diluted, operating_cash_flow, ...) with per-year concept fallback, fiscal years matched to the
  10-K that reported them, and provenance (accession, filing index URL, concept API URL).
  edgarproof facts sync|get|metrics|concepts; ingest also syncs facts (--no-facts to skip).
- **Agent tool routing**: the planner picks tool="facts" (with metrics) or tool="text" per
  sub-query; fact evidence is cited as XBRL and falls back to text search when no fact exists.
- GET /v1/facts and the MCP tool financial_facts.
- **Hot reload**: ingest writes a manifest generation id (atomic writes); the API and MCP server
  swap in the new index without a restart and keep serving the old one if a reload fails.
- **Rate limiting**: per-client-IP token bucket on /v1 routes (EDGARPROOF_API_RATE_LIMIT_PER_MINUTE,
  429 + Retry-After).
- Optional markdown rendering of 10-K data tables (EDGARPROOF_TABLE_MODE=markdown), measured and left off.
- Golden set grown from 78 to 126 questions: 12 Item 1A questions, 8 Item 8 note questions and 28
  numeric questions whose gold value comes from XBRL and whose printed value is verified in the
  filing text. New metric value_hit@k for numeric questions.

### Changed (milestone 4)
- **Lean core install**: FastAPI/uvicorn/MCP moved to the [serve] extra and LanceDB to [lancedb]
  ([all] for both). EDGARPROOF_VECTOR_BACKEND=auto (new default) uses the index's recorded backend,
  else LanceDB if installed, else the JSON store. Clean venv: 368 MB core vs 778 MB with
  [serve,lancedb]. edgarproof serve/mcp print an install hint when the extra is missing.
- Financial statements printed on F-pages after Item 15 (CVX, DIS, NFLX, NVDA, ORCL) are now
  labelled Item 8 instead of Item 15/16.
- LanceDB queries no longer emit a projection warning on every search.

### Added (milestone 3)
- **Embedded LanceDB vector store** behind a pluggable `VectorBackend` (`lancedb` default, `simple` JSON);
  explicit schema, cosine similarity, escaped and whitelisted SQL pre-filters; automatic one-off migration of
  a legacy `vectors.json` (kept as `.bak`). Opening the 13k-chunk index went from 22.6 s to 0.54 s,
  persisting from 11 s to 0.65 s; retrieval metrics are unchanged (see docs/adr/0002-vector-store.md).
- **HTTP API** (`edgarproof serve`, FastAPI): `/health`, `/v1/sources`, `/v1/search`, `/v1/ask`, `/v1/ask/stream`
  (SSE graph events), `/v1/runs/{id}` and `/v1/runs/{id}/resume`; optional bearer API key, CORS, input limits.
- **MCP server** (`edgarproof mcp`, official `mcp` SDK v2): `list_sources`, `search_filings`, `ask`, `review_run`.
- **Run accounting**: every result reports latency, LLM calls, prompt/completion tokens (provider-reported or
  estimated), optional USD cost and per-node timings. Optional Langfuse tracing (`[langfuse]` extra), off by default.
- `ResearchAgent.stream()` / `stream_resume()` / `get_run()` and a typed `RunResult`.
- Dockerfile (multi-stage, uv, non-root, healthcheck) and docker-compose; hadolint and image build in CI.
- Docs: `docs/api.md`, ADRs, a full Chinese README, SECURITY.md, CONTRIBUTING.md, real CLI screenshot.

### Changed (milestone 3)
- `ResearchAgent.invoke/resume` return `RunResult` instead of a raw state dict (`status="pending_review"`
  replaces the `__interrupt__` key).
- CLI imports heavy modules lazily: `edgarproof --help` went from 3.4 s to 0.45 s.
- Project description no longer says "GraphRAG" (planned, not implemented yet).

### Added (milestone 2)
- `edgarproof ingest --tickers/--preset/--years`, built-in corpus presets, paginated EDGAR history, and
  persistence after each ticker.
- Company-declared fiscal year from inline XBRL (`dei:DocumentFiscalYearFocus`), a cover-page section,
  a whole-document fallback for non-standard 10-K layouts, and removal of stale sections on re-parse.
- LangGraph research agent: planner, parallel `Send` retrieval, CRAG-style grading with query rewrite,
  cited claim synthesis, claim-level verification, `interrupt()` human review, SQLite checkpointer;
  `edgarproof ask` / `edgarproof resume`.
- Evaluation: a 78-question golden set with verified gold spans (`eval/`), span-based retrieval metrics,
  `edgarproof eval check-dataset|retrieval|generation`, and the first retrieval ablation (`eval/results/`).
- `FakeLLM` scripting by prompt marker for offline graph tests.

### Added (milestone 1)
- Milestone 1: SEC EDGAR client (fair-access rate limiting, disk cache, retries), iXBRL to text, 10-K Item splitter,
  incremental LlamaIndex ingestion, hybrid BM25 + dense retrieval with weighted RRF, cross-encoder rerank,
  metadata filters, character-span citations, typer CLI, offline test suite and CI.
