# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
