# HTTP API and MCP server

## HTTP API (`edgarproof serve`)

Needs the `serve` extra: `pip install 'edgarproof[serve]'` (the Docker image includes it).

```bash
edgarproof serve                       # http://127.0.0.1:8000, interactive docs at /docs
EDGARPROOF_API_KEY=change-me edgarproof serve --host 0.0.0.0   # require a bearer token
```

| Method | Path | Needs LLM | Description |
| --- | --- | :---: | --- |
| GET | `/health` | | Liveness, chunk count, backend, whether an LLM is configured (no auth) |
| GET | `/v1/sources` | | Indexed tickers and fiscal years |
| POST | `/v1/search` | | Hybrid, BM25 or vector search with ticker, year and Item filters |
| GET | `/v1/facts?ticker=AAPL&metric=revenue&fiscal_year=2025` | | Annual XBRL values with provenance (accession, filing URL, concept API URL) |
| POST | `/v1/ask` | yes | Run the agent; returns a `RunResult` (answer, claims, checks, evidence spans, stats) |
| POST | `/v1/ask/stream` | yes | Same, as server-sent events |
| GET | `/v1/runs/{thread_id}` | yes | Saved state of a run (e.g. `pending_review`) |
| POST | `/v1/runs/{thread_id}/resume` | yes | `{"action": "approve" \| "reject" \| "edit", "answer": "..."}` |

Search needs no LLM key:

```bash
curl -s localhost:8000/v1/search -H 'content-type: application/json' \
  -d '{"query": "Microsoft Cloud revenue growth", "tickers": ["MSFT"], "fiscal_years": [2025], "items": ["7"], "top_k": 3}'
```

Each hit carries `ticker`, `fiscal_year`, `item`, `source_url` and `char_start`/`char_end`
into `data/filings/<accession>.txt`, so a citation can be checked mechanically.

Exact reported numbers come from the filer's XBRL data (`edgarproof facts sync`, or
automatically during `edgarproof ingest`):

```bash
curl -s 'localhost:8000/v1/facts?ticker=AAPL&metric=revenue&fiscal_year=2025'
# {"ticker": "AAPL", "metric": "revenue", "facts": [{"value": 416161000000.0, "display": "$416,161 million",
#   "concept": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "fiscal_year": 2025,
#   "accession": "0000320193-25-000079", "source_url": "https://www.sec.gov/Archives/edgar/data/320193/...-index.htm", ...}]}
```

`metric` is a friendly name (`edgarproof facts metrics` lists them: revenue, net_income,
operating_income, eps_diluted, total_assets, operating_cash_flow, capital_expenditures, ...)
or any XBRL concept such as `us-gaap:MarketableSecuritiesCurrent` (`edgarproof facts concepts AAPL marketable`).
When a value is repeated in later 10-Ks, the filing that first reported it is the provenance;
restated values are not applied. Every fact's evidence text says "as first reported; later
restatements are not applied", so an answer built on it carries that caveat.

### Hot reload and rate limiting

- **Hot reload.** `edgarproof ingest` writes a new `generation` id into `index/manifest.json` after
  each persist (JSON files are replaced atomically). At most every `EDGARPROOF_API_RELOAD_INTERVAL_S`
  seconds (default 2, 0 = off) the API and the MCP server compare it with the loaded one and swap
  in a freshly loaded index; in-flight requests finish on the old one. A failed reload keeps
  serving the old index and retries. No restart is needed after ingesting filings.
- **Rate limiting.** An in-process token bucket per client IP on all `/v1` routes:
  `EDGARPROOF_API_RATE_LIMIT_PER_MINUTE` (default 120, 0 = off); exceeding it returns `429` with
  `Retry-After`. `/health` is never limited. Behind a reverse proxy every client shares the
  proxy's IP, so limit there instead (or set the limit to 0).

### Streaming (SSE)

```bash
curl -N localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question": "How did Tesla deliveries change from 2024 to 2025?"}'
```

```text
event: start      data: {"thread_id": "3f2a..."}
event: node       data: {"node": "plan", "trace": ["plan: 2 sub-queries"], "ms": 812.4}
event: node       data: {"node": "retrieve", ...}        (one per parallel sub-query)
event: node       data: {"node": "grade", ...}
event: node       data: {"node": "synthesize", ...}
event: node       data: {"node": "verify", ...}
event: interrupt  data: {"pending_review": {...}}        (only when review is needed)
event: result     data: {RunResult}
```

### Human review

With `EDGARPROOF_AGENT_REVIEW_POLICY=on_failure` (the default), a run whose claims fail
verification stops with `status: "pending_review"`. It is checkpointed in SQLite, so you can
resume it later, even after a server restart:

```bash
curl -s localhost:8000/v1/runs/3f2a.../resume -H 'content-type: application/json' -d '{"action": "approve"}'
```

### Cost and latency accounting

Every `RunResult` has `stats` with these fields:

- `latency_ms`
- `llm_calls`
- `prompt_tokens` and `completion_tokens` (as reported by the provider, or a chars/4
  estimate flagged by `tokens_estimated`)
- `cost_usd` (set `EDGARPROOF_LLM_INPUT_COST_PER_MTOK` and `EDGARPROOF_LLM_OUTPUT_COST_PER_MTOK`)
- `node_ms` per graph node

Optional Langfuse tracing: install `edgarproof[langfuse]`, then set
`EDGARPROOF_LANGFUSE_ENABLED=true` plus `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
`LANGFUSE_HOST`.

### Security notes

- The server binds to loopback by default. `edgarproof serve --host 0.0.0.0` warns when
  `EDGARPROOF_API_KEY` is unset.
- Bearer tokens are compared in constant time. `/health` is the only unauthenticated route.
- Questions are capped (`EDGARPROOF_API_MAX_QUESTION_CHARS`, default 2000), and thread ids
  must match `[A-Za-z0-9_.-]{1,64}`.
- Filter values reach the vector store only through an escaping, whitelisting SQL builder.
- Retrieved text is wrapped in `<evidence>` tags. Every prompt tells the model to treat it
  as data (prompt-injection hardening, not a guarantee).
- There is no built-in rate limiting. Put a reverse proxy in front for public deployments.

## MCP server (`edgarproof mcp`)

Uses the official `mcp` Python SDK (v2, `MCPServer`) over stdio.

| Tool | Needs LLM | Description |
| --- | :---: | --- |
| `list_sources` | | Indexed tickers and fiscal years |
| `search_filings` | | Hybrid search with optional filters; returns hits with spans |
| `financial_facts` | | Exact annual XBRL values (`ticker`, `metric`, optional `fiscal_years`) with provenance |
| `ask` | yes | Verified answer (`RunResult`) |
| `review_run` | yes | Approve, reject or edit a run paused for review |

Claude Desktop, Cursor and other MCP clients:

```json
{
  "mcpServers": {
    "edgarproof": {
      "command": "edgarproof",
      "args": ["mcp"],
      "env": { "EDGARPROOF_DATA_DIR": "/absolute/path/to/data" }
    }
  }
}
```

## Docker

```bash
cp .env.example .env   # set EDGARPROOF_SEC_USER_AGENT (and EDGARPROOF_LLM_* for ask)
docker compose run --rm edgarproof ingest AAPL MSFT --years 2
docker compose up -d   # API on http://127.0.0.1:8000
```

The image is multi-stage, built from `uv.lock`, runs as a non-root user, keeps data in the
`/data` volume and has a health check. Add Langfuse with
`docker compose build --build-arg EDGARPROOF_EXTRAS=langfuse`.
