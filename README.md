<div align="center">

# Veritas

**Auditable agentic RAG over SEC 10-K filings: every claim is verified and cites an exact character span.**

[![CI](https://github.com/OWNER/veritas/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/veritas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![mypy strict](https://img.shields.io/badge/mypy-strict-informational)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

English | [简体中文](README_zh.md)

<img src="docs/assets/search-demo.svg" alt="veritas search output: two MSFT FY2025 Item 7 passages with character-span citations" width="760">

<sub>Real output of <code>veritas search</code> on the indexed corpus: each hit cites ticker, fiscal year, Item and a character span into the saved filing.</sub>

</div>

> [!IMPORTANT]
> **Status: milestone 3 of 7 (pre-alpha).**
>
> **Built and tested:**
> - Ingestion of 57 10-Ks from 19 companies
> - Hybrid retrieval with a **measured ablation**
> - A LangGraph agent with claim verification and human review
> - An HTTP API with SSE, an MCP server and Docker packaging
>
> **Not done yet:**
> - The agent has **not been benchmarked with a real LLM**, so there are no answer-quality
>   numbers. It is tested offline with a scripted fake LLM.
> - GraphRAG is on the [roadmap](#roadmap), not in the code.

## Why Veritas?

Most RAG demos answer questions. Few can show **where each sentence came from**, or
**prove with numbers** that each component helps. Veritas is built around three commitments:

1. **Auditable.** The synthesizer must return atomic claims with evidence ids. A verifier
   checks each claim against its cited passages, and unsupported claims are dropped or sent to
   a human (`interrupt()`). Every citation is a character span into the saved filing text, so
   it can be checked mechanically.
2. **Evaluable.** A 78-question golden set with verbatim gold spans, span-based retrieval
   metrics, and a switch for every component. Each design choice gets an ablation, negative
   results included (the default reranker *hurts*; see below).
3. **Local-first and pluggable.** Ingestion, embeddings, retrieval and the vector store run on
   a laptop CPU with no API key. Any OpenAI-compatible LLM (OpenAI, DeepSeek, Qwen, vLLM,
   Ollama...) powers the agent. Use it from the CLI, a REST API, or any MCP client.

## Retrieval ablation (real numbers)

Corpus: 57 10-K filings (19 companies × 3 years, 13,462 chunks). Questions: the 66
answerable questions in [`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl), with 101
gold spans. Setup, per-type breakdown and caveats are in [`eval/results/`](eval/results/README.md).

| Mode | Recall@10 (open) | Evidence hit@10 (open) | MRR@10 (open) | Recall@10 (filtered) | MRR@10 (filtered) | ms/query (open) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.573 | 0.470 | 0.321 | 0.783 | 0.540 | 10 |
| Dense (bge-small) | 0.679 | 0.591 | 0.403 | 0.778 | 0.554 | 21 |
| **Hybrid (RRF)** | **0.740** | **0.652** | **0.457** | **0.831** | **0.616** | 18 |
| Hybrid + MiniLM rerank | 0.682 | 0.591 | 0.404 | 0.811 | 0.585 | 544 |

- **Open vs filtered.** *Open* uses no metadata filters. *Filtered* applies the gold ticker and
  fiscal-year filters, which is what a perfect planner would extract.
- **Evidence hit** counts a question only if *all* of its gold spans are in the top 10.
- **Fusion helps.** Hybrid beats either retriever alone.
- **Filters add +9 points of recall.** That is the headroom the agent's planner targets.
- **The MS MARCO reranker hurts on 10-K text,** so it is off by default.
- **Latency is CPU-only and includes query embedding.** The quality numbers are identical
  before and after the switch to LanceDB ([ADR 0002](docs/adr/0002-vector-store.md)).

## Quickstart (about 5 minutes)

```bash
git clone https://github.com/OWNER/veritas && cd veritas
uv sync                                                        # Python 3.10+, about 1 GB of wheels
export VERITAS_SEC_USER_AGENT="Your Name you@example.com"      # required by SEC fair-access policy

uv run veritas ingest AAPL --years 1      # about 20 s here: 3 SEC requests + 65 MB embedding model
uv run veritas search "What are Apple's main products?" -k 3
```

No LLM key is needed for anything above. To ask the agent, point it at any
OpenAI-compatible endpoint:

```bash
export VERITAS_LLM_BASE_URL=https://api.deepseek.com/v1 VERITAS_LLM_MODEL=deepseek-chat VERITAS_LLM_API_KEY=sk-...
uv run veritas ask "How did Apple's net sales change, and why?"
# a claim that fails verification pauses the run for review (default policy: on_failure)
uv run veritas resume <thread-id> --action approve        # or reject / edit --answer "..."
```

### Serve it

```bash
uv run veritas serve                      # REST + SSE on http://127.0.0.1:8000 (OpenAPI docs at /docs)
uv run veritas mcp                        # MCP over stdio for Claude Desktop, Cursor and other clients
docker compose up -d                      # same API in a container (see docs/api.md)
```

```bash
curl -N localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question": "How did Tesla deliveries change from 2024 to 2025?"}'
# event: node {"node": "plan", ...}  event: node {"node": "retrieve", ...} ... event: result {RunResult}
```

Every `RunResult` includes `stats`: latency, LLM calls, prompt and completion tokens, optional
USD cost and per-node timings. Langfuse tracing is optional and off by default. See
[docs/api.md](docs/api.md) for endpoints, MCP tools and security notes.

### Reproduce the evaluation

```bash
uv run veritas ingest --preset large20 --years 3          # about 30 min on CPU the first time
uv run python eval/build_golden.py                        # re-locates every gold quote
uv run veritas eval check-dataset
uv run veritas eval retrieval            # and: --filters
uv run veritas eval generation           # needs VERITAS_LLM_*
```

## Architecture

```mermaid
flowchart TD
  Q[Question] --> PL[plan: sub-queries + filters]
  PL -- Send x N --> RT[retrieve: hybrid search per sub-query]
  RT --> GR{grade: sufficient?}
  GR -- no, budget left --> RW[rewrite queries] -- Send x N --> RT
  GR -- no, budget spent --> AB[abstain]
  GR -- yes --> SY[synthesize: atomic claims with evidence ids]
  SY -- unanswerable / false premise --> AB
  SY --> VE[verify: claim-level entailment]
  VE -- all supported --> FI[finalize: answer + citations + spans]
  VE -- unsupported claims --> HR["human_review: interrupt()"]
  HR --> FI
  subgraph DP [Data plane: LlamaIndex]
    I[EDGAR -> iXBRL text -> Item splitter -> IngestionPipeline] --> V[(LanceDB vectors)]
    I --> B[(BM25)]
  end
  RT -.-> V
  RT -.-> B
  CLI[CLI] --> Q
  API[FastAPI + SSE] --> Q
  MCP[MCP server] --> Q
```

```text
src/veritas/
├─ config.py, corpus.py   # settings (VERITAS_* env) and corpus presets
├─ models.py              # OpenAI-compatible LLM, scripted FakeLLM, local/hash embeddings
├─ ingestion/             # edgar.py (fair-access client), html.py, sections.py, pipeline.py
├─ indexing/              # store.py (docstore + BM25 + manifest), vectors.py (LanceDB / simple)
├─ retrieval/             # hybrid (RRF), filters, rerank
├─ agent/                 # LangGraph graph, typed state and RunResult, prompts, structured output
├─ api/                   # FastAPI app (SSE), MCP server
├─ eval/                  # golden dataset, span metrics, retrieval and generation harness
├─ observability.py       # optional Langfuse hook
└─ cli.py                 # ingest, search, ask, resume, serve, mcp, eval ...
```

Design decisions are recorded as ADRs: [LangGraph for control, LlamaIndex for data](docs/adr/0001-langgraph-control-llamaindex-data.md)
and [the embedded LanceDB vector store](docs/adr/0002-vector-store.md).

## Design notes

- **Claims, not paragraphs.** The final answer contains only the claims the verifier accepted.
  A claim with a missing or invalid citation is rejected without spending an LLM call.
- **Spans are checked, not assumed.** Gold spans and citations both index
  `data/filings/<accession>.txt`. The dataset builder fails if any quote is missing.
- **Abstention is a feature.** 12 trap questions (companies not in the corpus, future years,
  undisclosed facts, false premises) measure whether the agent declines instead of guessing.
- **Untrusted evidence.** Retrieved text is fenced in `<evidence>` tags and declared untrusted
  in every prompt. Planner-supplied filters reach the vector store only through an escaping,
  whitelisting SQL builder. See [SECURITY.md](SECURITY.md).
- **Picking the right "Item 7".** The splitter matches line-start headings only, prefers titled
  headings over running headers, takes the last candidate after the TOC, then the longest
  subsequence in canonical order. It falls back to cover-page and whole-document sections for
  odd layouts.

## Known limitations

- **No generation-quality numbers yet.** The harness (`veritas eval generation`) is ready and
  needs an LLM key.
- **The golden set is a starter set.** It comes from a single annotator, and its evidence skews
  toward Item 1 workforce facts.
- **10-K Items only.** Banks that file the annual report as exhibit 13 are not supported yet.
- **The API server loads the index at startup.** Restart it after ingesting new filings.

## Roadmap

- [x] **M1: Ingestion and hybrid retrieval.** EDGAR, Item parsing, incremental index, RRF, rerank, citations, CLI, CI
- [x] **M2: Evaluation and agent core.** 57-filing corpus; 78-question golden set; retrieval ablation; LangGraph agent with CRAG retry, claim verification, HITL and SQLite checkpoints
- [x] **M3: Serving and operations.** LanceDB store (42x faster open), FastAPI with SSE, MCP server, run cost and latency accounting, optional Langfuse, Docker
- [ ] **M4: Generation baseline.** `veritas eval generation` with small and large LLMs (accuracy, abstention, citation hit, cost, latency); planner filter-extraction tuning; a stronger reranker
- [ ] **M5: GraphRAG.** `PropertyGraphIndex` for entities and relations, a graph retriever as an agent tool, compared against LightRAG and GraphRAG on multi-hop questions
- [ ] **M6: Larger and harder eval.** Second annotator, Item 1A/7A/8 table questions, prompt-injection test set
- [ ] **M7: Full ablation report and v0.1 release**

## Related work

[run-llama/sec-insights](https://github.com/run-llama/sec-insights) (a full-stack LlamaIndex app for
SEC filings), [microsoft/graphrag](https://github.com/microsoft/graphrag) and
[HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) are excellent and influenced this project.
Veritas has a narrower focus: per-claim verification with mechanically checkable spans,
abstention on unanswerable questions, and published ablations on a span-annotated golden set.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `make check` to get ruff, `mypy --strict` and
pytest, all offline.

## Data and disclaimer

Filings are retrieved from SEC EDGAR under its [fair-access policy](https://www.sec.gov/os/accessing-edgar-data).
Please set a real contact in `VERITAS_SEC_USER_AGENT`. Veritas is a research tool, **not investment advice**.

## License

[MIT](LICENSE)
