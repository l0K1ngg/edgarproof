<div align="center">

# Veritas

**An auditable, evaluable Agentic GraphRAG research engine for long public documents.**

Ask hard questions about SEC 10-K filings and get answers where every claim points to an exact character span in the source.

[![CI](https://github.com/OWNER/veritas/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/veritas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

English | [简体中文](README_zh.md) *(coming soon)*

</div>

> [!IMPORTANT]
> **Project status: milestone 1 of 7 (pre-alpha).** Ingestion and hybrid retrieval with
> citations work end to end today. The LangGraph agent, evaluation suite, GraphRAG,
> API and MCP server are **planned, not built yet**. See the [roadmap](#roadmap). Nothing below
> claims results that have not been measured.

## Why Veritas?

Most RAG demos answer questions. Few can show **where each sentence came from**, or
**prove with numbers** that each component helps. Veritas is built around three commitments:

1. **Auditable.** Every retrieved chunk carries its filing, Item, source URL and a character
   span into a saved, normalised copy of the filing, and the test suite checks that the spans match.
2. **Evaluable.** Every component (hybrid search, reranking, graph retrieval, self-correction,
   claim verification) will be switchable and measured against a golden question set with ablations.
3. **Reproducible and local-first.** Runs on a laptop CPU with no API key for ingestion and search.
   Any OpenAI-compatible LLM (OpenAI, DeepSeek, Qwen, vLLM, Ollama...) plugs in for the agent.

The default corpus is **SEC EDGAR 10-K filings**: long, public, high-stakes, and full of
multi-hop and numeric questions. arXiv papers are planned as a second corpus.

## What works today (milestone 1)

| Area | Implemented |
| --- | --- |
| **EDGAR ingestion** | Ticker to CIK lookup, latest 10-K discovery, polite fetching per the SEC fair-access policy (contact User-Agent, at most 10 requests/s with a default of 5, back-off on 429/5xx, on-disk cache) |
| **10-K parsing** | iXBRL HTML to clean text (hidden XBRL, running headers and page footers removed); split into Items 1 through 16 while skipping the table of contents, cross-references and running headers |
| **Incremental indexing** | LlamaIndex `IngestionPipeline` with docstore upserts. Each Item is a document with a content hash, so a re-run only re-embeds what changed |
| **Hybrid retrieval** | BM25 (`bm25s`) and dense retrieval (`bge-small-en-v1.5`, local ONNX) fused with weighted Reciprocal Rank Fusion. Optional cross-encoder rerank (ONNX, no PyTorch) |
| **Filters** | ticker, fiscal year, Item, form; applied inside both retrievers, before fusion |
| **Citations** | `[MSFT 10-K FY2026 Item 7, chars 158417-160632]` plus the source URL |
| **CLI** | `veritas ingest`, `ingest-file`, `search`, `stats`, `config` |
| **Engineering** | src layout, `mypy --strict`, ruff, 45 offline tests (90% coverage), CI on Python 3.10 to 3.13, pre-commit |

## Quickstart

```bash
git clone https://github.com/OWNER/veritas && cd veritas
uv sync                                   # Python 3.10+
export VERITAS_SEC_USER_AGENT="Your Name you@example.com"   # required by SEC

uv run veritas ingest AAPL MSFT           # latest 10-K of each (about 20 s on a laptop CPU)
uv run veritas search "How much did cloud revenue grow and why?" -t MSFT -i 7 -k 3 --rerank
```

Real output (abridged):

```text
╭─ #1 [MSFT 10-K FY2026 Item 7, chars 158417-160632]  Management's Discussion ─╮
│ • Server products and cloud services revenue increased $31.0 billion or 31%  │
│ driven by Azure and other cloud services. Azure and other cloud services     │
│ revenue grew 41% driven by demand for services across the platform ...       │
╰─ vec#1 bm25#5 rerank=4.310 | https://www.sec.gov/Archives/edgar/data/789019/─╯
```

Run it again and nothing is re-downloaded or re-embedded:

```text
SEC network requests: 0
│ sections new/changed │ 0   │
│ chunks (re)indexed   │ 0   │
```

Other useful commands: `veritas search ... --json` (machine-readable hits with spans and per-retriever
ranks), `--mode bm25|vector|hybrid` (for ablations), `veritas ingest-file my_10k.htm --ticker X --fiscal-year 2025`
(offline), and `veritas stats`.

## Architecture

Target architecture. **Bold** boxes exist today; the rest is on the roadmap.

```mermaid
flowchart LR
  subgraph Ingestion["LlamaIndex ingestion (built)"]
    E["**EDGAR client**<br/>rate limit + cache"] --> H["**iXBRL to text**"] --> S["**10-K Item splitter**"]
    S --> P["**IngestionPipeline**<br/>hash upserts"]
  end
  P --> V[("**Vector store**")]
  P --> B[("**BM25**")]
  P -.-> G[("PropertyGraphIndex")]
  subgraph Retrieval["Retrieval (built)"]
    V --> F["**Weighted RRF**"]
    B --> F
    F --> R["**Cross-encoder rerank**"] --> C["**Citations + spans**"]
  end
  subgraph Agent["LangGraph agent (next)"]
    PL[Planner] --> RT[Parallel retrieval] --> GR[CRAG grader] --> SY[Synthesizer] --> VE[Claim verifier] --> HI[HITL interrupt]
    GR -- retry --> PL
  end
  C -.-> RT
  G -.-> RT
  HI -.-> API[FastAPI + MCP server]
```

Repository layout:

```text
src/veritas/
├─ config.py            # pydantic-settings, every knob via VERITAS_* env vars
├─ models.py            # OpenAI-compatible LLM, FakeLLM, local/hash embeddings
├─ ingestion/           # edgar.py, html.py, sections.py, pipeline.py
├─ indexing/store.py    # docstore + vector store + BM25 + manifest (embedding guard)
├─ retrieval/           # hybrid.py (RRF), filters.py, rerank.py, fusion.py
├─ services.py          # wiring shared by the CLI and (later) the API and agent
└─ cli.py               # typer CLI
tests/                  # offline: fixture 10-K, mocked HTTP, no network allowed
```

## Design notes

- **Why split 10-Ks by Item?** Items are how analysts think ("risk factors", "MD&A"). Item-level
  documents make metadata filtering precise and make incremental updates cheap.
- **Picking the right "Item 7".** A heading appears in the TOC, in the body, in cross-references and
  sometimes as a running page header. Veritas accepts only line-start headings, prefers titled
  headings over bare running headers, takes the last candidate (the body follows the TOC), and then
  keeps the longest subsequence in canonical Item order.
- **Stable spans.** Spans index the normalised text saved under `data/filings/<accession>.txt`.
  Any citation can be checked with `text[start:end]`.
- **Embedding guard.** The index manifest records the embedding model. Querying with a different
  model fails loudly instead of returning silently wrong results.
- **Local first.** `SimpleVectorStore` keeps milestone 1 free of external services. The `IndexStore`
  boundary is where Qdrant or pgvector plug in.

## Roadmap

- [x] **M1: Ingestion and hybrid retrieval.** EDGAR, Item parsing, incremental index, BM25 + dense + RRF, rerank, citations, CLI, CI
- [ ] **M2: Evaluation first.** A golden set of at least 100 questions (multi-hop, numeric/table, unanswerable), retrieval metrics (Recall@k, MRR, nDCG), a baseline report
- [ ] **M3: LangGraph agent.** Planner, parallel `Send` retrieval, CRAG-style grading and retry, synthesis with citations, claim-level verification, HITL `interrupt`, SQLite/Postgres checkpointer
- [ ] **M4: GraphRAG.** LlamaIndex `PropertyGraphIndex` for entities and relations, a graph retriever as an agent tool, compared against LightRAG and GraphRAG
- [ ] **M5: Serving.** FastAPI (SSE streaming, resume after HITL) and an MCP server (`ask`, `search`, `list_sources`), Docker Compose
- [ ] **M6: Observability and cost.** Langfuse/OTel traces, per-node tokens, latency and cost, budgets
- [ ] **M7: Ablation report.** Every component's measured contribution, including negative results

## Development

```bash
make install    # uv sync + pre-commit hooks
make check      # ruff format --check, ruff check, mypy --strict, pytest (all offline)
make cov        # coverage report
```

Tests never touch the network: the socket layer is blocked, EDGAR is mocked with
`httpx.MockTransport`, and embeddings use a deterministic hashing model.

## Data and disclaimer

Filings are retrieved from SEC EDGAR under its [fair-access policy](https://www.sec.gov/os/accessing-edgar-data).
Please set a real contact in `VERITAS_SEC_USER_AGENT`. Veritas is a research tool, **not investment advice**.

## License

[MIT](LICENSE)
