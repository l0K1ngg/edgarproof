<div align="center">

# Veritas

**An auditable, evaluable Agentic GraphRAG research engine for long public documents.**

Ask hard questions about SEC 10-K filings and get answers where every claim cites an exact
character span in the source, checked by a verifier before you see it.

[![CI](https://github.com/OWNER/veritas/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/veritas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

English | [简体中文](README_zh.md) *(coming soon)*

</div>

> [!IMPORTANT]
> **Project status: milestone 2 of 7 (pre-alpha).**
> - ✅ Ingestion of 57 10-Ks from 19 companies, hybrid retrieval with citations, a 78-question golden
>   set with verified evidence spans, and a measured retrieval ablation (below).
> - ✅ The LangGraph agent (plan → parallel retrieval → CRAG-style grading/rewrite → cited synthesis →
>   claim verification → human review) is implemented and **tested offline with a scripted fake LLM**.
> - ⏳ The agent has **not yet been evaluated with a real LLM**, so there are no generation-quality numbers
>   yet. GraphRAG, API, MCP server and observability are planned. See the [roadmap](#roadmap).

## Why Veritas?

Most RAG demos answer questions. Few can show **where each sentence came from**, or
**prove with numbers** that each component helps. Veritas is built around three commitments:

1. **Auditable.** Every claim cites evidence ids, every piece of evidence carries its filing, Item, URL and
   a character span into a saved, normalised copy of the filing, and a verifier node checks claim-level
   entailment before an answer is returned.
2. **Evaluable.** A golden set with verbatim gold spans, retrieval metrics and switchable components.
   Every design choice gets an ablation, negative results included.
3. **Reproducible and local-first.** Ingestion and retrieval run on a laptop CPU with no API key. Any
   OpenAI-compatible LLM (OpenAI, DeepSeek, Qwen, vLLM, Ollama...) powers the agent.

## Retrieval ablation (real numbers)

Corpus: 57 10-K filings (19 companies × 3 years, 13,462 chunks). Questions: the 66 answerable questions in
[`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl), with 101 gold spans. Full setup, per-type
breakdown and caveats are in [`eval/results/`](eval/results/README.md).

| Mode | Recall@10 (open) | Evidence hit@10 (open) | MRR@10 (open) | Recall@10 (filtered) | MRR@10 (filtered) | ms/query (open) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.573 | 0.470 | 0.321 | 0.783 | 0.540 | 10 |
| Dense (bge-small) | 0.679 | 0.591 | 0.403 | 0.778 | 0.554 | 193 |
| **Hybrid (RRF)** | **0.740** | **0.652** | **0.457** | **0.831** | **0.616** | 192 |
| Hybrid + MiniLM rerank | 0.682 | 0.591 | 0.404 | 0.811 | 0.585 | 767 |

*Open* means no metadata filters. *Filtered* applies the gold ticker and fiscal-year filters, which is what
a perfect planner would extract. *Evidence hit* requires all gold spans of a question in the top 10.
Takeaways: fusion beats either retriever alone; filters add +9 points of recall, the headroom the agent's
planner targets; and the off-the-shelf MS MARCO reranker **hurts** on 10-K text, so it stays off by default.

## What works today

| Area | Implemented |
| --- | --- |
| **EDGAR ingestion** | `veritas ingest --preset large20 --years 3` or `--tickers AAPL,MSFT`. Polite SEC fair-access client (contact User-Agent, ≤10 req/s, back-off, disk cache, paginated history). Each ticker is persisted as it finishes, so runs can be resumed |
| **10-K parsing** | iXBRL HTML to clean text; Items 1 to 16 robust to the TOC, cross-references and running headers; cover page kept; a whole-document fallback for non-standard layouts (Intel); company-declared fiscal year read from `dei:DocumentFiscalYearFocus` |
| **Incremental indexing** | One LlamaIndex document per Item with content-hash upserts, plus removal of stale sections when a re-parse drops them |
| **Hybrid retrieval** | BM25 + dense (bge-small, local ONNX), weighted RRF, optional cross-encoder, filters for ticker, year, Item and form |
| **Agent (LangGraph 1.3)** | Planner → parallel `Send` retrieval → CRAG-style grader with query rewrite and retry budget → synthesis as atomic cited claims → claim-level verifier (an invalid citation fails without an LLM call) → `interrupt()` human review (approve, reject or edit) → abstention when evidence is insufficient. SQLite checkpointer, so a paused run can be resumed from another process |
| **Evaluation** | Golden set (single-hop, multi-hop, comparison, unanswerable) built from verbatim quotes; `veritas eval check-dataset`; `veritas eval retrieval` (Recall, Hit, Evidence-hit, MRR, nDCG @k); `veritas eval generation` (LLM judge, abstention, citation hit, claim support, latency) |
| **Engineering** | src layout, `mypy --strict`, ruff, 70 offline tests (network blocked; fake LLM and hash embeddings), CI on Python 3.10 to 3.13, pre-commit |

## Quickstart

```bash
git clone https://github.com/OWNER/veritas && cd veritas
uv sync                                   # Python 3.10+
export VERITAS_SEC_USER_AGENT="Your Name you@example.com"   # required by SEC

uv run veritas ingest AAPL MSFT --years 2                    # or: --preset large20 --years 3
uv run veritas search "How much did cloud revenue grow and why?" -t MSFT -i 7 -k 3
```

Ask the agent. This needs any OpenAI-compatible endpoint:

```bash
export VERITAS_LLM_BASE_URL=https://api.deepseek.com/v1 VERITAS_LLM_MODEL=deepseek-chat VERITAS_LLM_API_KEY=sk-...
uv run veritas ask "How did Tesla's deliveries change from 2024 to 2025?"
# claims that fail verification pause the run for review (default --review on_failure):
uv run veritas resume <thread-id> --action approve        # or reject / edit --answer "..."
```

Reproduce the evaluation:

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
  subgraph LlamaIndex
    I[EDGAR -> iXBRL text -> Item splitter -> IngestionPipeline] --> V[(vectors)]
    I --> B[(BM25)]
  end
  RT -.-> V
  RT -.-> B
```

```text
src/veritas/
├─ config.py, corpus.py   # settings (VERITAS_* env) and corpus presets
├─ models.py              # OpenAI-compatible LLM, scripted FakeLLM, local/hash embeddings
├─ ingestion/             # edgar.py, html.py, sections.py, pipeline.py
├─ indexing/store.py      # docstore + vector store + BM25 + manifest
├─ retrieval/             # hybrid (RRF), filters, rerank, fusion
├─ agent/                 # LangGraph: state, prompts, graph, structured output, SQLite checkpoints
├─ eval/                  # golden dataset, span metrics, retrieval and generation harness
└─ cli.py                 # ingest, search, ask, resume, eval ...
eval/
├─ golden_source.py       # human-written questions + verbatim quotes
├─ build_golden.py        # locates quotes -> datasets/golden.jsonl with char spans
└─ results/               # ablation JSON + markdown
```

## Design notes

- **Claims, not paragraphs.** The synthesizer must return atomic claims, each with evidence ids. The final
  answer is composed only of claims the verifier accepted, so unsupported sentences cannot slip through.
- **Spans are checked, not assumed.** Gold spans and citations both index
  `data/filings/<accession>.txt`; the dataset builder fails if any quote is missing.
- **Abstention is a feature.** 12 trap questions (companies not in the corpus, future years, undisclosed
  facts, false premises) measure whether the agent declines instead of guessing.
- **Untrusted evidence.** Retrieved text is fenced in `<evidence>` tags and every prompt says to treat it
  as data, a first step toward prompt-injection tests.
- **Picking the right "Item 7".** Line-start headings only, titled headings preferred over running
  headers, last candidate after the TOC, then the longest subsequence in canonical order.

## Known limitations

- `SimpleVectorStore` persists to JSON: the full corpus index is about 300 MB and takes seconds to load.
  Qdrant or LanceDB is planned.
- The golden set is a starter set from a single annotator, and its evidence skews toward Item 1 workforce
  facts.
- Only 10-K Items are parsed. Banks that file the annual report as exhibit 13 are not supported yet.

## Roadmap

- [x] **M1: Ingestion and hybrid retrieval.** EDGAR, Item parsing, incremental index, RRF, rerank, citations, CLI, CI
- [x] **M2: Evaluation and agent core.** 57-filing corpus; 78-question golden set; retrieval ablation; LangGraph agent with CRAG retry, claim verification, HITL and SQLite checkpoints
- [ ] **M3: Generation baseline.** Run `veritas eval generation` with real LLMs (small and large) and report accuracy, abstention, citation hit, cost and latency; tune the planner's filter extraction; a stronger reranker
- [ ] **M4: GraphRAG.** `PropertyGraphIndex` for entities and relations, a graph retriever as an agent tool, compared against LightRAG and GraphRAG on multi-hop questions
- [ ] **M5: Serving.** FastAPI (SSE, resume) and an MCP server (`ask`, `search`, `list_sources`), Docker Compose, a Qdrant backend
- [ ] **M6: Observability and cost.** Langfuse/OTel traces, per-node tokens and cost, budgets
- [ ] **M7: Full ablation report and v0.1 release**

## Development

```bash
make install    # uv sync + pre-commit hooks
make check      # ruff format --check, ruff check, mypy --strict, pytest (all offline)
```

## Data and disclaimer

Filings are retrieved from SEC EDGAR under its [fair-access policy](https://www.sec.gov/os/accessing-edgar-data).
Please set a real contact in `VERITAS_SEC_USER_AGENT`. Veritas is a research tool, **not investment advice**.

## License

[MIT](LICENSE)
