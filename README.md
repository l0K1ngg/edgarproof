<div align="center">

# EdgarProof

**Auditable agentic RAG over SEC 10-K filings — every claim is verified and cites an exact character span.**

Ask a question about a 10-K and get an answer whose claims are checked against the filing, with numbers pulled directly from the filer's XBRL data — or an abstention when the filings do not support one. Ingestion and retrieval run locally on CPU; the agent works with any OpenAI-compatible LLM, including local models.

[![CI](https://github.com/l0K1ngg/edgarproof/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/l0K1ngg/edgarproof/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/l0K1ngg/edgarproof)](https://github.com/l0K1ngg/edgarproof/releases)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![mypy strict](https://img.shields.io/badge/mypy-strict-informational)

**English** · [简体中文](README_zh.md)

[Quickstart](#quickstart) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [API & MCP](#serve-it-rest-sse--mcp) · [Roadmap](#roadmap)

- MCP server listing: [Glama](https://glama.ai/mcp/servers/l0K1ngg/edgarproof)

<br>

<img src="docs/demo.gif" alt="edgarproof ask: a text question answered with character-span citations, then a false-premise question that the agent declines" width="780">

<sub>Real run with a local 4B model on CPU (playback sped up): a cited answer with exact character spans, followed by an abstention on a false-premise question.</sub>

</div>

<br>

> [!NOTE]
> **v0.1.0 Headline Baseline (Local Qwen3-4B Q4_K_M on CPU):**
> - **Main sample (v7, 50 questions):** **45/50 (90%)** by per-question audit *(local judge: 44/50, strict re-judge: 44/50)*
> - **Hard set (hard_v4, 28 questions):** **23/28 (82%)** by per-question audit *(local judge: 21/28, strict re-judge: 21/28)*
> - **Honest disclosure:** All per-question audits were performed by an AI agent (not a human), and the 28-question hard set was written by an AI agent. No frontier-model numbers have been measured yet; unit tests use a scripted fake LLM. GraphRAG is on the [roadmap](#roadmap), not yet in code. See [Benchmarks](#benchmarks).

---

## Why EdgarProof?

Most RAG demos answer questions. Few can show **where each sentence came from**, or **prove with numbers** that each component helps. EdgarProof is built around four commitments:

1. **Auditable by construction.** The synthesizer returns atomic claims with evidence IDs. A verifier checks each claim against its cited passages, dropping unsupported claims or pausing for a human (`interrupt()`). Every citation is a character span into the saved filing text and is checked mechanically.
2. **Evaluable with real ablations.** A 126-question golden set with verbatim gold spans (including 28 numeric questions backed by XBRL), span-based retrieval metrics, and toggles for every component — negative results included (markdown tables *hurt*; the reranker helps numbers but hurts comparisons).
3. **Exact numbers, not guessed ones.** Numeric questions ("What was revenue in 2025?") are routed by the planner to an XBRL facts tool over the filer's own SEC `companyfacts` data, returning the reported value with accession number and filing URL. Prose questions go to hybrid search over Item-labelled text.
4. **Local-first and pluggable.** Ingestion, embeddings, hybrid retrieval, and the vector store run on a laptop CPU with no API key. Any OpenAI-compatible endpoint (OpenAI, DeepSeek, Qwen, vLLM, Ollama, `llama-server`) powers the agent via CLI, REST + SSE, or MCP.

## How It Compares

Real answers — including a failure — are in [docs/examples.md](docs/examples.md). The comparison below characterizes the typical single-retriever "chat with SEC filings" demo pattern, not any specific project.

| Capability | Typical filings-chat demo | EdgarProof |
| --- | --- | --- |
| **Citations** | Document or page level | Exact character span into the saved filing, checked mechanically |
| **Unsupported claims** | Prompt says "only use the context" | Claim-level verifier drops unsupported claims or pauses for human review |
| **Financial numbers** | Read off text chunks *(text-only recall: 0.46)* | XBRL facts tool with accession & URL *(9/9 vs 6/9 on local 4B)* |
| **Unanswerable / traps** | Rarely tested | 12 trap questions; 8/8 correctly abstained in the local-model baseline |
| **Ablation evidence** | None | 126-question golden set + retrieval & facts-tool ablations (negative results included) |
| **Runtime & cost** | Usually requires a paid API | Ingestion, retrieval, and a 4B local LLM run on CPU; any OpenAI-compatible API works |
| **Interfaces** | Notebook or single UI | CLI, FastAPI + SSE, MCP server, Docker |

---

## Quickstart

### 1. Ingest & search locally (no LLM key needed)

```bash
git clone https://github.com/l0K1ngg/edgarproof && cd edgarproof
uv sync                                                       # lean core, Python 3.10+ (add --all-extras for API, MCP, LanceDB)
export EDGARPROOF_SEC_USER_AGENT="<your name> <your email>"   # required by the SEC; no default

uv run edgarproof ingest AAPL --years 1                       # ~20 s: 3 SEC requests + 65 MB local embedding model
uv run edgarproof search "What are Apple's main products?" -k 3
uv run edgarproof facts get AAPL revenue -y 2025              # exact XBRL value + accession + filing URL
```

### 2. Ask the agent (any OpenAI-compatible LLM)

```bash
export EDGARPROOF_LLM_BASE_URL=https://api.deepseek.com/v1
export EDGARPROOF_LLM_MODEL=deepseek-chat
export EDGARPROOF_LLM_API_KEY=sk-...

uv run edgarproof ask "How did Apple's net sales change, and why?"
# If a claim fails verification, the run pauses for human review (default policy: on_failure)
uv run edgarproof resume <thread-id> --action approve         # or reject / edit --answer "..."
```

<details>
<summary><strong>Install options &amp; clean venv sizes</strong></summary>

| Install | What you get | Clean venv size |
| --- | --- | ---: |
| `pip install edgarproof` | CLI, ingestion, hybrid search, XBRL facts, agent, evals (JSON vector store) | 368 MB |
| `pip install 'edgarproof[serve]'` | + FastAPI/SSE server and MCP server | |
| `pip install 'edgarproof[lancedb]'` | + embedded LanceDB vector store (42x faster index open) | |
| `pip install 'edgarproof[all]'` | Everything above | 778 MB |

Most of the core is the ONNX embedding stack (`fastembed`, `onnxruntime`) and `llama-index-core`; there is no `torch`. The reranker uses the same `fastembed` runtime. *(Not yet published to PyPI; from a clone use `uv sync --extra serve`, etc.)*

</details>

<details>
<summary><strong>Reproduce the full 60-filing corpus &amp; evaluation</strong></summary>

```bash
uv run edgarproof ingest --preset large20 --years 3          # ~30 min on CPU the first time
uv run python eval/build_golden.py                           # re-locates every verbatim gold quote
uv run edgarproof eval check-dataset
uv run edgarproof eval retrieval                             # and: --filters
EDGARPROOF_TABLE_MODE=markdown EDGARPROOF_DATA_DIR=data_md uv run edgarproof ingest --preset large20 --years 3 --no-facts  # table ablation
uv run edgarproof eval generation                            # needs EDGARPROOF_LLM_*
```

</details>

---

## Architecture

```mermaid
flowchart TD
  Q[Question] --> PL[plan: sub-queries + filters]
  PL -- Send x N --> RT[retrieve: per sub-query, tool = text or facts]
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
    X[EDGAR companyfacts XBRL] --> F[(facts SQLite)]
  end
  RT -.-> V
  RT -.-> B
  RT -.-> F
  CLI[CLI] --> Q
  API[FastAPI + SSE] --> Q
  MCP[MCP server] --> Q
```

Design decisions are recorded as ADRs: [LangGraph for control, LlamaIndex for data](docs/adr/0001-langgraph-control-llamaindex-data.md) and [the embedded LanceDB vector store](docs/adr/0002-vector-store.md).

<details>
<summary><strong>Repository layout (<code>src/edgarproof/</code>)</strong></summary>

```text
src/edgarproof/
├─ config.py, corpus.py   # settings (EDGARPROOF_* env) and corpus presets
├─ facts.py               # XBRL companyfacts -> SQLite, metric aliases, provenance
├─ models.py              # OpenAI-compatible LLM, scripted FakeLLM, local/hash embeddings
├─ ingestion/             # edgar.py (fair-access client), html.py, sections.py, pipeline.py
├─ indexing/              # store.py (docstore + BM25 + manifest), vectors.py, lance.py (LanceDB / simple)
├─ retrieval/             # hybrid (RRF), filters, rerank
├─ agent/                 # LangGraph graph, typed state and RunResult, prompts, structured output
├─ api/                   # FastAPI app (SSE), MCP server, hot-reload holder, rate limiter
├─ eval/                  # golden dataset, span metrics, retrieval and generation harness
├─ observability.py       # optional Langfuse hook
└─ cli.py                 # ingest, search, ask, resume, serve, mcp, eval ...
```

</details>

---

## Benchmarks

### Retrieval Ablation (Real Numbers)

Corpus: **60 10-K filings** (20 companies × 3 years, 13,482 chunks). Questions: the 114 answerable questions in [`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl), with 149 verbatim gold spans across Items 1, 1A, 7, and 8. Full setup and per-type tables are in [`eval/results/README.md`](eval/results/README.md).

| Mode | Recall@10 (open) | Evidence hit@10 (open) | MRR@10 (open) | Recall@10 (filtered) | Value hit@5 (numeric, open / filtered) | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.560 | 0.509 | 0.351 | 0.743 | 0.429 / 0.571 | 7 |
| Dense (bge-small) | 0.582 | 0.535 | 0.362 | 0.735 | 0.357 / 0.536 | 22 |
| **Hybrid (RRF, default)** | **0.705** | **0.649** | **0.442** | **0.806** | 0.607 / 0.821 | 20 |
| Hybrid + MiniLM rerank | 0.715 | 0.667 | 0.464 | 0.833 | 0.750 / 0.964 | 577 |

- **Fusion helps:** Hybrid RRF beats either retriever alone across every metric (+12–14 pts Recall@10 open).
- **Reranker is type-dependent:** It lifts numeric value hit@5 (0.82 → 0.96 filtered) but *hurts* comparisons (Recall@10 0.62 → 0.55 filtered) and adds ~530 ms, so it stays off by default; numeric queries route to the XBRL facts tool instead.
- **Numbers are hard for text search:** Numeric text Recall@10 is 0.46 open, motivating the XBRL facts tool.
- **Markdown tables hurt:** Rendering 10-K tables as markdown lowered hybrid Recall@10 from 0.677 to 0.624 (paired, 112 questions on the earlier golden set), so flat rows remain the default.
- **Note on golden set edit:** Duplicate occurrences of a gold quote in the same filing now count as alternatives, fragment spans were extended to full sentences, and 12 questions now name their fiscal year (lifting hybrid open Recall@10 from 0.648 → 0.705).

### Generation Results: Local Small Model (Baseline)

<a id="generation-results-local-small-model-baseline"></a>

End-to-end agent results on a small local model on CPU (**Qwen3-4B-Instruct-2507 Q4_K_M** via `llama-server`, 8 vCPU, 15 GB RAM, no GPU) — **not a frontier model**. Treat these numbers as a floor.

- **Main sample (50 questions):** deterministic stratified sample from the 126-question golden set (17 single-hop, 8 multi-hop, 8 comparison, 9 numeric, 8 unanswerable) via `edgarproof eval generation --sample 40`.
- **Hard set (28 questions):** [`eval/datasets/golden_hard.jsonl`](eval/datasets/golden_hard.jsonl) (12 multi-hop, 13 comparison, 3 unanswerable), written and checked by an AI agent.
- **Headline policy:** Headline numbers are **per-question audits** against the gold answer and filing text (**performed by an AI agent, not a human**). Both the local 4B judge and the strict re-judge (strict rubric + deterministic gold-figure check) are shown alongside.

#### Main Sample Summary (out of 50)

| Metric | v1 | v2 | v3 | v4 | v5 | **v7 (current)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Per-question audit (headline)** | **32 (64%)** | **40 (80%)** | **42 (84%)** | **39 (78%)** | **44 (88%)** | **45 (90%)** |
| Local 4B judge | 34 (68%) | 43 (86%) | 41 (82%) | 40 (80%) | 42 (84%) | 44 (88%) |
| Strict re-judge | 33 (66%) | 38 (76%) | 41 (82%) | not run | 42 (84%) | 44 (88%) |

#### Hard Set Summary (out of 28)

| Metric | hard_v1 | hard_v2 | hard_v3 | **hard_v4 (current)** |
| --- | ---: | ---: | ---: | ---: |
| **Per-question audit (headline)** | **20 (71%)** | **23 (82%)** | **22 (79%)** | **23 (82%)** |
| Local 4B judge | 18 (64%) | 21 (75%) | 20 (71%) | 21 (75%) |
| Strict re-judge | 18 (64%) | not run | not run | 21 (75%) |

#### Facts-Tool Ablation (9 Numeric Questions, Local 4B)

| Configuration | Correct | Value match | Abstained | Mean latency | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| **With XBRL facts tool (default)** | **9/9** | **9/9** | **0** | **24 s** | **1,977** |
| Text retrieval only (`--no-facts`) | 6/9 | 6/9 | 2 | 101 s | 8,600 |

With the XBRL facts tool, every numeric answer matched the reported XBRL figure in roughly a quarter of the latency and a fifth of the tokens.

<details>
<summary><strong>Per-type audited breakdown (v1 → v7 and hard_v4)</strong></summary>

**Main sample (50 questions, audited; original judge in brackets):**

| Type | n | v1 | v2 | v3 | v4 | v5 | **v7** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single_hop | 17 | 11 (11) | 15 (14) | 15 (14) | 14 (14) | 16 (14) | **15 (15)** |
| multi_hop | 8 | 2 (4) | 5 (7) | 7 (7) | 6 (7) | 6 (6) | **8 (8)** |
| comparison | 8 | 2 (2) | 3 (5) | 3 (3) | 3 (3) | 5 (5) | **5 (4)** |
| numeric | 9 | 9 (9) | 9 (9) | 9 (9) | 9 (9) | 9 (9) | **9 (9)** |
| unanswerable | 8 | 8 (8) | 8 (8) | 8 (8) | 7 (7) | 8 (8) | **8 (8)** |
| **all** | **50** | **32 (34)** | **40 (43)** | **42 (41)** | **39 (40)** | **44 (42)** | **45 (44)** |

**Hard set `hard_v4` (28 questions, audited):** multi-hop **9/12**, comparison **12/13**, unanswerable **2/3** (total **23/28**; local judge and strict re-judge both **21/28**, marking `hm11` and `hm12` wrong while the audit counts them correct).

</details>

<details>
<summary><strong>Full run history, audit trails &amp; regression notes (v1–v7, hard_v1–v4)</strong></summary>

- **v1 baseline** ([`generation_local.json`](eval/results/generation_local.json), [`generation_local_nofacts_numeric.json`](eval/results/generation_local_nofacts_numeric.json)): 32/50 audited (34/50 original judge after offline rescoring for the answerable-abstention rule; 33/50 strict re-judge). 8/8 unanswerable abstained, 16/42 false abstentions, citation hit 0.79, claim support 93%, 122 s mean latency, 4.1 LLM calls, ~9,055 tokens/question.
- **v2** ([`generation_local_v2_audit.jsonl`](eval/results/generation_local_v2_audit.jsonl)): 40/50 audited, 43/50 original judge (lenient judge over-scored 5 incomplete answers), 38/50 strict re-judge. False abstentions dropped from 16/42 to 4/42; citation hit rose to 0.90. Revealed segment-routing regression `s17` (fixed before v3).
- **v3** ([`generation_local_v3_audit.jsonl`](eval/results/generation_local_v3_audit.jsonl)): 42/50 audited, 41/50 judge & strict re-judge. Ran on the edited golden set with segment routing fixed (`s17` recovered; 2/42 false abstentions; citation hit 0.96).
- **v4** ([`generation_local_v4_audit.jsonl`](eval/results/generation_local_v4_audit.jsonl)): 39/50 audited (40/50 judge) on `b2568ac` — regressed vs v3 due to calculator ratio/sign bugs and partial-answer retries.
- **v5** ([`generation_local_v5_audit.jsonl`](eval/results/generation_local_v5_audit.jsonl), [`generation_local_v5_strict.json`](eval/results/generation_local_v5_strict.json)): 44/50 audited (42/50 judge & strict re-judge) on `efc0ebd` after fixing ratio operand scoping, partial-answer retry guards, count-question abstention, chronological change signs, deterministic completeness checks, and draft reconciliation. Note: the enumeration check for "which categories/lines grew" is narrow (only 1 hard-set question matches it).
- **v7 (current)** ([`generation_local_v7_audit.jsonl`](eval/results/generation_local_v7_audit.jsonl)): **45/50 audited** (44/50 judge & strict re-judge) on `2f49d1d` — adds abstention when a comparison names an out-of-corpus company, a 2,048-token per-call cap, and `--resume` retry of error rows. Compared with v5: `m10`, `m11`, `c14` fixed; `s32` and `c18` regressed. Remaining 5 errors: `s32`, `c04`, `c16`, `c18`, `n03`.
- **Hard set (`hard_v1` → `hard_v4`)** ([`generation_local_hard_audit.jsonl`](eval/results/generation_local_hard_audit.jsonl), [`generation_local_hard_v4_audit.jsonl`](eval/results/generation_local_hard_v4_audit.jsonl)): 20/28 → 23/28 → 22/28 → **23/28** (`hard_v4` on `92cae4f`). Remaining errors in `hard_v4`: `hu01` (answered with Chevron only on an Exxon comparison; the out-of-corpus comparison guard was added after `hard_v4` in `b149e17`), `hm04`, `hm08`, `hm10`, `hc13`.

</details>

<details>
<summary><strong>Additional terminal demos (search SVG &amp; XBRL + text ask GIF)</strong></summary>

Recorded with the same local model ([asciicast](docs/assets/ask.cast)):

<img src="docs/assets/search-demo.svg" alt="edgarproof search output: two MSFT FY2025 Item 7 passages with character-span citations" width="760">

<sub><code>edgarproof search</code> output: each hit cites ticker, fiscal year, Item, and an exact character span into the saved filing.</sub>

<br>

<img src="docs/assets/ask.gif" alt="edgarproof ask: a numeric question answered from XBRL facts, then a text question answered with span citations" width="760">

</details>

---

## Serve It (REST, SSE & MCP)

```bash
uv run edgarproof serve                      # REST + SSE on http://127.0.0.1:8000 (OpenAPI at /docs), needs [serve]
uv run edgarproof mcp                        # MCP over stdio for Claude Desktop, Cursor, and other MCP clients
docker compose up -d                         # containerized API (see docs/api.md)
```

```bash
curl -N localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question": "How did Tesla deliveries change from 2024 to 2025?"}'
# event: node {"node": "plan", ...}  event: node {"node": "retrieve", ...} ... event: result {RunResult}
```

- **Hot reload & rate limiting:** Picks up re-ingested filings without restarting (via the index manifest) and rate-limits `/v1` routes per client IP.
- **XBRL endpoints:** `GET /v1/facts` and the MCP tool `financial_facts` expose structured XBRL facts with accession provenance.
- **Observability:** Every `RunResult` includes `stats` (latency, LLM calls, prompt/completion tokens, optional USD cost, per-node timings). Optional Langfuse tracing is off by default. See [docs/api.md](docs/api.md).

---

## Design Notes

- **Claims, not paragraphs.** The final answer contains only verifier-accepted claims. Any claim with a missing or invalid citation is rejected without spending an LLM call.
- **Spans are checked, not assumed.** Gold spans and citations both index `data/filings/<accession>.txt`. The dataset builder fails if any quote is missing.
- **Abstention is a feature.** 12 trap questions (out-of-corpus companies, future years, undisclosed facts, false premises) test whether the agent declines instead of fabricating.
- **Untrusted evidence.** Retrieved text is fenced in `<evidence>` tags and declared untrusted in every prompt. Planner-supplied filters reach LanceDB only through an escaping, whitelisting SQL builder. See [SECURITY.md](SECURITY.md).
- **Picking the right "Item 7".** The section splitter matches line-start headings only, prefers titled headings over running headers, takes the last candidate after the TOC, then the longest subsequence in canonical order, with fallbacks for unusual layouts.

## Known Limitations

- **Small local model baseline only.** Generation numbers come from Qwen3-4B on CPU across 50 sampled questions (plus a 28-question AI-authored hard set) with AI-agent per-question audits; frontier-model and human-audited benchmarks are still to do.
- **Single annotator.** Prose questions come from one annotator and the 28 numeric questions are script-templated (XBRL-exact values and verified spans); no inter-annotator agreement yet.
- **Unusual section layouts.** PepsiCo prints financial statements inside Item 7 and Intel uses a cross-reference layout. The parser now labels both as Item 8, but indexes built earlier need `edgarproof ingest PEP INTC --years 3 --no-facts` to refresh labels.
- **First-reported XBRL values.** Each XBRL fact comes from that fiscal year's own 10-K. Subsequent restatements in later filings are not substituted; the evidence text explicitly notes this.
- **10-K Items only.** Banks that file their annual report as Exhibit 13 are not yet supported.
- **Single-process serving.** In-process rate limiting sees the proxy IP behind a reverse proxy; configure rate limiting at the proxy layer for multi-worker deployments.

## Roadmap

- [x] **M1: Ingestion & hybrid retrieval.** EDGAR fair-access client, Item splitter, incremental index, RRF, reranker, span citations, CLI, CI
- [x] **M2: Evaluation & agent core.** 60-filing corpus, 78-question golden set, retrieval ablation, LangGraph agent with CRAG retry, claim verifier, human review, SQLite checkpoints
- [x] **M3: Serving & operations.** Embedded LanceDB (42x faster open), FastAPI + SSE, MCP server, cost/latency stats, optional Langfuse, Docker
- [x] **M4: Exact numbers & harder eval.** XBRL facts tool + planner routing, 126-question golden set (Items 1A/7/8 + numeric), table ablation, Item 8 F-page labelling, hot reload, rate limiting, lean core + extras
- [ ] **M4.5: Multi-model generation baseline.** Run `edgarproof eval generation` across small and frontier LLMs with facts tool on vs off; planner filter-extraction tuning
- [ ] **M5: GraphRAG.** `PropertyGraphIndex` entity-relation graph as an agent tool, benchmarked against LightRAG and GraphRAG on multi-hop questions
- [ ] **M6: Larger & harder eval.** Second annotator, Item 7A & multi-year numeric questions, restatements, prompt-injection test suite
- [x] **M7: v0.1.0 release** (2026-12-18). Full multi-model ablation report still to do.

## Related Work

[run-llama/sec-insights](https://github.com/run-llama/sec-insights) (a full-stack LlamaIndex app for SEC filings), [microsoft/graphrag](https://github.com/microsoft/graphrag), and [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) influenced this project. EdgarProof takes a narrower focus: per-claim verification with mechanically checkable character spans, abstention on unanswerable questions, and published ablations on a span-annotated golden set.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `make check` to run ruff, `mypy --strict`, and pytest completely offline.

## Data & Disclaimer

Filings are fetched from SEC EDGAR under its [fair-access policy](https://www.sec.gov/os/accessing-edgar-data). Set a real contact in `EDGARPROOF_SEC_USER_AGENT`. EdgarProof is a research tool, **not investment advice**.

## License

[MIT](LICENSE)
