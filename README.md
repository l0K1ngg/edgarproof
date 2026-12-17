<div align="center">

# EdgarProof

**Auditable agentic RAG over SEC 10-K filings: every claim is verified and cites an exact character span.**

Ask a question about a 10-K and get an answer whose claims are checked against the filing, with numbers
taken from the filer's own XBRL data, or an abstention when the filings do not support one.
Ingestion and retrieval run locally on CPU; the agent works with any OpenAI-compatible LLM, including local models.

[![CI](https://github.com/l0K1ngg/edgarproof/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/l0K1ngg/edgarproof/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/l0K1ngg/edgarproof)](https://github.com/l0K1ngg/edgarproof/releases)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![mypy strict](https://img.shields.io/badge/mypy-strict-informational)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

English | [简体中文](README_zh.md)

<img src="docs/demo.gif" alt="edgarproof ask: a text question answered with character-span citations, then a false-premise question that the agent declines" width="760">

<sub>Real run with a local 4B model on CPU, playback sped up: a cited answer with character spans, then an abstention on a false-premise question.</sub>

**Quickstart**

```bash
git clone https://github.com/l0K1ngg/edgarproof && cd edgarproof && uv sync
export EDGARPROOF_SEC_USER_AGENT="<your name> <your email>"   # required by the SEC
uv run edgarproof ingest AAPL --years 1 && uv run edgarproof search "What are Apple's main products?" -k 3
```

Evaluation with a local Qwen3-4B model (Q4_K_M, CPU): **45/50** on a 50-question main sample (v7) and
**23/28** on a 28-question hard set (hard_v4), by per-question audit. The audit was done by an AI agent,
not a human, and the hard set was written by an AI agent. The local judge and a strict re-judge give
44/50 and 21/28. [Details](#generation-results-local-small-model-baseline).

</div>

> [!IMPORTANT]
> **Status: milestone 4 of 7 (pre-alpha).**
>
> **Built and tested:**
> - Ingestion of 60 10-Ks from 20 companies, plus 86k exact XBRL financial facts
> - Hybrid retrieval with a **measured ablation** on a 126-question golden set
> - A LangGraph agent with claim verification and human review
> - An HTTP API with SSE, an MCP server and Docker packaging
>
> **Not done yet:**
> - The agent has only been benchmarked with a **small local model** (Qwen3-4B on CPU, see
>   [generation results](#generation-results-local-small-model-baseline)); there are no
>   frontier-model numbers yet. The unit tests use a scripted fake LLM.
> - GraphRAG is on the [roadmap](#roadmap), not in the code.

## Why EdgarProof?

Most RAG demos answer questions. Few can show **where each sentence came from**, or
**prove with numbers** that each component helps. EdgarProof is built around four commitments:

1. **Auditable.** The synthesizer must return atomic claims with evidence ids. A verifier
   checks each claim against its cited passages, and unsupported claims are dropped or sent to
   a human (`interrupt()`). Every citation is a character span into the saved filing text, so
   it can be checked mechanically.
2. **Evaluable.** A 126-question golden set with verbatim gold spans (including 28 numeric
   questions whose values come from XBRL), span-based retrieval metrics, and a switch for every
   component. Each design choice gets an ablation, negative results included (markdown tables
   *hurt*; the reranker helps numbers but hurts comparisons; see below).
3. **Exact numbers, not guessed ones.** "What was revenue in 2025?" is routed by the planner to
   a facts tool over the filer's own XBRL data, which returns the reported value with the
   accession and filing URL. Prose questions go to hybrid search over Item-labelled text.
4. **Local-first and pluggable.** Ingestion, embeddings, retrieval and the vector store run on
   a laptop CPU with no API key. Any OpenAI-compatible LLM (OpenAI, DeepSeek, Qwen, vLLM,
   Ollama...) powers the agent. Use it from the CLI, a REST API, or any MCP client.

## How it compares

Real answers, including a failure, are in [docs/examples.md](docs/examples.md).

A typical "chat with SEC filings" demo is one retriever plus one prompt. This is our
characterisation of that pattern, not a claim about any specific project.

| | Typical filings-chat demo | EdgarProof |
| --- | --- | --- |
| Citations | Document or page level | Character span into the saved filing, checked mechanically |
| Wrong or invented claims | Prompt says "only use the context" | Claim-level verifier drops unsupported claims or pauses for a human |
| Numbers | Read off text chunks (text-only recall on our numeric questions: 0.46) | XBRL facts tool with accession and URL; 9/9 vs 6/9 correct with a small local model |
| "Not in the filings" questions | Rarely tested | 12 trap questions; 8/8 correctly declined in the local-model baseline |
| Evidence that each part helps | None | 126-question golden set, retrieval ablations including negative results |
| Needs a paid API | Usually | Ingestion, retrieval and a 4B local LLM run on CPU; any OpenAI-compatible endpoint works |
| Interfaces | Notebook or one UI | CLI, REST + SSE, MCP server, Docker |

## Retrieval ablation (real numbers)

Corpus: 60 10-K filings (20 companies × 3 years, 13,482 chunks). Questions: the 114 answerable
questions in [`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl), with 149 gold spans
across Items 1, 1A, 7 and 8. Setup, per-type breakdown and caveats are in [`eval/results/`](eval/results/README.md).

| Mode | Recall@10 (open) | Evidence hit@10 (open) | MRR@10 (open) | Recall@10 (filtered) | Value hit@5 (numeric, open / filtered) | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.560 | 0.509 | 0.351 | 0.743 | 0.429 / 0.571 | 7 |
| Dense (bge-small) | 0.582 | 0.535 | 0.362 | 0.735 | 0.357 / 0.536 | 22 |
| **Hybrid (RRF, default)** | **0.705** | **0.649** | **0.442** | **0.806** | 0.607 / 0.821 | 20 |
| Hybrid + MiniLM rerank | 0.715 | 0.667 | 0.464 | 0.833 | 0.750 / 0.964 | 577 |

- **Re-run on the edited golden set.** The golden set was edited after the earlier run: duplicate occurrences of a gold quote in the same filing now count as alternatives, some fragment spans were extended to full sentences, and 12 questions now name their fiscal year. Recall went up for that reason (hybrid open Recall@10 0.648 → 0.705), not because retrieval changed. The markdown-table and Item 8 comparisons below were measured on the earlier golden set.
- **Open vs filtered.** *Open* uses no metadata filters. *Filtered* applies the gold ticker and
  fiscal-year filters, which is what a perfect planner would extract (+10 points of recall).
- **Evidence hit** counts a question only if *all* of its gold spans are in the top 10.
  **Value hit** (28 numeric questions): a top-k chunk of the right filing contains the reported value.
- **Fusion helps.** Hybrid beats either retriever alone.
- **The reranker is type-dependent.** It lifts numeric questions (value hit@5 0.82 → 0.96
  filtered) but hurts comparison questions (Recall@10 0.62 → 0.55 filtered) and costs ~530 ms, so
  it stays off; numeric sub-queries go to the XBRL facts tool instead.
- **Numbers are hard for text retrieval** (numeric Recall@10 0.46 open), which is why the facts
  tool exists.
- **Markdown tables hurt.** Rendering 10-K tables as markdown lowered hybrid Recall@10 from 0.677
  to 0.624 (paired, 112 questions), so flat rows stay the default.

## Generation results: local small model (baseline)

First end-to-end numbers for the agent, from a small open model on CPU, **not a frontier model**.
Treat them as a floor that a stronger model should clear, not as what EdgarProof can do.

- **Model.** Qwen3-4B-Instruct-2507, Q4_K_M GGUF, served by `llama-server` (OpenAI-compatible,
  `--parallel 1`, 16k context). The same model plans, synthesizes, verifies and judges.
- **Hardware.** 8 vCPU Intel Xeon, 15 GB RAM, no GPU (8 inference threads).
- **Sample.** 50 of the 126 golden questions, a deterministic stratified sample (at least 8 per
  type): 17 single-hop, 8 multi-hop, 8 comparison, 9 numeric, 8 unanswerable. Command:
  `edgarproof eval generation --sample 40 --name generation_local` (the 40 requested becomes 50 because
  of the 8-per-type floor). Agent settings: hybrid retrieval, no rerank, human review off.
- **Scoring.** Numeric questions are scored by a deterministic value match against the XBRL gold.
  Others are scored by the LLM judge, except that abstaining on an answerable question is always
  wrong. Abstaining on an unanswerable question is right.

| Question type | n | Correct | Abstained | Citation hit (text answers) | Claims supported | Mean latency (s) | LLM calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single_hop | 17 | 11/17 (65%) | 6 | 6/9 | 27/30 | 115 | 4.2 |
| multi_hop | 8 | 4/8 (50%) | 4 | 3/3 | 13/14 | 144 | 4.1 |
| comparison | 8 | 2/8 (25%) | 6 | 2/2 | 7/7 | 176 | 4.1 |
| numeric | 9 | 9/9 (100%) | 0 | n/a | 9/9 | 24 | 4 |
| unanswerable | 8 | 8/8 (100%) | 8 | n/a | 0/0 | 174 | 4 |
| **all** | 50 | 34/50 (68%) | 24 | 0.79 | 56/60 | 122 | 4.1 |

Overall: **68% correct** (62% on the 42 answerable
questions), **8/8 correct abstentions** on unanswerable questions, but
**16/42 (38%) false abstentions** on answerable ones. Citation hit
is 0.79 (a text answer cites a span that overlaps a gold span; answers grounded in XBRL facts are
excluded). Claim support is 93%. Latency was 130 s median and
236 s p95 per question, with 4.1 LLM calls and about 9,055 tokens per
question. No money was spent (local model).

**Facts-tool ablation** (the same 9 numeric questions with and without the XBRL facts tool):

| Numeric questions (n=9) | Correct | Value match | Abstained | Mean latency (s) | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| With XBRL facts tool (default) | 9/9 | 9/9 | 0 | 24 | 1,977 |
| Text retrieval only (`--no-facts`) | 6/9 | 6/9 | 2 | 101 | 8,600 |

Without the facts tool the small model abstained on 2 numeric questions and quoted a wrong figure on 1
(R&D expense taken from the text). With it, every numeric answer matched the XBRL value, in about a
quarter of the time and a fifth of the tokens.

How to read this:

- **The strengths are the guarantees.** The verifier never let a fabricated answer through on the
  unanswerable questions, and the agent is cautious: every question it answered was judged correct.
  The cost of that caution is the 38% false-abstention rate. The 4B model often plans
  weak sub-queries or fails verification on multi-document comparisons (25% correct).
- **Small samples.** 8 to 17 questions per type, so each per-type rate has a wide interval. The sample is
  fixed, so the run is reproducible, but differences of a few questions are noise.
- **Self-judging.** The judge is the same 4B model, which is lenient. Only the numeric score is
  independent of it. A second, stronger judge and a larger model are the obvious next runs.
- **Rescoring note.** The first pass of this run predates the rule "abstaining on an answerable
  question is wrong", and the judge had credited 16 abstentions. The saved outputs were re-scored
  offline with `edgarproof eval rescore eval/results/generation_local.json` (no LLM calls), which
  dropped overall accuracy from 90% to 68%. The ablation run already used the corrected rule.

Raw outputs: [`eval/results/generation_local.json`](eval/results/generation_local.json) and
[`generation_local_nofacts_numeric.json`](eval/results/generation_local_nofacts_numeric.json).

### v2 run, manual audit and strict re-judge

A second run of the same 50 questions (`generation_local_v2`) followed planner and prompt changes.
The local 4B judge scored it 43/50 (86%), up from 34/50 (68%). **A manual audit does not agree with
that figure, so 86% is not the headline.** Every answer of both runs was read against the gold answer
and the filing text ([per-question audit](eval/results/generation_local_v2_audit.jsonl); the audit was
done by an AI agent, not a human).

| Correct, out of 50 | v1 | v2 |
| --- | ---: | ---: |
| Original judge (lenient) | 34 (68%) | 43 (86%) |
| Strict re-judge (strict rubric + gold-figure check) | 33 (66%) | 38 (76%) |
| **Manual audit (headline)** | **32 (64%)** | **40 (80%)** |

Audited correct by type (original judge in brackets):

| Type | n | v1 audited | v2 audited |
| --- | ---: | ---: | ---: |
| single_hop | 17 | 11 (11) | 15 (14) |
| multi_hop | 8 | 2 (4) | 5 (7) |
| comparison | 8 | 2 (2) | 3 (5) |
| numeric | 9 | 9 (9) | 9 (9) |
| unanswerable | 8 | 8 (8) | 8 (8) |
| **all** | 50 | **32 (34)** | **40 (43)** |

On the 42 answerable questions the audit gives 24/42 (v1) and 32/42 (v2). False abstentions fell from
16/42 to 4/42, and unanswerable questions were declined 8/8 in both runs. Citation hit went from 0.79
to 0.90, claim support from 93% to 83%, and mean latency from 122 s to 157 s.

**Why the judge over-scores.** In v2 it marked five incomplete answers correct although its own reason
said a key part was missing: m09 (NVIDIA R&D headcount 27,100), m11 (Google Cloud revenue growth
$10.1B), c03 (FY2024 29,600), c17 (NIKE May 2025 77,800), n03 (Costco FY2025 $1,878M). It also marked
two answers wrong that give the gold answer and add extra true detail: s32 and r05 (r05 is borderline:
it gives 26% and also 27% for 2024). In v1 it credited m01 (headquarters missing, called "implied") and
m13 (139,800 instead of 138,100). The judge agreed with the audit on 48/50 (v1) and 43/50 (v2).

**Stricter judge.** The rubric now requires every part of a multi-part question and the metric, segment,
company and period asked for. A deterministic check also sets the score to 0 when a figure stated in the
gold answer is missing from the answer (years, days, percentages and parenthesised alternatives are
ignored; scale and rounding are tolerated). `edgarproof eval rejudge <results.json>` re-judges saved
answers without re-running the agent and keeps the old scores as `correct_original`. The strict
re-judge agrees with the audit on 49/50 (v1) and 48/50 (v2). It still misses m01 (the missing part is
text, not a number) and still marks s32 and r05 wrong because of the extra detail.

**Regression.** s17 is wrong in v2: it answered Meta's total operating loss instead of the Reality Labs
loss (v1 was right). The v2 plan used only the XBRL facts tool, which holds company totals. Questions
that name a segment now go to text search instead; this is covered by a test but not yet measured in a
new generation run. (Measured in v3 below: s17 is correct.)

The golden set was edited after these runs (fiscal years added to 12 questions, some spans extended),
so a new generation run is needed before comparing with future runs.

### v3 run: segment routing fix, audited

A third run of the same 50 questions (`generation_local_v3`) used the edited golden set and the
segment-routing fix (questions that name a segment no longer go to the XBRL company-total tool).
50/50 answered, 0 errors. Every answer was read against the gold answer and the filing text
([per-question audit](eval/results/generation_local_v3_audit.jsonl)); as for v1 and v2, **the audit
was done by an AI agent, not a human**.

| Correct, out of 50 | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| Original judge (lenient) | 34 (68%) | 43 (86%) | 41 (82%) |
| Strict re-judge (strict rubric + gold-figure check) | 33 (66%) | 38 (76%) | 41 (82%) |
| **Manual audit (headline)** | **32 (64%)** | **40 (80%)** | **42 (84%)** |

Audited correct by type (original judge in brackets):

| Type | n | v1 audited | v2 audited | v3 audited |
| --- | ---: | ---: | ---: | ---: |
| single_hop | 17 | 11 (11) | 15 (14) | 15 (14) |
| multi_hop | 8 | 2 (4) | 5 (7) | 7 (7) |
| comparison | 8 | 2 (2) | 3 (5) | 3 (3) |
| numeric | 9 | 9 (9) | 9 (9) | 9 (9) |
| unanswerable | 8 | 8 (8) | 8 (8) | 8 (8) |
| **all** | 50 | **32 (34)** | **40 (43)** | **42 (41)** |

On the 42 answerable questions the audit gives 24/42 (v1), 32/42 (v2) and 34/42 (v3). False
abstentions fell from 4/42 (v2) to 2/42 (v3: c04, c16); unanswerable questions were declined 8/8.
Citation hit was 0.96 and claim support 87%.

**Comparability.** Seven of the 50 sampled questions were edited in the golden set after v2 (s21,
s31 and r05 got the fiscal year or filing named in the question; m02, m09, m13, c14 and r05 had gold
spans extended to full sentences), so v3 is not strictly comparable with v2. On those 7 the audit
gives 6/7 in both v2 and v3 (m09 wrong to correct, m13 correct to wrong). On the other 43 it gives
34/43 (v2) and 36/43 (v3).

**Verdict changes, v2 to v3 (audit).** Wrong to correct: s17, m09, m10, m11. Correct to wrong: s06,
m13. s17 now answers the Reality Labs loss from operations (up $1.61 billion, 10%, from 2023), not
Meta's company total, and is correct. m09, m10 and m11 were incomplete or abstained in v2 and are
complete in v3. s06 gives the FY2025 and FY2024 Microsoft Cloud revenue levels but never states the
growth the question asks for. m13 says 139,800 employees instead of about 138,100 (the "Employees"
row rather than the full-time-equivalent row of J&J's human-capital table).

**Judges vs audit.** The original judge and the strict re-judge both score v3 41/50 and agree with
the audit on 47/50. Both credit s06, whose answer does not state the growth, and both mark s23 and
s32 wrong for adding true extra detail, as in v2. The strict re-judge changed no v3 score.

**Still weak: comparisons (3/8).** c03 gives no yearly totals, c17 misses the May 2025 count, c18
gives U.S. and international headcount instead of the total, and c04 and c16 abstain.

**Harder set.** [`eval/datasets/golden_hard.jsonl`](eval/datasets/golden_hard.jsonl) adds 28 harder
questions (12 multi-hop, 13 comparison, 3 unanswerable), written and checked by an AI agent. Before this run, only a
BM25 retrieval check had been run on it (Recall@10 0.347 open, 0.427 with gold filters).

A local generation run on it (`generation_local_hard`, 28/28 answered, 0 errors) was audited question by question against the gold answers and spans ([per-question audit](eval/results/generation_local_hard_audit.jsonl)). **The audited score is 20/28 (71%)**: multi-hop 7/12, comparison 10/13, unanswerable 3/3. The local judge gives 18/28 (64%), and the strict re-judge also 18/28. **Both the hard set and this audit were made by an AI agent, not a human.**

| Hard set, correct out of 28 | multi_hop (12) | comparison (13) | unanswerable (3) | all |
| --- | ---: | ---: | ---: | ---: |
| **Audit (AI agent, headline)** | 7 | 10 | 3 | **20** |
| Local judge | 6 | 9 | 3 | 18 |
| Strict re-judge | 6 | 9 | 3 | 18 |

Judge and audit disagree on 4 questions: the judge credited hm03, which gives Reality Labs and total revenue but never states the share; the completeness check marked hm11, hm12 and hc10 wrong for leaving out gold figures that the questions do not ask for. Main failures: the inputs are given but the asked ratio or change is not computed (hm02, hm03, hc12), one part of a multi-part question is left out (hm04, hm08, hm10, hc04), and one false abstention (hc13).

The run started at 21:17 on Dec 16, before the PEP/INTC re-ingest (21:22-21:47), and the eval process loads the index once, so hm09 (INTC), hc07 and hu03 (PEP) ran against the old Item labels for those filings. All three are audited correct. Only BM25 retrieval was re-checked after the re-ingest; Recall@10 stayed 0.347 open and 0.427 filtered.

### v4, v5 and v7 runs, audited

Two more runs of the same 50 questions followed. `generation_local_v4` used the code as of
`b2568ac` (the deterministic calculator and the completeness step) and scored lower than v3.
`generation_local_v5` used commit `efc0ebd`, after the fixes made in between (ratio operands
kept within one company and period, guards on partial-answer retries, the count-question
guard, chronological change signs and ratio labels, deterministic completeness checks, and
reconciliation of calculator results with the draft), and scored higher. Every answer of both runs was read against the gold answer and the filing
text ([v4 audit](eval/results/generation_local_v4_audit.jsonl),
[v5 audit](eval/results/generation_local_v5_audit.jsonl)); **all per-question audits were done by an
AI agent, not a human**.

| Correct, out of 50 | v1 | v2 | v3 | v4 | v5 | v7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original judge (lenient) | 34 (68%) | 43 (86%) | 41 (82%) | 40 (80%) | 42 (84%) | 44 (88%) |
| Strict re-judge | 33 (66%) | 38 (76%) | 41 (82%) | not run | 42 (84%) | 44 (88%) |
| **Audit (headline)** | **32 (64%)** | **40 (80%)** | **42 (84%)** | **39 (78%)** | **44 (88%)** | **45 (90%)** |

**Earlier headline: the audited v5 score, 44/50 (88%). The local judge gives
v5 42/50 (84%).** It agrees with the audit on 48/50: it marks s06 and s32 wrong, which the audit
counts as correct (s06 states the growth as 22.7%, gold 23%; s32 gives the gold answer with true
extra detail). The strict re-judge of v5 gives **42/50 (84%)** ([strict re-judge](eval/results/generation_local_v5_strict.json)); like the original
judge it marks s06 and s32 wrong, which the audit counts as correct. v4 has not been re-judged strictly.

**v7 run.** `generation_local_v7` ran on `2f49d1d`: the code at `cf67aab` plus two agent changes
(`b149e17`: a comparison that names a company without filings in the corpus ends in an abstention
instead of a partial answer, and each LLM call is capped at 2048 generated tokens) and an eval
change that lets `--resume` retry questions that ended in an error. Every answer was read against
the gold answer and the filing text by an AI agent ([v7 audit](eval/results/generation_local_v7_audit.jsonl)).
**The audited v7 score is 45/50 (90%), now the headline for the main sample.** The local judge and
the strict re-judge both give v7 44/50 (88%); both mark c14 wrong because of an extra line that
labels the difference between the two headcounts as "Full-time employees in fiscal 2025", while
the audit counts c14 as correct because it gives both figures and says Microsoft had more.
Compared with v5, m10, m11 and c14 went from wrong to correct, and s32 and c18 from correct to
wrong: s32 now gives only the Permian extensions and discoveries (its first draft also named the
Hess acquisition, but verification dropped the Hess claim of the second draft), and c18 abstained.
The five questions still wrong are s32, c04, c16, c18 and n03.

Audited correct by type (original judge in brackets):

| Type | n | v1 audited | v2 audited | v3 audited | v4 audited | v5 audited | v7 audited |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single_hop | 17 | 11 (11) | 15 (14) | 15 (14) | 14 (14) | 16 (14) | 15 (15) |
| multi_hop | 8 | 2 (4) | 5 (7) | 7 (7) | 6 (7) | 6 (6) | 8 (8) |
| comparison | 8 | 2 (2) | 3 (5) | 3 (3) | 3 (3) | 5 (5) | 5 (4) |
| numeric | 9 | 9 (9) | 9 (9) | 9 (9) | 9 (9) | 9 (9) | 9 (9) |
| unanswerable | 8 | 8 (8) | 8 (8) | 8 (8) | 7 (7) | 8 (8) | 8 (8) |
| **all** | 50 | **32 (34)** | **40 (43)** | **42 (41)** | **39 (40)** | **44 (42)** | **45 (44)** |

**Which code each run measured.** v5 ran on `efc0ebd`. Two small fixes committed later, `f5ace5f` and `92cae4f`, are **not reflected in
the 44/50**: `f5ace5f` counts a compared company as covered only if the corpus holds that
company's own filings (a mention inside another company's filing no longer counts), and
`92cae4f` lets the count-question guard accept a count written before its number, such as
"headcount ... was 183,323". Neither has been measured on the main sample.

**Verdict changes (audit).** v3 to v5: wrong to correct s06, m13, c03, c17, c18; correct to
wrong m10, m11, c14. v4 to v5: wrong to correct m03, c03, c08, u02, r09, n07; correct to wrong
m10. v4 lost questions against v3 (m03, m11, c08, c14, u02, r09, n07; gained s06, m13, c17,
c18), mostly incomplete multi-part answers, a mislabelled ratio and a mis-signed change.

**Still wrong in v5 (6).** m10 gives Tesla's 2024 production but not where Gigafactory Texas is
(new in v5). m11 abstains on an answerable question because of the count-question guard.
c14 gives only Microsoft's headcount. c04 and c16 abstain on answerable headcount questions,
as in earlier runs. n03 gives only the FY2024 self-insurance liability.

**Completeness check for "which items grew" is narrow.** The check added for questions that ask
which members of a group grew only applies to questions of the form "which
categories/lines/segments/products grew", and only reads evidence tables titled like "net sales
by category/segment/product" that have a percentage-change column, filtered to the year asked.
It does not cover other enumeration questions or other table layouts, and in the two question
sets only one hard-set question matches it.

**Harder set, later runs.** The hard set (28 questions, written and checked by an AI agent) was
run again after the fixes. Audited by an AI agent, `generation_local_hard_v2` scored 23/28
(multi-hop 10/12, comparison 11/13, unanswerable 2/3; judge 21/28) and `generation_local_hard_v3`
scored 22/28 (multi-hop 9/12, comparison 11/13, unanswerable 2/3; judge 20/28). hard_v3 ran
on `ffe480d`. From hard_v2 to hard_v3, hc08 and hu03 went from wrong to correct, and hm12, hc09
and hu01 from correct to wrong. `generation_local_hard_v4` ran on `92cae4f`, which adds the two
later fixes (`f5ace5f` and `92cae4f`), and was audited question by question by an AI agent
([hard_v4 audit](eval/results/generation_local_hard_v4_audit.jsonl)). **The audited hard_v4 score is 23/28** (multi-hop 9/12,
comparison 12/13, unanswerable 2/3); the local judge and the strict re-judge both give 21/28,
marking hm11 and hm12 wrong, which the audit counts as correct.

| Hard set, correct out of 28 | hard_v2 | hard_v3 | hard_v4 |
| --- | ---: | ---: | ---: |
| Local judge | 21 | 20 | 21 |
| Strict re-judge | not run | not run | 21 |
| **Audit (headline)** | **23** | **22** | **23** |

Against hard_v2, hc08 and hu03 went from wrong to correct, and hm08 and hu01 from correct to
wrong. Against hard_v3, hm12 and hc09 went from wrong to correct, and hm08 from correct to wrong.
hm12 now gives the three growth rates (iPhone 21.2%, Mac 13%, Services 13%), and hc09 now says
Meta's 28.5% is larger than Alphabet's 15.2% without the earlier contradiction. **hu01 is not
fixed**: on this comparison question that cannot be answered from the corpus, it answers with
only Chevron's 2025 revenue. The other wrong answers are hm04 (does not say automotive sales
drove the decline), hm08 (gives the $208 million goodwill but not the $4,409 million total
purchase consideration), hm10 (missing Data Center revenue) and hc13 (abstained).
**The hard-set figure to quote is the audited hard_v4 score, 23/28.**

### Demo

Recorded with the same local model ([asciicast](docs/assets/ask.cast)): a numeric question answered from XBRL facts in about 29 s, then a text question answered from retrieved spans in about 73 s.

<img src="docs/assets/search-demo.svg" alt="edgarproof search output: two MSFT FY2025 Item 7 passages with character-span citations" width="760">

<sub>Real output of <code>edgarproof search</code> on the indexed corpus: each hit cites ticker, fiscal year, Item and a character span into the saved filing.</sub>

<img src="docs/assets/ask.gif" alt="edgarproof ask: a numeric question answered from XBRL facts, then a text question answered with span citations" width="760">

## Quickstart (about 5 minutes)

```bash
git clone https://github.com/l0K1ngg/edgarproof && cd edgarproof
uv sync                                                        # lean core, Python 3.10+ (add --all-extras for API, MCP, LanceDB)
export EDGARPROOF_SEC_USER_AGENT="<your name> <your email>"   # required by the SEC; no default

uv run edgarproof ingest AAPL --years 1      # about 20 s here: 3 SEC requests + 65 MB embedding model
uv run edgarproof search "What are Apple's main products?" -k 3
uv run edgarproof facts get AAPL revenue -y 2025   # exact XBRL value + accession + filing URL
```

No LLM key is needed for anything above. To ask the agent, point it at any
OpenAI-compatible endpoint:

```bash
export EDGARPROOF_LLM_BASE_URL=https://api.deepseek.com/v1 EDGARPROOF_LLM_MODEL=deepseek-chat EDGARPROOF_LLM_API_KEY=sk-...
uv run edgarproof ask "How did Apple's net sales change, and why?"
# a claim that fails verification pauses the run for review (default policy: on_failure)
uv run edgarproof resume <thread-id> --action approve        # or reject / edit --answer "..."
```

### Install options

| Install | What you get | Clean venv size |
| --- | --- | ---: |
| `pip install edgarproof` | CLI, ingestion, hybrid search, facts, agent, evals (JSON vector store) | 368 MB |
| `pip install 'edgarproof[serve]'` | + FastAPI/SSE server and MCP server | |
| `pip install 'edgarproof[lancedb]'` | + embedded LanceDB vector store (42x faster index open) | |
| `pip install 'edgarproof[all]'` | everything above | 778 MB |

Most of the core is the ONNX embedding stack (fastembed, onnxruntime) and llama-index-core; there
is no torch. The reranker uses the same fastembed runtime, so it needs no extra.
(The package is not on PyPI yet; from a clone, use `uv sync --extra serve` etc.)

### Serve it

```bash
uv run edgarproof serve                      # REST + SSE on http://127.0.0.1:8000 (OpenAPI docs at /docs), needs [serve]
uv run edgarproof mcp                        # MCP over stdio for Claude Desktop, Cursor and other clients
docker compose up -d                      # same API in a container (see docs/api.md)
```

```bash
curl -N localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question": "How did Tesla deliveries change from 2024 to 2025?"}'
# event: node {"node": "plan", ...}  event: node {"node": "retrieve", ...} ... event: result {RunResult}
```

The server picks up re-ingested filings without a restart (hot reload via the index manifest)
and rate-limits `/v1` routes per client IP. `GET /v1/facts` and the MCP tool `financial_facts`
expose the XBRL facts.

Every `RunResult` includes `stats`: latency, LLM calls, prompt and completion tokens, optional
USD cost and per-node timings. Langfuse tracing is optional and off by default. See
[docs/api.md](docs/api.md) for endpoints, MCP tools and security notes.

### Reproduce the evaluation

```bash
uv run edgarproof ingest --preset large20 --years 3          # about 30 min on CPU the first time
uv run python eval/build_golden.py                        # re-locates every gold quote
uv run edgarproof eval check-dataset
uv run edgarproof eval retrieval            # and: --filters
EDGARPROOF_TABLE_MODE=markdown EDGARPROOF_DATA_DIR=data_md uv run edgarproof ingest --preset large20 --years 3 --no-facts  # table ablation
uv run edgarproof eval generation           # needs EDGARPROOF_LLM_*
```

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

- **Generation numbers come from a small local model only.** The baseline is Qwen3-4B on CPU with
  50 sampled questions, and it self-judges; frontier-model numbers and a second judge are still to do.
- **Single annotator.** The prose questions come from one annotator and the 28 numeric
  questions are templated by a script (values are XBRL-exact and spans verified). No
  inter-annotator agreement yet.
- **Section layouts.** PepsiCo prints its statements inside Item 7 and Intel uses a
  cross-reference layout. The parser now labels both as Item 8, but an index built before that
  change still has the old labels until you re-run
  `edgarproof ingest PEP INTC --years 3 --no-facts` (incremental, only those two companies).
- **Facts are first-reported values.** Each XBRL fact is the value from the 10-K whose own fiscal
  year it is. If a later filing restates it (a recast segment, a changed accounting policy), the
  restated number is not used, and the evidence text the agent sees says so. Check the linked
  filing for the current figure.
- **10-K Items only.** Banks that file the annual report as exhibit 13 are not supported yet.
- **Single-process serving.** The rate limiter is in-process and sees the proxy's IP behind a
  reverse proxy; limit there for multi-worker deployments.

## Roadmap

- [x] **M1: Ingestion and hybrid retrieval.** EDGAR, Item parsing, incremental index, RRF, rerank, citations, CLI, CI
- [x] **M2: Evaluation and agent core.** 60-filing corpus; 78-question golden set; retrieval ablation; LangGraph agent with CRAG retry, claim verification, HITL and SQLite checkpoints
- [x] **M3: Serving and operations.** LanceDB store (42x faster open), FastAPI with SSE, MCP server, run cost and latency accounting, optional Langfuse, Docker
- [x] **M4: Numbers and a harder eval.** XBRL facts tool with planner routing, 126-question golden set (Items 1A/7/8, numeric), table-rendering ablation, Item 8 F-page labelling, hot reload, rate limiting, lean core with extras
- [ ] **M4.5: Generation baseline.** `edgarproof eval generation` with small and large LLMs (accuracy, abstention, citation hit, cost, latency), facts tool on vs off; planner filter-extraction tuning
- [ ] **M5: GraphRAG.** `PropertyGraphIndex` for entities and relations, a graph retriever as an agent tool, compared against LightRAG and GraphRAG on multi-hop questions
- [ ] **M6: Larger and harder eval.** Second annotator, Item 7A and multi-year numeric questions, restatements, prompt-injection test set
- [x] **M7: v0.1.0 release** (2026-12-18). The full ablation report with larger models is still to do.

## Related work

[run-llama/sec-insights](https://github.com/run-llama/sec-insights) (a full-stack LlamaIndex app for
SEC filings), [microsoft/graphrag](https://github.com/microsoft/graphrag) and
[HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) are excellent and influenced this project.
EdgarProof has a narrower focus: per-claim verification with mechanically checkable spans,
abstention on unanswerable questions, and published ablations on a span-annotated golden set.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `make check` to get ruff, `mypy --strict` and
pytest, all offline.

## Data and disclaimer

Filings are retrieved from SEC EDGAR under its [fair-access policy](https://www.sec.gov/os/accessing-edgar-data).
Please set a real contact in `EDGARPROOF_SEC_USER_AGENT`. EdgarProof is a research tool, **not investment advice**.

## License

[MIT](LICENSE)
