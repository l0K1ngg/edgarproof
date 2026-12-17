# Evaluation results

Retrieval ablation for milestone 4, recorded 2026-12-16 (Sydney time). Earlier baselines (78
questions, milestones 2-3) are in the git history of this folder.

**Setup**

- **Corpus.** 20 companies, the latest 3 10-K filings each (60 filings), 13,482 chunks. Built with
  `edgarproof ingest --preset large20 --years 3`. Fiscal years use the company's own
  `dei:DocumentFiscalYearFocus` label. Financial statements printed on F-pages after Item 15
  (CVX, DIS, NFLX, NVDA, ORCL) are labelled Item 8.
- **Dataset.** `eval/datasets/golden.jsonl` has 126 questions: 53 single-hop, 14 multi-hop,
  19 comparison, 28 numeric and 12 unanswerable. Retrieval metrics use the 114 answerable questions,
  which carry 149 gold spans (Item 1: 60, Item 7: 35, Item 8: 33, Item 1A: 13, other: 8). Each span is
  a verbatim quote, located automatically and verified with `edgarproof eval check-dataset`.
- **Numeric questions.** The gold value is the company's reported XBRL value for the fiscal year
  (`edgarproof facts`). The builder then finds the printed value (for example "416,161") near a metric
  keyword in Item 8, else Item 7, of the same filing and stores that line as the gold span. The
  questions are templated ("What was Apple's total net sales in fiscal 2025?").
- **Models.** Embeddings are `BAAI/bge-small-en-v1.5` (fastembed, CPU). The reranker is
  `Xenova/ms-marco-MiniLM-L-6-v2` and rescores the top 30 hybrid candidates. Chunks are 512 tokens with
  64 overlap; RRF uses k=60 with equal weights.
- **Relevance.** A retrieved chunk counts as relevant if it overlaps a gold span by at least
  min(50 characters, the span length). "Evidence hit" means every gold span of the question was retrieved.
  **Value hit@k** (numeric questions only) means a top-k chunk from the right filing contains the
  printed value, wherever it appears (MD&A table, statement, or note).
- **Hardware.** 8 vCPU, no GPU. Latency is per query and includes query embedding.

Files: `retrieval_open.{json,md}` (no metadata filters) and `retrieval_filtered.{json,md}` (the gold
ticker and year used as filters, which simulates a perfect planner).

## Results (114 answerable questions)

| Mode | Recall@10 open | Evidence hit@10 open | MRR@10 open | Recall@10 filtered | MRR@10 filtered | Value hit@5 open / filtered | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.560 | 0.509 | 0.351 | 0.743 | 0.498 | 0.429 / 0.571 | 7 |
| Dense | 0.582 | 0.535 | 0.362 | 0.735 | 0.478 | 0.357 / 0.536 | 22 |
| Hybrid | 0.705 | 0.649 | 0.442 | 0.806 | 0.576 | 0.607 / 0.821 | 20 |
| Hybrid + rerank | 0.715 | 0.667 | 0.464 | 0.833 | 0.612 | 0.750 / 0.964 | 577 |

Recall@10 by type (open; filtered in parentheses):

| Mode | single-hop | multi-hop | comparison | numeric |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0.887 (0.925) | 0.643 (0.857) | 0.596 (0.623) | 0.464 (0.679) |
| Hybrid + rerank | 0.868 (0.943) | 0.607 (0.821) | 0.579 (0.553) | 0.571 (0.821) |

- **Re-run on the edited golden set.** The golden set was edited after the earlier run: duplicate occurrences of a gold quote in the same filing now count as alternatives, some fragment spans were extended to full sentences, and 12 questions now name their fiscal year. Recall went up for that reason (hybrid open Recall@10 0.648 → 0.705), not because retrieval changed. The markdown-table and Item 8 comparisons below were measured on the earlier golden set.

## Key findings

1. **Hybrid fusion still wins** over either retriever alone on the larger set (Recall@10 0.705 vs
   0.582 dense and 0.560 BM25).
2. **The reranker result flipped, and it depends on question type.** On the old 78-question set
   (mostly Item 1 prose) MiniLM lowered Recall@10. On the new set it helps overall (0.705 to 0.715
   open, 0.806 to 0.833 filtered), entirely through numeric questions (value hit@5 0.607 to 0.750
   open, 0.821 to 0.964 filtered), while it still hurts comparison questions (0.623 to 0.553
   filtered). It stays off by default: it costs about 530 ms per query, and the agent sends
   numeric sub-queries to the XBRL facts tool, which returns the exact value with provenance
   without any retrieval.
3. **Numbers are the weak spot of text retrieval.** Numeric Recall@10 is 0.464 open: a statement
   line such as "Total net sales 416,161 391,035" carries little lexical or semantic signal. This
   is the measured motivation for the facts tool (`edgarproof facts get AAPL revenue -y 2025`).
4. **Filters remain the biggest lever** (+10.1 points of hybrid Recall@10), which the planner
   targets by extracting tickers and years.

### Markdown tables: a negative result

`EDGARPROOF_TABLE_MODE=markdown` renders 10-K data tables as markdown (14,044 chunks) instead of
flattened rows (default). Paired on the 112 answerable questions present in both builds (two gold
quotes do not survive markdown rendering), before the Item 8 relabelling, which affected both
builds equally:

| Mode | Recall@10 flat / markdown, open | filtered | Value hit@10 flat / markdown, open | filtered |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.552 / 0.577 | 0.738 / 0.725 | 0.500 / 0.464 | 0.679 / 0.750 |
| Hybrid | 0.677 / 0.624 | 0.766 / 0.749 | 0.750 / 0.643 | 0.893 / 0.821 |
| Hybrid + rerank | 0.679 / 0.655 | 0.835 / 0.793 | 0.786 / 0.821 | 0.964 / 0.857 |

Markdown helps BM25 slightly in the open setting and loses everywhere that matters (hybrid,
filtered, rerank). Pipes and separator rows dilute 512-token chunks and the bge-small embeddings.
Flat stays the default; markdown is kept as an option for LLM-facing display experiments.

### Effect of the Item 8 relabelling

Relabelling F-page statements moved 5 numeric gold spans from MD&A tables (Item 7) to the audited
statements (Item 8), because the builder prefers Item 8. Statement lines are harder to retrieve
than MD&A tables, so hybrid open Recall@10 fell from 0.674 to 0.648 and numeric Recall@10 from
0.429 to 0.321. Value hit, which accepts the value anywhere in the right filing, is unchanged (0.750
at 10). We kept the stricter gold.

## Caveats

- One annotator wrote the prose questions; the 28 numeric questions are templated by a script.
  Their values are exact (XBRL) and their spans are verified, but there is no second-annotator
  agreement yet.
- Section labels: PEP prints its statements inside Item 7 and INTC uses a non-Item layout, so
  some of their statements are not labelled Item 8.
- The facts store reports the value as originally filed; later restatements are not surfaced.
- Generation metrics exist only for a small local model (below), on a 50-question sample, judged by that same model.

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

Raw outputs: [`eval/results/generation_local.json`](generation_local.json) and
[`generation_local_nofacts_numeric.json`](generation_local_nofacts_numeric.json).

### v2 run, manual audit and strict re-judge

A second run of the same 50 questions (`generation_local_v2`) followed planner and prompt changes.
The local 4B judge scored it 43/50 (86%), up from 34/50 (68%). **A manual audit does not agree with
that figure, so 86% is not the headline.** Every answer of both runs was read against the gold answer
and the filing text ([per-question audit](generation_local_v2_audit.jsonl); the audit was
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
([per-question audit](generation_local_v3_audit.jsonl)); as for v1 and v2, **the audit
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

**Harder set.** [`eval/datasets/golden_hard.jsonl`](../datasets/golden_hard.jsonl) adds 28 harder
questions (12 multi-hop, 13 comparison, 3 unanswerable), written and checked by an AI agent. Before this run, only a
BM25 retrieval check had been run on it (Recall@10 0.347 open, 0.427 with gold filters).

A local generation run on it (`generation_local_hard`, 28/28 answered, 0 errors) was audited question by question against the gold answers and spans ([per-question audit](generation_local_hard_audit.jsonl)). **The audited score is 20/28 (71%)**: multi-hop 7/12, comparison 10/13, unanswerable 3/3. The local judge gives 18/28 (64%), and the strict re-judge also 18/28. **Both the hard set and this audit were made by an AI agent, not a human.**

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
text ([v4 audit](./generation_local_v4_audit.jsonl),
[v5 audit](./generation_local_v5_audit.jsonl)); **all per-question audits were done by an
AI agent, not a human**.

| Correct, out of 50 | v1 | v2 | v3 | v4 | v5 | v7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original judge (lenient) | 34 (68%) | 43 (86%) | 41 (82%) | 40 (80%) | 42 (84%) | 44 (88%) |
| Strict re-judge | 33 (66%) | 38 (76%) | 41 (82%) | not run | 42 (84%) | 44 (88%) |
| **Audit (headline)** | **32 (64%)** | **40 (80%)** | **42 (84%)** | **39 (78%)** | **44 (88%)** | **45 (90%)** |

**Earlier headline: the audited v5 score, 44/50 (88%). The local judge gives
v5 42/50 (84%).** It agrees with the audit on 48/50: it marks s06 and s32 wrong, which the audit
counts as correct (s06 states the growth as 22.7%, gold 23%; s32 gives the gold answer with true
extra detail). The strict re-judge of v5 gives **42/50 (84%)** ([strict re-judge](./generation_local_v5_strict.json)); like the original
judge it marks s06 and s32 wrong, which the audit counts as correct. v4 has not been re-judged strictly.

**v6 headcount experiment (reverted).** `generation_local_v6` ran on `2a6c172`, which added an extra
retrieval search for headcount questions on top of `cf67aab`. Audited by an AI agent, it scored
42/50 (judge 41/50, strict re-judge 41/50), below the audited v5 score of 44/50: it fixed m10 and
c14, but c04 and c16 were still wrong and s06 (timed out), m09, c03 and c18 went from correct to
wrong. The headcount retrieval change was dropped and is not on `main`
([v6 audit](./generation_local_v6_audit.jsonl)).

**v7 run.** `generation_local_v7` ran on `2f49d1d`: the code at `cf67aab` plus two agent changes
(`b149e17`: a comparison that names a company without filings in the corpus ends in an abstention
instead of a partial answer, and each LLM call is capped at 2048 generated tokens) and an eval
change that lets `--resume` retry questions that ended in an error. Every answer was read against
the gold answer and the filing text by an AI agent ([v7 audit](./generation_local_v7_audit.jsonl)).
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
([hard_v4 audit](./generation_local_hard_v4_audit.jsonl)). **The audited hard_v4 score is 23/28** (multi-hop 9/12,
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

Recorded with the same local model ([asciicast](../../docs/assets/ask.cast)): a numeric question answered from XBRL facts in about 29 s, then a text question answered from retrieved spans in about 73 s.

<img src="../../docs/assets/ask.gif" alt="edgarproof ask: a numeric question answered from XBRL facts, then a text question answered with span citations" width="760">


## Running long evals without babysitting them

A generation run on a small CPU model takes hours, so it has to survive stalls and restarts.

- **Hard per-call timeout.** Every LLM call runs under a wall-clock deadline (`EDGARPROOF_LLM_TIMEOUT_S`,
  default 180 s). The HTTP client's own timeout only bounds the gap between bytes, and the OpenAI client
  retried 3 times on its own, so one hung request could take 4 x the timeout. Client-side retries are
  now off. The guard retries a failed or timed-out call up to `EDGARPROOF_LLM_MAX_RETRIES` times (default 2)
  with a doubling backoff (`EDGARPROOF_LLM_RETRY_BACKOFF_S`, default 3 s), then raises `LLMTimeoutError`.
- **Errors do not end a run.** A question whose agent or judge call fails, or that exceeds the optional
  wall-clock budget (`--question-timeout-s`), becomes a row with `status: error` and an `error` message.
- **Resume.** Rows are appended to `<name>.progress.jsonl` as they finish.
  `edgarproof eval generation ... --name X --resume` keeps the finished rows, re-runs only the missing
  and error rows, and builds the final JSON from all of them. A half-written last line is ignored.
- **Watchdog.** `scripts/watch_eval.sh` checks every minute that the eval is alive, that the progress file
  changed within `STALL_MIN` minutes (default 15) and that llama-server answers `/health`. If not, it
  restarts llama-server and relaunches the eval with `--resume`. A clock jump (the box was paused) resets the
  stall timer instead of counting as a stall.

  ```bash
  source /workspace/llm/env.sh        # EDGARPROOF_LLM_* for the local server
  NAME=generation_local_v2 EVAL_ARGS="--sample 40" nohup scripts/watch_eval.sh &
  DRY_RUN=1 ONCE=1 NAME=generation_local_v2 scripts/watch_eval.sh   # check what it would do
  ```

### Why the local runs are slow

Measured from llama-server's log for Qwen3-4B Q4_K_M on 8 vCPUs: prompt processing about 130 tokens/s
and generation about 10.6 tokens/s on average (13 to 15 when the CPU is not throttled). A question makes
4 to 5 LLM calls with about 8,000 prompt tokens in total and 500 to 900 generated tokens, which is
roughly 60 s of prefill plus 50 to 90 s of decoding, so 2 to 3 minutes per question (comparison and
unanswerable questions are the slowest). llama-server uses about 670% of the 800% available and no other
process competes for the CPU. The multi-hour gaps in the server log are the box being paused between
sessions, not slow inference: inside one request the log's wall clock jumps by 108 minutes while the
server's own timing for that request is 38 s. A paused box looks like a stall to a naive watchdog, which
is why the watchdog resets its timer on a clock jump.
