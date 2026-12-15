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
| BM25 | 0.547 | 0.491 | 0.301 | 0.725 | 0.483 | 0.429 / 0.571 | 6 |
| Dense | 0.560 | 0.509 | 0.328 | 0.696 | 0.457 | 0.357 / 0.536 | 27 |
| Hybrid | 0.648 | 0.596 | 0.389 | 0.753 | 0.539 | 0.607 / 0.821 | 18 |
| Hybrid + rerank | 0.671 | 0.623 | 0.390 | 0.816 | 0.562 | 0.750 / 0.964 | 546 |

Recall@10 by type (open; filtered in parentheses):

| Mode | single-hop | multi-hop | comparison | numeric |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0.849 (0.925) | 0.607 (0.857) | 0.596 (0.623) | 0.321 (0.464) |
| Hybrid + rerank | 0.849 (0.943) | 0.607 (0.821) | 0.579 (0.553) | 0.429 (0.750) |

## Key findings

1. **Hybrid fusion still wins** over either retriever alone on the larger set (Recall@10 0.648 vs
   0.560 dense and 0.547 BM25).
2. **The reranker result flipped, and it depends on question type.** On the old 78-question set
   (mostly Item 1 prose) MiniLM lowered Recall@10. On the new set it helps overall (0.648 to 0.671
   open, 0.753 to 0.816 filtered), entirely through numeric questions (value hit@5 0.607 to 0.750
   open, 0.821 to 0.964 filtered), while it still hurts comparison questions (0.623 to 0.553
   filtered). It stays off by default: it costs about 530 ms per query, and the agent sends
   numeric sub-queries to the XBRL facts tool, which returns the exact value with provenance
   without any retrieval.
3. **Numbers are the weak spot of text retrieval.** Numeric Recall@10 is 0.321 open: a statement
   line such as "Total net sales 416,161 391,035" carries little lexical or semantic signal. This
   is the measured motivation for the facts tool (`edgarproof facts get AAPL revenue -y 2025`).
4. **Filters remain the biggest lever** (+10.5 points of hybrid Recall@10), which the planner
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
- No generation metrics yet. They need an LLM key; see `edgarproof eval generation`.
