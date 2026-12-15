# Evaluation results

Baseline retrieval ablation on the starter golden set, recorded 2026-12-15 (Sydney time).

**Setup**

- **Corpus.** 19 companies, the latest 3 10-K filings each (57 filings), 13,462 chunks. Built with
  `veritas ingest --preset large20 --years 3`. Exxon is missing because the ticker XOM now resolves to
  a new holding company with no 10-K history. Fiscal years use the company's own
  `dei:DocumentFiscalYearFocus` label.
- **Dataset.** `eval/datasets/golden.jsonl` has 78 questions: 33 single-hop, 14 multi-hop, 19 comparison
  and 12 unanswerable. Retrieval metrics use the 66 answerable questions, which carry 101 gold spans. Each
  span is a verbatim quote, located automatically and verified with `veritas eval check-dataset`.
- **Models.** Embeddings are `BAAI/bge-small-en-v1.5` (fastembed, CPU). The reranker is
  `Xenova/ms-marco-MiniLM-L-6-v2` and rescores the top 30 hybrid candidates. Chunks are 512 tokens with
  64 overlap; RRF uses k=60 with equal weights.
- **Relevance.** A retrieved chunk counts as relevant if it overlaps a gold span by at least
  min(50 characters, the span length). "Evidence hit" means every gold span of the question was retrieved,
  which is the real bar for multi-hop and comparison questions.
- **Hardware.** 8 vCPU, no GPU. Latency is per query and includes query embedding.

Re-run on 2026-12-15 after moving from the JSON vector store to LanceDB (milestone 3): every quality
metric is identical; only latencies changed (dense retrieval 193 to 21 ms per query in the open corpus).

Files: `retrieval_open.{json,md}` (no metadata filters) and `retrieval_filtered.{json,md}` (the gold
ticker and year used as filters, which simulates a perfect planner).

## Key findings

1. **Hybrid fusion helps.** In the open corpus, hybrid beats both single retrievers on every metric:
   Recall@10 0.740 vs 0.679 (vector) and 0.573 (BM25), and evidence hit@10 0.652 vs 0.591 and 0.470.
2. **Metadata filters help a lot.** With oracle ticker and year filters, hybrid Recall@10 rises from
   0.740 to 0.831 and MRR@10 from 0.457 to 0.616. That is the headroom a good LangGraph planner can
   capture by extracting filters from the question.
3. **The off-the-shelf reranker hurts (a negative result).** MS MARCO MiniLM-L6 lowers Recall@10 from
   0.740 to 0.682 (open) and from 0.831 to 0.811 (filtered), and adds about 550 ms per query. A web-search
   reranker does not transfer to 10-K prose and tables. Next step: try a stronger or finance-tuned
   reranker (bge-reranker-v2-m3) before adopting reranking.
4. **Comparison questions are the bottleneck.** Hybrid Recall@10 on comparison questions is 0.596 (open)
   and 0.623 (filtered). They need evidence from 2-3 different filings in one top-k, which motivates the
   agent's query decomposition (one sub-query per company or year).

## Caveats

- This is a starter set. 60 of the 101 gold spans are in Item 1, many of them workforce facts. Item 7
  (MD&A) has 33 and other Items 8. Later versions should add Item 1A, 7A and 8 table questions.
- One annotator wrote the questions and answers from real filing text, with no second-annotator
  agreement yet.
- No generation metrics yet. They need an LLM key; see `veritas eval generation`.
