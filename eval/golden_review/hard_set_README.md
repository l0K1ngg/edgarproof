# Harder golden set: eval/datasets/golden_hard.jsonl

**Who wrote it:** an AI agent (a Grok Bot executor sub-agent), **not a human**. The same agent
also did the verification below, so this is a self-check, not an independent review. No LLM
(API or local llama-server) was used to write or check the questions.

The set follows `harder_questions_plan.md`. It is kept separate from the 126-question
`eval/datasets/golden.jsonl` (unchanged) so existing results stay comparable.

## Contents (28 questions, 61 gold spans)

| Type | n | ids | What it covers |
|---|---|---|---|
| multi_hop | 12 | hm01–hm12 | cross-filing chain (hm01), derived ratios (hm02, hm03, hm07), cause lookups (hm04 Tesla decline, hm10 NVIDIA Data Center, hm12 Apple categories), acquisition bridges (hm05 JNJ/Intra-Cellular, hm08 AMD/ZT Systems), segment exception questions (hm06 Alphabet, hm09 Intel, hm11 Meta) |
| comparison | 13 | hc01–hc13 | revenue, operating income, net income, R&D, capex across companies; three-year growth direction (hc06); ratio comparisons (hc07 gross margin, hc08 operating margin, hc09 R&D/revenue); segment comparisons within one company (hc10 Microsoft, hc11 AMD); near-tie "about the same" (hc12 Alphabet operating margin 32.0% vs 32.1%); different fiscal calendars (hc13 NVIDIA vs Walmart FY2026) |
| unanswerable | 3 | hu01–hu03 | comparisons where one company (Exxon Mobil, Target, Keurig Dr Pepper) is not in the corpus |

## Build and checks

```
.venv/bin/python eval/build_golden_hard.py                    # quotes -> spans, Items, alternates
.venv/bin/edgarproof eval check-dataset --dataset eval/datasets/golden_hard.jsonl
.venv/bin/python eval/verify_golden_hard.py                   # extra checks, no LLM
```

- `check-dataset`: 28 questions, all 61 spans verified against the filing text (offsets, Item).
- `verify_golden_hard.py`: 0 problems. For every span it checks that the accession is the
  (ticker, fiscal year) filing, that `alternates` lists every other occurrence of the quote in
  the same filing (11 spans have alternates), and that the span is a whole sentence or a whole
  labelled table row / header block. For every question it checks that the fiscal year is named,
  and that every figure in the gold answer is printed in a gold quote or is a computed value that
  reproduces (differences, shares, growth rates). 44 company-level XBRL facts (revenue, operating
  income, net income, R&D, capex, gross profit) were compared with the figures in the gold quotes;
  all matched.
- Segment-level figures, acquisition amounts and narrative figures have no company-level XBRL
  equivalent; they were checked against the printed rows and sentences in the filing text only.
- Column order was checked against each table's header (e.g. Alphabet and NVIDIA list the oldest
  year first; Meta, Tesla, AMD list the newest first; Amazon's MD&A net sales table is 2024, 2025).

## Retrieval (BM25 only)

Run while the v3 generation eval was using the CPU, so only BM25 was run (no embedding model,
no reranker, no LLM), 25 answerable questions:

| Setting | Recall@5 | Recall@10 | Hit@10 | Full hit@10 | Recall@10 multi_hop | Recall@10 comparison |
|---|---|---|---|---|---|---|
| open corpus | 0.247 | 0.347 | 0.400 | 0.280 | 0.472 | 0.231 |
| gold filters (oracle) | 0.360 | 0.427 | 0.440 | 0.400 | 0.556 | 0.308 |

For reference, BM25 on the 126-question set: Recall@10 0.560 open / 0.743 filtered. The hard set
is clearly harder for lexical retrieval. Vector/hybrid modes were not run yet.

## Not done yet

- No generation eval or manual audit on this set (needs llama-server; run when no other eval uses it).
- No second review by another annotator.
