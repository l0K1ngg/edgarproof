# Plan: harder and more diverse multi-hop and comparison questions (not run yet)

Status: plan only. No new questions have been written into the golden set and no eval has been run.

## Why

The second-annotator review (b20d000) found that the current types are narrow:

- All 14 multi_hop questions are "A and B" conjunctions of two independent lookups in one filing, and 16 of
  their 28 spans are shared with single-hop/numeric questions.
- 17 of 19 comparison questions compare headcounts.

The v2 audit agrees: most audited multi-hop/comparison errors were incomplete answers (a part left out),
which a harder set would expose more often, and the local judge was lenient on exactly those.

## Proposed additions (about 12 multi-hop + 12 comparison, ids hm* / hc*)

Keep them in a separate file first (eval/datasets/golden_hard.jsonl) so the existing 126-question results
stay comparable; merge later only if wanted.

### multi_hop (the answer needs the first fact to find or interpret the second, or spans filings/sections)

1. Cross-filing chains: "Which company had the larger revenue in its latest 10-K, and by how much did
   that company's revenue grow versus the prior year?"
2. Derived arithmetic across sections: operating margin = operating income / revenue, both from Item 8.
   Gold is computed and checked against XBRL.
3. Segment vs total: "What share of Meta's revenue came from Reality Labs?" (segment note + income
   statement). This also exercises the segment-qualifier routing fixed for s17.
4. Cause lookups: "Revenue grew in fiscal YYYY; which products or segments did the filing say drove it,
   and by how much?" (MD&A narrative plus table).
5. Bridge questions: "The company acquired X; what was the purchase price, and how was it allocated to
   goodwill?"
6. Exception questions: "Which of the company's reportable segments had an operating loss?"

### comparison (beyond headcount)

1. Revenue, operating income, net income, R&D expense, capex across two companies in the same fiscal year.
2. Same company across three years with a direction change ("did growth accelerate or slow?").
3. Ratios rather than levels: gross margin, operating margin, R&D as % of revenue.
4. Segment comparisons within one company ("which segment grew faster, and by how much?").
5. Comparisons whose answer is "about the same" within rounding, to test hedging.
6. Comparisons across different fiscal calendars (NVIDIA, Walmart, Apple), where the question must name the periods.

## Rules for writing

- Every gold span is a full sentence or a full table row with its label; duplicate occurrences are recorded
  as alternates (the builder now does this automatically).
- Name the fiscal year in every question.
- Gold answers list every required part explicitly, so the deterministic completeness check can use them.
- Include 2-3 unanswerable variants (a comparison where one company is not in the corpus).
- Audit results by hand as well as by judge: the local 4B judge is lenient on incomplete answers.

## Cost and order

- Build + edgarproof eval check-dataset: minutes, CPU only.
- Retrieval eval on the hard set: minutes.
- Generation with the local 4B model: about 2.5 minutes per question, so about 24 questions is about 1 hour,
  plus a strict re-judge (about 10 s per question). Run only when no other eval is using llama-server.
