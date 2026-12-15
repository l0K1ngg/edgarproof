# Golden-set second-annotator review

Review of `eval/datasets/golden.jsonl` (126 questions, 149 gold spans) by a second annotator.

**Who the annotator was (please read):** an independent *AI agent* (Grok Bot executor sub-agent), **not a human**. It was not the agent that wrote the golden set, but it is the same kind of system, so errors may be correlated with the author's. The review was **not blinded**: for most answerable questions the gold answer and span were visible while verifying. Independence therefore comes from re-checking every claim against the raw filing text (`data/filings/*.txt`) and the XBRL facts store (`data/facts.sqlite`), not from labelling the questions blind. Treat the numbers below as a consistency/QA audit, not as human inter-annotator agreement. No LLM API and no local model (llama-server) was used; checks were reads, regex searches and sqlite queries.

Files: `second_annotator.jsonl` (one row per question: `id, type, verdict, your_answer, issue, suggested_fix`, plus `alt_spans_other_filings` / `alt_spans_same_filing`), `proposed_fixes.json` (optional clean-ups; the golden set itself was **not** edited).

## Method (per question)
1. Read the question and the filters (company, fiscal year as labelled by the company).
2. Locate the support in the filing text myself and record `your_answer`.
3. Compare with the gold answer; check the gold span(s): offsets reproduce the quote exactly (126/126 questions, 149/149 spans), the quote really supports the answer, no needed hop is missing (comparison / multi-hop), units and period columns are right.
4. Numeric: gold value compared with the XBRL fact for that accession+concept (28/28 equal) and the printed row/column checked in the filing text (28/28 contain `text_value`; the value sits in the correct year column; label matches the question's metric except noted below).
5. Unanswerable: searched the corpus (20 tickers, 60 filings, no XOM/BRK/JPM filings, latest FY is 2026) and the relevant filings (iPhone unit sales, Austin/Texas, India, Instagram-only DAU, Nadella pay, PepsiCo acquisition) to confirm the answer is genuinely absent / the premise false.
6. Ambiguity: question wording vs company/year/metric/unit; whether the same sentence occurs in other years (answer invariant but chunk "equally valid") or several times in one filing.

Verdicts: **agree** (nothing to change), **minor** (answer correct and supported; span boundary, unit, wording or alternative-span issue), **disagree** (wrong answer or span), **ambiguous** (question admits more than one defensible answer).

## Results

| Type | n | agree | minor | disagree | ambiguous | strict agreement (agree only) | lenient (agree+minor) |
|---|---|---|---|---|---|---|---|
| single_hop | 53 | 38 | 15 | 0 | 0 | 71.7% | 100% |
| multi_hop | 14 | 8 | 6 | 0 | 0 | 57.1% | 100% |
| comparison | 19 | 17 | 2 | 0 | 0 | 89.5% | 100% |
| numeric | 28 | 26 | 2 | 0 | 0 | 92.9% | 100% |
| unanswerable | 12 | 12 | 0 | 0 | 0 | 100% | 100% |
| **all** | **126** | **101** | **25** | **0** | **0** | **80.2%** (95% Wilson CI 72–86%) | **100%** (CI 97–100%) |

- **Answerable vs unanswerable label agreement:** 126/126 (114 answerable, 12 unanswerable); Cohen's kappa = 1.0. This is not informative evidence of quality: there is no disagreement to estimate chance-corrected agreement from, only 12 negatives, and the review was not blinded.
- **No wrong answers and no wrong spans were found.** I did not find any question whose gold answer I would change.
- **25 minor items** (details per row in `second_annotator.jsonl`; categories overlap for m05 and r05, 25 unique questions):
  - *Year-agnostic question whose sentence is identical in other years' filings (12):* s15, s16, s19, s20, s21, s26, s31, r05, r11, r12, m05, n02. The answer is invariant, but with open (unfiltered) retrieval a hit on the other-year chunk counts as a miss, which **understates open recall@k**. Fix: credit the alternative spans, or put the fiscal year in the question.
  - *Span is a sentence fragment lacking subject/period (8):* m02, m05, m06, m08, m09, m13, c09, r05. Fix: extend to the full sentence.
  - *Table-row span without unit/header (3):* s09, s13, n03.
  - *Unit / label / wording (4):* v10 (Netflix reports in thousands; answer says millions), v04 (balance-sheet line is "TOTAL EQUITY"), r04 (undefined "WBD"), c14 (Apple full-time-equivalent vs Microsoft full-time are not the same metric; the conclusion is robust).

## Dataset-level observations (beyond individual rows)
1. **Multi-hop is really "two lookups in one filing".** All 14 multi_hop questions are conjunctions of two independent facts from the same filing; none needs cross-filing or cross-section reasoning, and 16 of their 28 spans are identical (same accession+offset) to spans of single_hop/numeric questions. The type is easy and partly redundant with single_hop.
2. **Comparison is narrow.** 17 of 19 comparison questions are headcount comparisons across years or companies (the other two: Tesla deliveries, NVIDIA revenue growth); 16 of 40 spans are shared with single_hop/numeric questions.
3. **Unanswerable is partly trivial.** 5 of 12 (u01, u04, u05, u09, u11) are decidable from metadata alone (ticker or fiscal year not in the corpus); only the false-premise and "not disclosed" items (u02, u03, u06, u07, u08, u10, u12) test grounded abstention.
4. **Numeric is a single-template set** (12 metrics, latest-year column only, one annotator). All 28 match XBRL and the printed statements. Definitions are sound (e.g. Tesla total stockholders' equity excludes noncontrolling interest; JNJ FY2025 continuing = total diluted EPS), but difficulty is low.
5. **Duplicate occurrences inside one filing:** 23 questions have the quoted text occurring more than once in the same filing (e.g. v10, n07, c09, r01, s21); only one occurrence is listed as gold. Check that the scorer matches by quote/overlap rather than exact span if you want these credited.
6. **Corpus size mismatch with earlier notes:** the corpus and facts store contain 20 tickers / 60 filings (including CVX and INTC), not the 19 companies / 57 filings quoted in earlier summaries; reconcile README/docs claims.
7. **Time-sensitive answers:** n07 (trial "currently scheduled" for Feb 2, 2026) is correct as of the filing; fine, but the question should say "according to the FY2025 10-K".

## Limitations
- Single AI reviewer, not blinded, no human adjudication; correlated-error risk with the author.
- I checked support in the filing text; I could not independently verify FY2026 figures against any external source (they exist only in the corpus).
- Quality of the item labels (e.g. `item` = 1/1A/7/8) and the answers' *wording* were only spot-checked; correctness of facts, spans and answerability was checked for every question.
