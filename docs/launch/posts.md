# Launch posts (drafts)

Replace OWNER with the GitHub username. The [V2] numbers are filled in from the manual audit of the second
generation run (eval/results/generation_local_v2_audit.jsonl); the local judge's own scores are higher and are shown as such. Post only after the repository is public, CI is green
and a v0.1.0 tag exists. Do not ask for upvotes or stars anywhere.

## Show HN

**Title:** Show HN: EdgarProof, SEC 10-K Q&A where every claim is verified and cited to a character span

**Body:**

I wanted a filings assistant I could audit, so I built one around three rules: every sentence in an answer is an
atomic claim that must cite evidence; a verifier checks each claim against the passages it cites and drops or
escalates the ones it cannot support; and numbers come from the filer's own XBRL data, not from reading table
text. If the filings do not say, it declines.

How it works: LlamaIndex does incremental ingestion (EDGAR to iXBRL text to Item-labelled sections) and hybrid
retrieval (BM25 + bge-small vectors, fused with RRF). A LangGraph agent plans sub-queries with filters, fans out
retrieval in parallel, grades the evidence, rewrites queries when it is weak, synthesizes claims, verifies them,
and can pause for human review with interrupt(). There is a CLI, a REST/SSE API and an MCP server.

What I measured, with the negative results left in (126 hand-checked questions over 60 10-Ks from 20 companies):
hybrid retrieval beats BM25 and dense alone (Recall@10 0.705 vs 0.560 / 0.582); rendering tables as markdown made it
worse; a cross-encoder reranker helps numeric questions and hurts comparison questions; text retrieval alone
reaches only 0.46 recall on numeric questions, which is why the XBRL tool exists.

Generation results so far are from a small local model only (Qwen3-4B Q4_K_M, CPU, 50 sampled questions, judged
by the same model): numeric 9/9, trap questions 8/8 declined, but comparison questions 2/8 and 38% false
abstentions on answerable ones. [V2: after planner and prompt fixes, a manual audit of the same 50 questions gives 40/50 (80%), up from 32/50 (64%); false abstentions fell from 16/42 to 4/42. The local judge scored the second run 43/50 (86%), but it is lenient: it credited five incomplete answers, so I quote the audited number. A stricter re-judge gives 38/50 (76%). One regression: a segment question was answered with the company total; the planner now sends segment questions to text search.]. [V3: a third run on the edited golden set, with that fix, gets 42/50 (84%) in an audit done by an AI agent (not a human); the local judge and a strict re-judge both give 41/50. The segment question is now answered with the Reality Labs loss and is correct. Seven of the 50 questions were edited after the second run, so the runs are not strictly comparable; on the other 43 the audit gives 34 then 36. Comparisons are still weak (3/8).] I have not yet run a
frontier model, so please treat these as a floor.

Limits I know about: single annotator for the prose questions, 10-K only (no 10-Q/8-K), first-reported XBRL values
(restatements are not applied), 20 large-cap companies.

Code, ADRs and all result files: https://github.com/l0K1ngg/edgarproof

## r/LocalLLaMA

**Title:** I ran a verified-citation RAG agent for SEC filings on a 4B model, CPU only. Here are the honest numbers

**Body:**

Setup: Qwen3-4B-Instruct-2507 Q4_K_M on llama.cpp's llama-server, 8 vCPUs, no GPU, 16k context. The agent plans,
retrieves (hybrid BM25 + bge-small), synthesizes cited claims, verifies each claim, and abstains when the filings
do not support an answer.

Speed on that box: about 130 tokens/s prompt processing and 10 tokens/s generation, about 8k prompt tokens and 4
calls per question, so roughly 2 minutes a question. It is a patient setup, not an interactive one.

What a 4B model can and cannot do here (50 questions, stratified sample of 126; judged by the same model, so the
judge is lenient; numeric questions are scored by exact value match instead):

| Type | Correct |
| --- | ---: |
| numeric (XBRL facts tool) | 9/9 |
| unanswerable (should decline) | 8/8 |
| single-hop | 11/17 |
| multi-hop | 4/8 |
| comparison | 2/8 |

Without the XBRL tool the same model gets 6/9 on the numeric questions, takes four times as long and uses five
times the tokens. Most failures were abstentions: the model refuses when one part of a question is missing. I
changed the prompts so it answers the parts it can and says what is missing. [V2: audited by reading every answer against the gold answer and the filing, the second run gets 40/50 (80%) vs 32/50 (64%) before, and false abstentions drop from 16/42 to 4/42. By type (audited, before -> after): single-hop 11 -> 15 of 17, multi-hop 2 -> 5 of 8, comparison 2 -> 3 of 8, numeric 9/9, unanswerable 8/8. The same-model judge said 34/50 -> 43/50, but it accepted five answers that left out part of the question. A stricter rubric plus a check that every gold figure appears in the answer gives 33/50 -> 38/50. The cost: answers got longer and claim support fell from 93% to 83%, and mean latency rose from 122 s to 157 s.] [V3: audited the same way (by an AI agent, not a human), the third run gets 42/50 (84%); judge and strict re-judge 41/50. By type (audited): single-hop 15/17, multi-hop 7/8, comparison 3/8, numeric 9/9, unanswerable 8/8. False abstentions 2/42. Seven sampled questions were edited in the golden set after the second run; on the other 43 the audit gives 34/43 -> 36/43. A separate harder set of 28 questions (eval/datasets/golden_hard.jsonl, AI-authored) exists but has no generation results yet.]

Things that surprised me: a 1,500-character cut-off on each passage dropped the answer in 23% of the cases where
the right chunk had been retrieved (chunks are about 2,200 characters); and truncating evidence to the first N items
silently dropped the second company in comparison questions.

Everything is reproducible with one script per run, with resume and a watchdog for llama-server stalls. Repo:
https://github.com/l0K1ngg/edgarproof. Happy to take suggestions for a better small model for structured JSON output.
