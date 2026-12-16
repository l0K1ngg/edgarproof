# Strict review: what stands between EdgarProof and "HelloGitHub-worthy, 100+ stars"

Ranked by how much each one hurts. "Owner" means it cannot be done from the box.

1. **Not public, so nothing is verifiable (owner).** No GitHub URL, the CI badge is a placeholder, there is no v0.1.0
   tag or release notes. Reviewers and HelloGitHub look at a live repository with a green CI run first.
2. **No result from a strong model (owner: needs an LLM key).** The only generation numbers come from a 4B model that
   also judges itself: 62% correct on answerable questions, 38% false abstentions, comparison 2/8. Even if the design
   is sound, a reviewer reads these as "does not work well". A run with a frontier or DeepSeek-class model, with a
   second judge, is the single biggest credibility gain. The v2 and v3 runs on the local model (planner, prompt and evidence
   fixes) are done: audited 40/50 (v2) and 42/50 (v3), audits by an AI agent, not a human. The harder set
   (28 questions, AI-authored) gets 20/28 audited.
3. **Single annotator on the golden set.** The prose questions have one author. A second annotator pass is being done
   by another agent; agreement numbers should go into eval/results/README.md.
4. **Install friction (owner for PyPI).** Not on PyPI, so no "pip install edgarproof" or "uvx edgarproof". First run
   needs a clone, uv, a real SEC User-Agent and a 65 MB model download.
5. **No hosted demo or pre-built index.** Most 100+ star RAG repositories let you try something in a browser. A small
   Space over the 20-company index would need an LLM key and hosting.
6. **Slow local path.** About 2 minutes per question on CPU. The GIF is sped up 1.5x; say so (the caption says it is a
   real run). Better with a hosted model.
7. **Narrow scope.** 20 large caps, 10-K only, first-reported XBRL values. Fine for a v0.1 if stated, which the README does.
8. **Corpus index needs a targeted re-index.** The PEP and INTC Item 8 fix is in the parser; run
   edgarproof ingest PEP INTC --years 3 --no-facts later (incremental). Gold spans are character offsets, so the
   golden set is unaffected, but Item labels in retrieval reports for those two companies will change.
9. **Discoverability.** Needs a short write-up in Chinese and English with the ablation findings (the negative results
   are the interesting part) and the launch posts in docs/launch/posts.md.
10. **Name and metadata.** "EdgarProof" is free on PyPI and GitHub as of the last check; package keywords no longer say GraphRAG.

## Fixed in this pass (cheap ones)

- Parser: PepsiCo and Intel financial statements are now Item 8 (tests; most other filings unchanged).
- SEC User-Agent has no default and placeholders are rejected with a help message.
- Evidence text for XBRL facts says the value is as first reported; docs say the same.
- README: GIF first, comparison table; docs/examples.md with real outputs; issue and PR templates; CHANGELOG.
- Removed the misleading "graphrag" package keyword.
