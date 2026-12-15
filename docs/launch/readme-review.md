# README review against star-heavy RAG repositories

What repositories with many stars usually have above the fold, and where EdgarProof stands.

| Practice | Status | Notes |
| --- | --- | --- |
| One-line pitch plus a terminal GIF at the very top | Done | ask.gif is the first image, with a caption saying it is a real local 4B run. |
| One-command quickstart that works without a key | Done | clone, uv sync, set the SEC User-Agent, ingest AAPL, search, facts. Needs no LLM. |
| Honest numbers in the README, not only claims | Done | Retrieval ablation and the local-model generation baseline, with their weaknesses. |
| Comparison table against the usual approach | Done (added) | Framed as a typical pattern, not named projects, so nothing in it is a claim about someone else. |
| Real example outputs | Done (added) | docs/examples.md, copied from saved result files, including a failure. |
| Architecture diagram | Done | Mermaid flow plus the module tree. |
| Badges that work | Pending | The CI badge points at OWNER and will 404 until the repository is public. |
| Install from PyPI | Pending | The package is not published; the README says so. Needs the owner's PyPI account. |
| Hosted demo (HF Space, Streamlit) | Missing | Big for stars. Needs a hosted LLM key and a pre-built index, so it is an owner decision. |
| Status honesty | Done | Pre-alpha banner lists what is built and what is not. |
| Short, scannable README | Partly | About 330 lines. The generation section is long; consider moving the per-type table to eval/results and linking. |

Changes applied in this pass: GIF first, comparison table, "four commitments" count fixed, section-layout note updated,
keywords no longer advertise GraphRAG.
