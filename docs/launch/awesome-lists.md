# Awesome-list entries

Replace `OWNER` once the repository is public. Each list has its own rules and section names, so open
its CONTRIBUTING file first and put the entry in the closest section; the wording below is a starting point.
Do not submit before the repository has a README with a demo, a license, a passing CI badge and
at least one release tag.

## RAG lists (for example awesome-rag, Awesome-RAG)

- [EdgarProof](https://github.com/l0K1ngg/edgarproof) - Auditable agentic RAG over SEC 10-K filings: LlamaIndex hybrid retrieval, a LangGraph agent with claim-level verification, character-span citations, an XBRL facts tool and a measured ablation suite.

Short form:

- [EdgarProof](https://github.com/l0K1ngg/edgarproof) - Agentic RAG for SEC filings where every claim is verified and cited to a character span.

## LLM app collections (for example awesome-llm-apps)

Collections like this usually want a folder with a runnable app and its own README. Suggested blurb for the
list row:

- [EdgarProof: SEC 10-K research agent](https://github.com/l0K1ngg/edgarproof) - Ask questions about annual reports. Plans sub-queries, retrieves with BM25 + vectors, answers exact numbers from XBRL facts, verifies each claim, and abstains when the filings do not say. Runs with a local 4B model on CPU.

## Finance and quant lists (for example awesome-quant, awesome-fintech)

- [EdgarProof](https://github.com/l0K1ngg/edgarproof) - Question answering over SEC 10-K filings with exact XBRL financial facts (with accession and filing URL) and span-level citations. Python.

## MCP server lists (for example awesome-mcp-servers, Finance section)

Check the list's legend for the language and "local service" icons before copying.

- [l0K1ngg/edgarproof](https://github.com/l0K1ngg/edgarproof) 🐍 🏠 - MCP server for SEC 10-K research: hybrid search with character-span citations over indexed filings and an exact XBRL `financial_facts` tool. Run with `edgarproof mcp`.

## LangGraph / LlamaIndex ecosystem lists

- [EdgarProof](https://github.com/l0K1ngg/edgarproof) - A worked example of LangGraph control flow (parallel `Send` fan-out, retry-on-weak-retrieval, claim verification, `interrupt()` human review, SQLite checkpoints) over a LlamaIndex data plane, with ADRs and an ablation table.
