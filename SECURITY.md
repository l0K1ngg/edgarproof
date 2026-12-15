# Security policy

## Reporting a vulnerability

Please do **not** open a public issue. Use GitHub's private vulnerability reporting
("Security" tab, then "Report a vulnerability"). You should get a reply within 7 days.

## Scope and threat model

EdgarProof runs LLM agents over **untrusted documents** (public filings) and can be exposed
over HTTP and MCP. What is in place:

| Risk | Mitigation |
| --- | --- |
| Prompt injection via retrieved text | Evidence is fenced in `<evidence>` tags and declared untrusted in every prompt. Each claim must cite evidence ids and pass a separate verifier. Invalid citations are rejected without an LLM call. |
| Filter or SQL injection into the vector store | Filter keys are whitelisted and values escaped (`edgarproof.indexing.vectors.filters_to_sql`, tested) |
| Unauthenticated use of the API (LLM spend) | Binds to loopback by default; `EDGARPROOF_API_KEY` bearer auth with constant-time comparison; warning when binding publicly without a key |
| Oversized inputs | Question length cap, `top_k` and filter list bounds, thread id pattern |
| Secret leakage | Secrets are `SecretStr`, masked by `edgarproof config`, never logged; `.env` is git- and docker-ignored |
| Container | Non-root user, no build tools in the runtime image, data in a volume |
| SEC fair access | Contact User-Agent required, client-side rate limit hard-capped at 10 req/s, disk cache |

Known gaps: no built-in rate limiting or per-user budgets (use a reverse proxy), and no
sandboxing beyond the above for the LLM provider you configure.
