# Demo assets plan

What exists, and what still needs to be recorded.

| Asset | Status | How |
| --- | --- | --- |
| `docs/assets/search-demo.svg`: real `edgarproof search` output with span citations | done | `uv run python scripts/render_demo_svg.py` (Rich SVG export from the real index) |
| Terminal cast of `edgarproof ask`: plan, retrieve, verify, cited answer with cost line | **needs an LLM key** | `asciinema rec docs/assets/ask.cast -c 'edgarproof ask "How did Tesla deliveries change from 2024 to 2025?"'`, then `agg ask.cast ask.gif --theme monokai --speed 1.5`. Keep it under 30 s. |
| Review flow cast: a run pauses (unsupported claim), then `edgarproof resume ... --action edit` | **needs an LLM key** | Same tooling; use `--review always` to force the pause |
| API screenshot of `/docs` and an SSE stream in a terminal | can be done now | `edgarproof serve` + `curl -N .../v1/ask/stream` (needs a key for real events) |
| MCP in Claude Desktop or Cursor: a `search_filings` call with citations | needs a desktop client | Screenshot after adding the config from docs/api.md |

The README's first screen should show the ask GIF once it exists, with the search SVG as the
fallback until then.
