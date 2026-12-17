"""Command-line interface: ``edgarproof ingest``, ``edgarproof search``, ..."""

from __future__ import annotations

import contextlib
import json
import shutil
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from edgarproof import __version__
from edgarproof.config import Settings
from edgarproof.corpus import PRESETS
from edgarproof.errors import EdgarProofError

if TYPE_CHECKING:  # heavy modules are imported lazily inside commands (fast --help)
    from edgarproof.agent.result import RunResult
    from edgarproof.ingestion.pipeline import IngestStats
    from edgarproof.retrieval.hybrid import HybridRetriever, RetrievalMode

app = typer.Typer(
    name="edgarproof",
    help="Auditable agentic RAG over SEC 10-K filings (verified claims, span citations).",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _settings(ctx: typer.Context) -> Settings:
    obj = ctx.find_root().obj
    return obj if isinstance(obj, Settings) else Settings()


@app.callback()
def main(
    ctx: typer.Context,
    data_dir: Annotated[
        Path | None, typer.Option(help="Data directory (default: $EDGARPROOF_DATA_DIR or ./data).")
    ] = None,
) -> None:
    settings = Settings()
    if data_dir is not None:
        settings = settings.model_copy(update={"data_dir": data_dir})
    ctx.obj = settings


def _require_extra(extra: str, *modules: str) -> None:
    import importlib.util

    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        hint = f"pip install 'edgarproof[{extra}]'"
        raise _fail(EdgarProofError(f"Missing {', '.join(missing)}. Install the extra: {hint}"))


def _fail(exc: Exception) -> typer.Exit:
    console.print(f"[bold red]error:[/] {escape(str(exc))}")
    return typer.Exit(code=1)


def _print_stats(stats: IngestStats, chunks: int) -> None:

    table = Table(title="Ingest summary", show_header=False)
    table.add_row("filings processed", str(stats.filings))
    table.add_row("sections found", str(stats.sections))
    table.add_row("sections new/changed", str(stats.changed_sections))
    table.add_row("chunks (re)indexed", str(stats.nodes_written))
    table.add_row("stale sections removed", str(stats.removed_sections))
    table.add_row("chunks in index", str(chunks))
    if stats.skipped:
        table.add_row("skipped (no Items parsed)", ", ".join(stats.skipped))
    console.print(table)


def _resolve_tickers(
    tickers: list[str] | None, tickers_opt: str | None, preset: str | None
) -> list[str]:
    wanted = [t.upper() for t in tickers or []]
    if tickers_opt:
        wanted += [t.strip().upper() for t in tickers_opt.split(",") if t.strip()]
    if preset:
        if preset not in PRESETS:
            raise _fail(EdgarProofError(f"Unknown preset {preset!r}; choose from {list(PRESETS)}"))
        wanted += list(PRESETS[preset])
    wanted = list(dict.fromkeys(wanted))
    if not wanted:
        raise _fail(EdgarProofError("Give tickers as arguments, --tickers or --preset."))
    return wanted


def _reset(settings: Settings) -> None:
    if settings.index_dir.exists():
        shutil.rmtree(settings.index_dir)


@app.command()
def ingest(
    ctx: typer.Context,
    tickers: Annotated[
        list[str] | None, typer.Argument(help="Tickers, e.g. AAPL MSFT.", show_default=False)
    ] = None,
    tickers_opt: Annotated[
        str | None, typer.Option("--tickers", help="Comma-separated tickers, e.g. AAPL,MSFT.")
    ] = None,
    preset: Annotated[
        str | None, typer.Option(help=f"Built-in corpus: {', '.join(PRESETS)}.")
    ] = None,
    years: Annotated[
        int, typer.Option("--years", "--limit", min=1, help="Most recent N annual filings each.")
    ] = 1,
    form: Annotated[str, typer.Option(help="Form type.")] = "10-K",
    rebuild: Annotated[bool, typer.Option(help="Delete the index first.")] = False,
    facts: Annotated[
        bool, typer.Option(help="Also sync XBRL financial facts (1 request per company).")
    ] = True,
) -> None:
    """Download filings from SEC EDGAR and index them incrementally."""
    from edgarproof.ingestion.pipeline import FilingSource, IngestStats
    from edgarproof.services import make_edgar_client, make_ingestor, open_facts, open_store

    settings = _settings(ctx)
    if form.upper() != "10-K":
        raise _fail(EdgarProofError("Only 10-K section parsing is supported in this release."))
    wanted = _resolve_tickers(tickers, tickers_opt, preset)
    try:
        if rebuild:
            _reset(settings)
        store = open_store(settings)
        ingestor = make_ingestor(settings, store)
        total = IngestStats()
        with contextlib.ExitStack() as stack:
            edgar = stack.enter_context(make_edgar_client(settings))
            facts_store = stack.enter_context(open_facts(settings)) if facts else None
            for ticker in wanted:
                try:
                    refs = edgar.list_filings(ticker, forms=(form.upper(),), limit=years)
                    if not refs:
                        console.print(f"[yellow]{ticker}: no {form} filings found in EDGAR[/]")
                        total.skipped.append(ticker)
                    if facts_store is not None and refs:
                        n = facts_store.sync(edgar, ticker)
                        console.print(f"[cyan]{ticker}[/] XBRL: {n} annual facts")
                    for ref in refs:
                        html = edgar.download(ref)
                        source = FilingSource.from_ref(ref, html)
                        stats = ingestor.ingest_html(html, source)
                        total.merge(stats)
                        console.print(
                            f"[cyan]{ref.ticker}[/] {ref.form} FY{source.fiscal_year} "
                            f"filed {ref.filing_date}: {stats.sections} Items, "
                            f"{stats.changed_sections} new/changed"
                        )
                except EdgarProofError as exc:  # keep going; report at the end
                    console.print(f"[yellow]{ticker}: {exc}[/]")
                    total.skipped.append(ticker)
                ingestor.finalize()  # persist per ticker so long runs are resumable
            console.print(f"[dim]SEC network requests: {edgar.network_requests}[/]")
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    _print_stats(total, len(store))


@app.command("ingest-file")
def ingest_file(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="10-K HTML file.")],
    ticker: Annotated[str, typer.Option(help="Ticker symbol.")],
    fiscal_year: Annotated[int, typer.Option(help="Fiscal year.")],
    company: Annotated[str, typer.Option(help="Company name.")] = "",
    accession: Annotated[str, typer.Option(help="Accession number or other unique id.")] = "",
    source_url: Annotated[str, typer.Option(help="Original URL for citations.")] = "",
) -> None:
    """Index a local 10-K HTML file (offline)."""
    from edgarproof.ingestion.pipeline import FilingSource
    from edgarproof.services import make_ingestor, open_store

    settings = _settings(ctx)
    source = FilingSource(
        ticker=ticker.upper(),
        company=company or ticker.upper(),
        form="10-K",
        fiscal_year=fiscal_year,
        accession=accession or f"local-{ticker.upper()}-{fiscal_year}",
        source_url=source_url or path.resolve().as_uri(),
    )
    try:
        store = open_store(settings)
        ingestor = make_ingestor(settings, store)
        stats = ingestor.ingest_html(path.read_text(encoding="utf-8", errors="replace"), source)
        ingestor.finalize()
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    _print_stats(stats, len(store))


@app.command()
def search(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="Natural-language query.")],
    ticker: Annotated[list[str] | None, typer.Option("--ticker", "-t")] = None,
    year: Annotated[list[int] | None, typer.Option("--year", "-y", help="Fiscal year.")] = None,
    item: Annotated[
        list[str] | None, typer.Option("--item", "-i", help="10-K Item, e.g. 1A.")
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1)] = 5,
    mode: Annotated[str, typer.Option(help="hybrid | vector | bm25")] = "hybrid",
    rerank: Annotated[bool, typer.Option(help="Cross-encoder rerank (downloads a model).")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Hybrid search with citations."""
    from edgarproof.retrieval.filters import SearchFilters
    from edgarproof.services import make_retriever, open_store

    settings = _settings(ctx)
    if mode not in ("hybrid", "vector", "bm25"):
        raise _fail(EdgarProofError(f"Unknown mode {mode!r}"))
    retrieval_mode: RetrievalMode = mode  # type: ignore[assignment]
    filters = SearchFilters(tickers=ticker or (), fiscal_years=year or (), items=item or ())
    try:
        store = open_store(settings)
        if not len(store):
            raise EdgarProofError("Index is empty. Run 'edgarproof ingest AAPL' first.")
        retriever = make_retriever(settings, store, mode=retrieval_mode, top_k=top_k, rerank=rerank)
        hits = retriever.search(query, filters=filters)
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    if as_json:
        typer.echo(json.dumps([h.model_dump() for h in hits], indent=2))
        return
    if not hits:
        console.print("[yellow]No results.[/]")
    for h in hits:
        signals = f"vec#{h.vector_rank or '-'} bm25#{h.bm25_rank or '-'}"
        if h.rerank_score is not None:
            signals += f" rerank={h.rerank_score:.3f}"
        snippet = h.text[:400].replace("\n", " ") + ("..." if len(h.text) > 400 else "")
        console.print(
            Panel(
                snippet,
                title=f"#{h.rank} {h.citation}  {h.item_title}",
                subtitle=f"{signals} | {h.source_url}",
                title_align="left",
            )
        )


@app.command()
def stats(ctx: typer.Context) -> None:
    """Show what is in the local index."""
    from edgarproof.services import open_store

    try:
        store = open_store(_settings(ctx))
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    typer.echo(json.dumps(store.stats(), indent=2))


@app.command()
def config(ctx: typer.Context) -> None:
    """Print the effective configuration (secrets masked)."""
    settings = _settings(ctx)
    data = settings.model_dump(mode="json")
    if data.get("llm_api_key"):
        data["llm_api_key"] = "***"
    typer.echo(json.dumps(data, indent=2))


@app.command()
def version() -> None:
    """Print the EdgarProof version."""
    typer.echo(__version__)


def _print_agent_result(result: RunResult, as_json: bool) -> None:
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    for line in result.trace:
        console.print(f"[dim]- {line}[/]")
    thread_id = result.thread_id
    if result.pending_review is not None:
        pending = result.pending_review
        table = Table(title="Human review required", show_lines=True)
        table.add_column("#")
        table.add_column("claim")
        table.add_column("verified")
        checks = {c["claim"]: c for c in pending.get("checks", [])}
        for i, c in enumerate(pending.get("claims", [])):
            chk = checks.get(i)
            verdict = "yes" if chk and chk["supported"] else f"NO: {chk['reason'] if chk else ''}"
            table.add_row(str(i), f"{c['text']} {c['citations']}", verdict)
        console.print(table)
        console.print(
            f"Resume with: [bold]edgarproof resume {thread_id} --action approve|reject|edit[/]"
        )
        return
    console.print(Panel(result.answer, title=f"Answer ({result.status})", title_align="left"))
    cited = {cid for c in result.claims for cid in c["citations"]}
    for i, ev in enumerate(result.evidence):
        cid = f"E{i + 1}"
        if cid in cited:
            console.print(
                f"[bold]{cid}[/] {ev['ticker']} 10-K FY{ev['fiscal_year']} Item {ev['item']} "
                f"chars {ev['char_start']}-{ev['char_end']}  {ev['source_url']}"
            )
    s = result.stats
    cost = f", cost ${s.cost_usd:.4f}" if s.cost_usd is not None else ""
    approx = "~" if s.tokens_estimated else ""
    console.print(
        f"[dim]thread {thread_id} | {s.latency_ms / 1000:.1f}s | LLM calls {s.llm_calls} | "
        f"tokens {approx}{s.prompt_tokens}+{approx}{s.completion_tokens}{cost}[/]"
    )


@app.command()
def ask(
    ctx: typer.Context,
    question: Annotated[str, typer.Argument(help="Research question.")],
    review: Annotated[
        str | None, typer.Option(help="Human review: never | on_failure | always.")
    ] = None,
    rerank: Annotated[bool, typer.Option(help="Cross-encoder rerank in retrieval.")] = False,
    thread: Annotated[str | None, typer.Option(help="Thread id (for resume).")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Answer a question with the LangGraph agent (needs EDGARPROOF_LLM_*)."""
    from edgarproof.agent.checkpoint import open_checkpointer
    from edgarproof.services import make_agent, open_facts, open_store

    settings = _settings(ctx)
    if review not in (None, "never", "on_failure", "always"):
        raise _fail(EdgarProofError(f"Unknown review policy {review!r}"))
    thread_id = thread or uuid.uuid4().hex[:12]
    try:
        store = open_store(settings)
        if not len(store):
            raise EdgarProofError("Index is empty. Run 'edgarproof ingest AAPL' first.")
        with (
            open_checkpointer(settings.checkpoint_path) as checkpointer,
            open_facts(settings) as facts,
        ):
            agent = make_agent(
                settings,
                store,
                review_policy=review,  # type: ignore[arg-type]
                rerank=rerank,
                checkpointer=checkpointer,
                facts=facts,
            )
            result = agent.invoke(question, thread_id=thread_id)
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    _print_agent_result(result, as_json)


@app.command()
def resume(
    ctx: typer.Context,
    thread_id: Annotated[str, typer.Argument(help="Thread id printed by 'edgarproof ask'.")],
    action: Annotated[str, typer.Option(help="approve | reject | edit")] = "approve",
    answer: Annotated[
        str | None, typer.Option(help="Replacement answer for --action edit.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Resume a run paused for human review."""
    from edgarproof.agent.checkpoint import open_checkpointer
    from edgarproof.services import make_agent, open_facts, open_store

    settings = _settings(ctx)
    if action not in ("approve", "reject", "edit"):
        raise _fail(EdgarProofError(f"Unknown action {action!r}"))
    decision: dict[str, Any] = {"action": action}
    if action == "edit":
        decision["answer"] = answer or ""
    try:
        store = open_store(settings)
        with (
            open_checkpointer(settings.checkpoint_path) as checkpointer,
            open_facts(settings) as facts,
        ):
            agent = make_agent(settings, store, checkpointer=checkpointer, facts=facts)
            result = agent.resume(thread_id, decision)
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    _print_agent_result(result, as_json)


@app.command()
def serve(
    ctx: typer.Context,
    host: Annotated[str, typer.Option(help="Bind address (use 0.0.0.0 in containers).")] = (
        "127.0.0.1"
    ),
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
) -> None:
    """Run the HTTP API (search, ask with SSE streaming, review/resume, /docs)."""
    _require_extra("serve", "fastapi", "uvicorn")
    import uvicorn

    from edgarproof.api.app import create_app

    settings = _settings(ctx)
    if host not in ("127.0.0.1", "localhost") and settings.api_key is None:
        console.print(
            "[yellow]warning:[/] binding to a public interface without EDGARPROOF_API_KEY; "
            "anyone who can reach this port can spend your LLM budget."
        )
    uvicorn.run(create_app(settings), host=host, port=port, log_level="info")


@app.command("mcp")
def mcp_cmd(ctx: typer.Context) -> None:
    """Run the MCP server over stdio (list_sources, search_filings, financial_facts, ask, ...)."""
    _require_extra("serve", "mcp")
    from edgarproof.api.mcp_server import build_mcp_server
    from edgarproof.api.services import AppServices

    settings = _settings(ctx)
    build_mcp_server(
        lambda: AppServices.from_settings(settings),
        reload_interval_s=settings.api_reload_interval_s,
    ).run("stdio")


facts_app = typer.Typer(help="Structured financial facts from SEC XBRL (companyfacts).")
app.add_typer(facts_app, name="facts")


@facts_app.command("sync")
def facts_sync(
    ctx: typer.Context,
    tickers: Annotated[list[str] | None, typer.Argument(show_default=False)] = None,
    preset: Annotated[str | None, typer.Option(help=f"Built-in corpus: {', '.join(PRESETS)}.")] = (
        None
    ),
) -> None:
    """Download (cached for a day, rate-limited) and store annual XBRL facts."""
    from edgarproof.services import make_edgar_client, open_facts

    settings = _settings(ctx)
    wanted = _resolve_tickers(tickers, None, preset)
    try:
        with open_facts(settings) as store, make_edgar_client(settings) as edgar:
            for ticker in wanted:
                try:
                    console.print(f"[cyan]{ticker}[/]: {store.sync(edgar, ticker)} annual facts")
                except EdgarProofError as exc:
                    console.print(f"[yellow]{ticker}: {exc}[/]")
            console.print(
                f"[dim]{store.count()} facts stored; SEC requests: {edgar.network_requests}[/]"
            )
    except EdgarProofError as exc:
        raise _fail(exc) from exc


@facts_app.command("get")
def facts_get(
    ctx: typer.Context,
    ticker: Annotated[str, typer.Argument(help="Ticker, e.g. AAPL.")],
    metric: Annotated[
        str, typer.Argument(help="Metric (revenue, net_income, ...) or XBRL concept.")
    ],
    year: Annotated[list[int] | None, typer.Option("--year", "-y", help="Fiscal year.")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Look up a metric with provenance. 'edgarproof facts metrics' lists the metric names."""
    from edgarproof.services import open_facts

    with open_facts(_settings(ctx)) as store:
        found = store.lookup(ticker, metric, year or [])
    if as_json:
        typer.echo(json.dumps([f.to_dict() for f in found], indent=2))
        return
    if not found:
        raise _fail(
            EdgarProofError(
                f"No {metric!r} facts for {ticker.upper()}; run 'edgarproof facts sync'."
            )
        )
    table = Table("FY", "Value", "Concept", "Period", "Accession")
    for f in found:
        table.add_row(str(f.fiscal_year), f.display, f.concept, f.period, f.accession)
    console.print(table)


@facts_app.command("metrics")
def facts_metrics() -> None:
    """List friendly metric names and the XBRL concepts they map to."""
    from edgarproof.facts import METRICS

    for name, concepts in METRICS.items():
        typer.echo(f"{name}: {', '.join(concepts)}")


@facts_app.command("concepts")
def facts_concepts(
    ctx: typer.Context,
    ticker: Annotated[str, typer.Argument()],
    query: Annotated[str, typer.Argument(help="Substring of a concept name or label.")],
) -> None:
    """Find XBRL concepts a company reports."""
    from edgarproof.services import open_facts

    with open_facts(_settings(ctx)) as store:
        for concept, label in store.search_concepts(ticker, query):
            typer.echo(f"{concept}	{label}")


eval_app = typer.Typer(help="Evaluation: golden set checks, retrieval and generation metrics.")
app.add_typer(eval_app, name="eval")
DEFAULT_DATASET = Path("eval/datasets/golden.jsonl")
DEFAULT_RESULTS = Path("eval/results")
ALL_MODES = ("bm25", "vector", "hybrid", "hybrid+rerank")


@eval_app.command("check-dataset")
def eval_check_dataset(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Option(help="Golden JSONL.")] = DEFAULT_DATASET,
) -> None:
    """Verify every gold span against the saved filing text."""
    from edgarproof.eval.dataset import load_dataset, verify_dataset

    settings = _settings(ctx)
    questions = load_dataset(dataset)
    problems = verify_dataset(questions, settings.filings_dir)
    counts = Counter(q.type for q in questions)
    console.print(f"{len(questions)} questions: {dict(counts)}")
    for p in problems:
        console.print(f"[red]{p}[/]")
    if problems:
        raise typer.Exit(code=1)
    console.print("[green]all evidence spans verified against filing text[/]")


@eval_app.command("retrieval")
def eval_retrieval(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Option(help="Golden JSONL.")] = DEFAULT_DATASET,
    modes: Annotated[str, typer.Option(help="Comma-separated modes.")] = ",".join(ALL_MODES),
    ks: Annotated[str, typer.Option(help="Cutoffs, e.g. 5,10.")] = "5,10",
    filters: Annotated[bool, typer.Option(help="Apply gold ticker/year filters.")] = False,
    out: Annotated[Path, typer.Option(help="Results directory.")] = DEFAULT_RESULTS,
    name: Annotated[str | None, typer.Option(help="Result file stem.")] = None,
) -> None:
    """Retrieval metrics (Recall/Hit/Evidence-hit/MRR/nDCG@k) per retrieval mode."""
    from edgarproof.eval.dataset import load_dataset
    from edgarproof.eval.retrieval import evaluate_retrieval, retrieval_markdown
    from edgarproof.services import make_retriever, open_store

    settings = _settings(ctx)
    mode_list = [m.strip() for m in modes.split(",") if m.strip()]
    unknown = set(mode_list) - set(ALL_MODES)
    if unknown:
        raise _fail(EdgarProofError(f"Unknown modes: {sorted(unknown)}"))
    try:
        store = open_store(settings)
        questions = load_dataset(dataset)

        def factory(mode: str) -> HybridRetriever:
            base: RetrievalMode = "hybrid" if mode == "hybrid+rerank" else mode  # type: ignore[assignment]
            return make_retriever(
                settings, store, mode=base, top_k=10, rerank=mode == "hybrid+rerank"
            )

        results = evaluate_retrieval(
            store,
            factory,
            questions,
            mode_list,
            ks=[int(k) for k in ks.split(",")],
            use_filters=filters,
        )
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    stem = name or f"retrieval_{'filtered' if filters else 'open'}"
    results["dataset"] = str(dataset)
    results["index"] = store.stats()["filings"]
    title = f"Retrieval ({'filtered' if filters else 'open corpus'})"
    md = retrieval_markdown(results, title)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / f"{stem}.md").write_text(md)
    typer.echo(md)


@eval_app.command("generation")
def eval_generation(
    ctx: typer.Context,
    dataset: Annotated[Path, typer.Option(help="Golden JSONL.")] = DEFAULT_DATASET,
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    rerank: Annotated[bool, typer.Option(help="Rerank inside the agent.")] = False,
    out: Annotated[Path, typer.Option(help="Results directory.")] = DEFAULT_RESULTS,
    name: Annotated[str, typer.Option(help="Result file stem.")] = "generation",
    sample: Annotated[
        int | None, typer.Option(help="Deterministic stratified sample of about N questions.")
    ] = None,
    types: Annotated[
        str | None, typer.Option(help="Comma-separated question types to keep.")
    ] = None,
    facts: Annotated[
        bool, typer.Option(help="Give the agent the XBRL facts tool (--no-facts: text only).")
    ] = True,
    resume: Annotated[
        bool,
        typer.Option(help="Continue from <name>.progress.jsonl; finished questions are kept."),
    ] = False,
    question_timeout_s: Annotated[
        float | None,
        typer.Option(help="Wall-clock budget per question; an overrun becomes an error row."),
    ] = None,
) -> None:
    """End-to-end agent eval with an LLM judge (needs EDGARPROOF_LLM_*)."""
    from contextlib import nullcontext

    from edgarproof.eval.dataset import load_dataset
    from edgarproof.eval.generation import (
        evaluate_generation,
        generation_markdown,
        load_resume_rows,
        stratified_sample,
    )
    from edgarproof.models import build_llm
    from edgarproof.services import make_agent, open_facts, open_store

    settings = _settings(ctx)
    try:
        store = open_store(settings)
        questions = load_dataset(dataset)
        if sample is not None:
            questions = stratified_sample(questions, sample)
        if types:
            keep = {t.strip() for t in types.split(",")}
            questions = [q for q in questions if q.type in keep]
        questions = questions[:limit]
        out.mkdir(parents=True, exist_ok=True)
        progress = out / f"{name}.progress.jsonl"
        done = load_resume_rows(progress, out / f"{name}.json") if resume else {}
        # Rewrite the file with the kept rows so it always matches what has been finished.
        progress.write_text("".join(json.dumps(r, default=str) + "\n" for r in done.values()))
        if done:
            typer.echo(f"resuming: {len(done)} of {len(questions)} questions already done")

        def on_row(row: dict[str, object]) -> None:
            with progress.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")

        with open_facts(settings) if facts else nullcontext() as facts_store:
            agent = make_agent(
                settings, store, review_policy="never", rerank=rerank, facts=facts_store
            )
            results = evaluate_generation(
                agent,
                build_llm(settings),
                questions,
                on_row=on_row,
                done=done,
                question_timeout_s=question_timeout_s,
            )
        progress.unlink()
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    results["model"] = settings.llm_model
    results["facts_tool"] = facts
    results["question_ids"] = [q.id for q in questions]
    md = generation_markdown(results, f"Generation ({settings.llm_model})")
    (out / f"{name}.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    (out / f"{name}.md").write_text(md)
    typer.echo(md)


@eval_app.command("rescore")
def eval_rescore(
    path: Annotated[Path, typer.Argument(help="A generation results .json file.")],
) -> None:
    """Re-score saved generation results offline (deterministic rules, no LLM calls)."""
    from edgarproof.eval.generation import (
        generation_markdown,
        rescore_rows,
        summarize_generation,
    )

    results = json.loads(path.read_text(encoding="utf-8"))
    rows = rescore_rows(results["per_question"])
    results["per_question"] = rows
    results["summary"] = summarize_generation(rows)
    md = generation_markdown(results, f"Generation ({results['model']})")
    path.write_text(json.dumps(results, indent=2, default=str) + "\n")
    path.with_suffix(".md").write_text(md)
    typer.echo(md)


@eval_app.command("rejudge")
def eval_rejudge(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(help="A generation results .json file.")],
    dataset: Annotated[Path, typer.Option(help="Golden JSONL.")] = DEFAULT_DATASET,
    out: Annotated[
        Path | None, typer.Option(help="Where to write; default <name>_strict.json next to it.")
    ] = None,
) -> None:
    """Re-judge saved answers with the strict rubric and the completeness check (no agent re-run).

    The original scores are kept in each row as "correct_original" and in the output as
    "summary_original".
    """
    from edgarproof.eval.dataset import load_dataset
    from edgarproof.eval.generation import generation_markdown, rejudge_rows, summarize_generation
    from edgarproof.models import build_llm

    results = json.loads(path.read_text(encoding="utf-8"))
    gold = {q.id: q for q in load_dataset(dataset)}
    try:
        rows = rejudge_rows(results["per_question"], gold, build_llm(_settings(ctx)))
    except EdgarProofError as exc:
        raise _fail(exc) from exc
    strict = {
        **results,
        "summary_original": results["summary"],
        "judge": "strict rubric + deterministic completeness check",
        "per_question": rows,
        "summary": summarize_generation(rows),
    }
    target = out or path.with_name(path.stem + "_strict.json")
    target.write_text(json.dumps(strict, indent=2, default=str) + "\n")
    md = generation_markdown(strict, f"Generation, strict re-judge ({results['model']})")
    target.with_suffix(".md").write_text(md)
    typer.echo(md)


if __name__ == "__main__":  # pragma: no cover
    app()
