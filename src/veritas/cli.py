"""Command-line interface: ``veritas ingest``, ``veritas search``, ..."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from veritas import __version__
from veritas.config import Settings
from veritas.errors import VeritasError
from veritas.ingestion.pipeline import FilingSource, IngestStats
from veritas.retrieval.filters import SearchFilters
from veritas.retrieval.hybrid import RetrievalMode
from veritas.services import make_edgar_client, make_ingestor, make_retriever, open_store

app = typer.Typer(
    name="veritas",
    help="Auditable, evaluable Agentic GraphRAG over SEC filings.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _settings(ctx: typer.Context) -> Settings:
    obj = ctx.obj
    assert isinstance(obj, Settings)
    return obj


@app.callback()
def main(
    ctx: typer.Context,
    data_dir: Annotated[
        Path | None, typer.Option(help="Data directory (default: $VERITAS_DATA_DIR or ./data).")
    ] = None,
) -> None:
    settings = Settings()
    if data_dir is not None:
        settings = settings.model_copy(update={"data_dir": data_dir})
    ctx.obj = settings


def _fail(exc: Exception) -> typer.Exit:
    console.print(f"[bold red]error:[/] {exc}")
    return typer.Exit(code=1)


def _print_stats(stats: IngestStats, chunks: int) -> None:
    table = Table(title="Ingest summary", show_header=False)
    table.add_row("filings processed", str(stats.filings))
    table.add_row("sections found", str(stats.sections))
    table.add_row("sections new/changed", str(stats.changed_sections))
    table.add_row("chunks (re)indexed", str(stats.nodes_written))
    table.add_row("chunks in index", str(chunks))
    if stats.skipped:
        table.add_row("skipped (no Items parsed)", ", ".join(stats.skipped))
    console.print(table)


def _reset(settings: Settings) -> None:
    if settings.index_dir.exists():
        shutil.rmtree(settings.index_dir)


@app.command()
def ingest(
    ctx: typer.Context,
    tickers: Annotated[list[str], typer.Argument(help="Tickers, e.g. AAPL MSFT.")],
    form: Annotated[str, typer.Option(help="Form type.")] = "10-K",
    limit: Annotated[int, typer.Option(min=1, help="Most recent N filings per ticker.")] = 1,
    rebuild: Annotated[bool, typer.Option(help="Delete the index first.")] = False,
) -> None:
    """Download filings from SEC EDGAR and index them incrementally."""
    settings = _settings(ctx)
    if form.upper() != "10-K":
        raise _fail(VeritasError("Only 10-K section parsing is supported in this release."))
    try:
        if rebuild:
            _reset(settings)
        store = open_store(settings)
        ingestor = make_ingestor(settings, store)
        total = IngestStats()
        with make_edgar_client(settings) as edgar:
            for ticker in tickers:
                for ref in edgar.list_filings(ticker, forms=(form.upper(),), limit=limit):
                    console.print(
                        f"[cyan]{ref.ticker}[/] {ref.form} FY{ref.fiscal_year} "
                        f"filed {ref.filing_date} -> {ref.url}"
                    )
                    html = edgar.download(ref)
                    total.merge(ingestor.ingest_html(html, FilingSource.from_ref(ref)))
            console.print(f"[dim]SEC network requests: {edgar.network_requests}[/]")
        ingestor.finalize()
    except VeritasError as exc:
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
    except VeritasError as exc:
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
    settings = _settings(ctx)
    if mode not in ("hybrid", "vector", "bm25"):
        raise _fail(VeritasError(f"Unknown mode {mode!r}"))
    retrieval_mode: RetrievalMode = mode  # type: ignore[assignment]
    filters = SearchFilters(tickers=ticker or (), fiscal_years=year or (), items=item or ())
    try:
        store = open_store(settings)
        if not len(store):
            raise VeritasError("Index is empty. Run 'veritas ingest AAPL' first.")
        retriever = make_retriever(settings, store, mode=retrieval_mode, top_k=top_k, rerank=rerank)
        hits = retriever.search(query, filters=filters)
    except VeritasError as exc:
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
    try:
        store = open_store(_settings(ctx))
    except VeritasError as exc:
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
    """Print the Veritas version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
