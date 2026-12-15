"""Render a real ``edgarproof search`` run to an SVG screenshot for the README.

Usage (needs a built index, e.g. after ``edgarproof ingest MSFT --years 1``)::

    uv run python scripts/render_demo_svg.py docs/assets/search-demo.svg
"""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from edgarproof import cli

ARGS = [
    "search",
    "How much did Microsoft Cloud revenue grow, and what drove it?",
    "--ticker",
    "MSFT",
    "--year",
    "2025",
    "--item",
    "7",
    "--top-k",
    "2",
]


def main(out: Path) -> None:
    cli.console = Console(record=True, width=96, force_terminal=True)
    result = CliRunner().invoke(cli.app, ARGS)
    if result.exit_code != 0:
        raise SystemExit(result.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cli.console.save_svg(str(out), title="edgarproof " + " ".join(ARGS[:1]) + ' "…" -t MSFT -i 7')
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/assets/search-demo.svg"))
