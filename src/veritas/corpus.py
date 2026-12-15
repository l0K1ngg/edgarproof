"""Built-in corpus presets (tickers whose 10-Ks are self-contained HTML documents).

Banks and some conglomerates file the annual report as an exhibit (EX-13), which the
10-K Item splitter does not handle yet, so they are excluded for now. As of late
2026 the ticker XOM resolves to a new holding company without 10-K history in EDGAR,
so Exxon is not in the presets.
"""

from __future__ import annotations

PRESETS: dict[str, tuple[str, ...]] = {
    "demo": ("AAPL", "MSFT"),
    "eval10": ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "KO", "JNJ", "CVX"),
    "large20": (
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "NFLX", "INTC", "AMD",
        "KO", "PEP", "JNJ", "PFE", "ORCL", "CVX", "WMT", "COST", "NKE", "DIS",
    ),
}  # fmt: skip
