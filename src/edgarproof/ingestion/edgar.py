"""Polite SEC EDGAR client.

Follows the SEC fair-access policy
(https://www.sec.gov/os/accessing-edgar-data):

* a descriptive ``User-Agent`` with a contact email on every request;
* client-side rate limiting, hard-capped at 10 requests/second;
* an on-disk cache so repeated runs do not re-download immutable filings;
* exponential back-off on 429/5xx.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import httpx

from edgarproof.config import SEC_MAX_RPS
from edgarproof.errors import EdgarError

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{document}"

#: Index-like resources change daily; filings themselves are immutable.
METADATA_TTL_S = 24 * 3600.0


def fiscal_year_for(period_end: str) -> int:
    """Fiscal year of a period ending on ``period_end`` (ISO date).

    Fiscal years ending in January (common for retailers) are attributed to the
    previous calendar year. Shared by the text index and the XBRL facts store.
    """
    year, month = int(period_end[:4]), int(period_end[5:7])
    return year - 1 if month == 1 else year


class RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(
        self,
        max_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not 0 < max_per_second <= SEC_MAX_RPS:
            raise ValueError(f"max_per_second must be in (0, {SEC_MAX_RPS}]")
        self._interval = 1.0 / max_per_second
        self._clock = clock
        self._sleep = sleep
        self._next_allowed = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            wait = self._next_allowed - now
            if wait > 0:
                self._sleep(wait)
                now += wait
            self._next_allowed = now + self._interval


class DiskCache:
    """Tiny content cache keyed by URL (one file per entry)."""

    def __init__(self, root: Path, clock: Callable[[], float] = time.time) -> None:
        self.root = root
        self._clock = clock
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self.root / digest[:2] / digest

    def get(self, key: str, ttl_s: float | None = None) -> bytes | None:
        path = self._path(key)
        if not path.exists():
            return None
        if ttl_s is not None and self._clock() - path.stat().st_mtime > ttl_s:
            return None
        return path.read_bytes()

    def set(self, key: str, value: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(value)
        tmp.replace(path)


@dataclass(frozen=True)
class FilingRef:
    """A single filing in EDGAR."""

    cik: int
    ticker: str
    company: str
    form: str
    accession: str
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik,
            accession_nodash=self.accession.replace("-", ""),
            document=self.primary_document,
        )

    @property
    def fiscal_year(self) -> int:
        """Fiscal year by period-of-report.

        Fiscal years ending in January (common for retailers) are attributed to
        the previous calendar year, matching how those companies label them.
        """
        return fiscal_year_for(self.report_date)


class EdgarClient:
    """Fetch filings from SEC EDGAR with caching and rate limiting."""

    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        *,
        max_requests_per_second: float = 5.0,
        client: httpx.Client | None = None,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if "@" not in user_agent:
            raise ValueError("SEC User-Agent must include a contact email")
        self._client = client or httpx.Client(timeout=30.0, follow_redirects=True)
        self._headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self._limiter = RateLimiter(max_requests_per_second, sleep=sleep)
        self._cache = DiskCache(cache_dir)
        self._max_retries = max_retries
        self._sleep = sleep
        self._tickers: dict[str, tuple[int, str]] | None = None
        self.network_requests = 0

    # -- context manager -------------------------------------------------------------
    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # -- HTTP ------------------------------------------------------------------------
    def get(self, url: str, ttl_s: float | None = None) -> bytes:
        """GET ``url`` through the cache. ``ttl_s=None`` caches forever."""
        cached = self._cache.get(url, ttl_s)
        if cached is not None:
            return cached
        for attempt in range(self._max_retries + 1):
            self._limiter.acquire()
            self.network_requests += 1
            try:
                resp = self._client.get(url, headers=self._headers)
            except httpx.TransportError as exc:
                if attempt == self._max_retries:
                    raise EdgarError(f"GET {url} failed: {exc}") from exc
                self._sleep(2.0**attempt)
                continue
            if resp.status_code == 200:
                self._cache.set(url, resp.content)
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                self._sleep(2.0**attempt)
                continue
            raise EdgarError(f"GET {url} returned HTTP {resp.status_code}")
        raise EdgarError(f"GET {url} failed after retries")  # pragma: no cover

    def _get_json(self, url: str, ttl_s: float | None) -> dict[str, object]:
        data = json.loads(self.get(url, ttl_s))
        if not isinstance(data, dict):
            raise EdgarError(f"Unexpected JSON payload from {url}")
        return data

    # -- API -------------------------------------------------------------------------
    def lookup_cik(self, ticker: str) -> tuple[int, str]:
        """Resolve a ticker to ``(cik, company_name)``."""
        if self._tickers is None:
            raw = self._get_json(TICKERS_URL, METADATA_TTL_S)
            table: dict[str, tuple[int, str]] = {}
            for row in raw.values():
                if isinstance(row, dict):
                    table[str(row["ticker"]).upper()] = (int(row["cik_str"]), str(row["title"]))
            self._tickers = table
        try:
            return self._tickers[ticker.upper()]
        except KeyError:
            raise EdgarError(f"Unknown ticker: {ticker}") from None

    def list_filings(
        self, ticker: str, forms: Iterable[str] = ("10-K",), limit: int = 1
    ) -> list[FilingRef]:
        """Most recent filings of the given form types, newest first.

        Reads the ``recent`` block of the submissions API and, when that does not
        go back far enough (prolific filers), the paginated history files.
        """
        cik, company = self.lookup_cik(ticker)
        data = self._get_json(SUBMISSIONS_URL.format(cik=cik), METADATA_TTL_S)
        filings = data.get("filings")
        if not isinstance(filings, dict) or not isinstance(filings.get("recent"), dict):
            raise EdgarError(f"No filings listed for {ticker}")
        blocks: list[dict[str, list[str]]] = [filings["recent"]]
        wanted = set(forms)
        out: list[FilingRef] = []
        pages = [f["name"] for f in filings.get("files", []) if isinstance(f, dict)]
        while blocks:
            block = blocks.pop(0)
            for i, form in enumerate(block["form"]):
                if form not in wanted or not block["primaryDocument"][i]:
                    continue
                out.append(
                    FilingRef(
                        cik=cik,
                        ticker=ticker.upper(),
                        company=company,
                        form=form,
                        accession=block["accessionNumber"][i],
                        filing_date=block["filingDate"][i],
                        report_date=block["reportDate"][i],
                        primary_document=block["primaryDocument"][i],
                    )
                )
                if len(out) >= limit:
                    return out
            if not blocks and pages:
                page = self._get_json(SUBMISSIONS_PAGE_URL.format(name=pages.pop(0)), None)
                blocks.append(page)  # type: ignore[arg-type]
        return out

    def download(self, filing: FilingRef) -> str:
        """Download the primary HTML document of a filing (cached forever)."""
        return self.get(filing.url).decode("utf-8", errors="replace")
