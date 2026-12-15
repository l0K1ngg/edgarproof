from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from edgarproof.errors import EdgarError
from edgarproof.ingestion.edgar import EdgarClient, FilingRef, RateLimiter

UA = "EdgarProof tests tests@example.com"
TICKERS = {"0": {"cik_str": 9999999, "ticker": "EXRB", "title": "Example Robotics Corp."}}
SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["8-K", "10-Q", "10-K", "10-K/A", "10-K"],
            "accessionNumber": [
                "a-1",
                "a-2",
                "0009999999-26-000001",
                "a-4",
                "0009999999-25-000001",
            ],
            "filingDate": ["2026-03-01", "2026-04-30", "2026-02-20", "2026-02-25", "2025-02-21"],
            "reportDate": ["", "2026-03-31", "2025-12-31", "2025-12-31", "2024-12-31"],
            "primaryDocument": [
                "x.htm",
                "q.htm",
                "exrb-20251231.htm",
                "a.htm",
                "exrb-20241231.htm",
            ],
        }
    }
}


class Recorder:
    def __init__(self, fail_first: int = 0) -> None:
        self.requests: list[httpx.Request] = []
        self.fail_first = fail_first

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_first:
            self.fail_first -= 1
            return httpx.Response(429)
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(200, json=TICKERS)
        if "submissions/CIK0009999999.json" in url:
            return httpx.Response(200, json=SUBMISSIONS)
        if url.endswith(".htm"):
            return httpx.Response(200, text="<html>filing</html>")
        return httpx.Response(404)


def make_client(tmp_path: Path, rec: Recorder) -> EdgarClient:
    return EdgarClient(
        UA,
        tmp_path / "cache",
        client=httpx.Client(transport=httpx.MockTransport(rec)),
        sleep=lambda _: None,
    )


def test_lists_latest_10k_and_builds_archive_url(tmp_path: Path) -> None:
    rec = Recorder()
    with make_client(tmp_path, rec) as edgar:
        refs = edgar.list_filings("exrb", limit=5)
    assert [r.accession for r in refs] == ["0009999999-26-000001", "0009999999-25-000001"]
    assert refs[0].fiscal_year == 2025
    assert refs[0].url == (
        "https://www.sec.gov/Archives/edgar/data/9999999/000999999926000001/exrb-20251231.htm"
    )
    assert all(r.headers["User-Agent"] == UA for r in rec.requests)


def test_responses_are_cached_on_disk(tmp_path: Path) -> None:
    rec = Recorder()
    with make_client(tmp_path, rec) as edgar:
        ref = edgar.list_filings("EXRB")[0]
        assert edgar.download(ref) == "<html>filing</html>"
        n = len(rec.requests)
    with make_client(tmp_path, rec) as edgar2:  # fresh client, same cache dir
        assert edgar2.download(edgar2.list_filings("EXRB")[0]) == "<html>filing</html>"
        assert edgar2.network_requests == 0
    assert len(rec.requests) == n


def test_retries_on_429(tmp_path: Path) -> None:
    rec = Recorder(fail_first=2)
    with make_client(tmp_path, rec) as edgar:
        assert edgar.lookup_cik("EXRB") == (9999999, "Example Robotics Corp.")
    assert len(rec.requests) == 3


def test_unknown_ticker(tmp_path: Path) -> None:
    with make_client(tmp_path, Recorder()) as edgar, pytest.raises(EdgarError):
        edgar.lookup_cik("NOPE")


def test_requires_contact_in_user_agent(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="contact email"):
        EdgarClient("anonymous", tmp_path)


def test_rate_limiter_spaces_requests() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    limiter = RateLimiter(10, clock=lambda: now[0], sleep=sleep)
    for _ in range(5):
        limiter.acquire()
    assert now[0] == pytest.approx(0.4)
    assert all(s == pytest.approx(0.1) for s in slept)
    with pytest.raises(ValueError, match="max_per_second"):
        RateLimiter(20)


@pytest.mark.parametrize(
    ("report_date", "fy"), [("2025-09-27", 2025), ("2025-02-01", 2025), ("2025-01-31", 2024)]
)
def test_fiscal_year(report_date: str, fy: int) -> None:
    ref = FilingRef(1, "X", "X", "10-K", "a", "2025-03-01", report_date, "x.htm")
    assert ref.fiscal_year == fy


def test_json_shape_guard(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps([1, 2]).encode())

    edgar = EdgarClient(UA, tmp_path, client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(EdgarError):
        edgar.lookup_cik("EXRB")
