"""XBRL facts: parsing, store lookups, sync through the EDGAR client (all offline)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from edgarproof.facts import METRICS, FactsStore, format_value, parse_companyfacts
from edgarproof.ingestion.edgar import EdgarClient

FIXTURE = Path(__file__).parent / "fixtures" / "companyfacts_exrb.json"


@pytest.fixture
def payload() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text())
    return data


@pytest.fixture
def store(tmp_path: Path, payload: dict[str, Any]) -> Iterator[FactsStore]:
    s = FactsStore(tmp_path / "facts.sqlite")
    s.replace_company("exrb", "Example Robotics Corp.", parse_companyfacts(payload, "exrb"))
    yield s
    s.close()


def test_parse_keeps_annual_10k_facts_only(payload: dict[str, Any]) -> None:
    facts = parse_companyfacts(payload, "EXRB")
    revenue = [f for f in facts if f.concept.startswith("RevenueFromContract")]
    # The Q4-only value, the 10-Q value and the duplicate comparative are dropped.
    assert [(f.fiscal_year, f.value) for f in revenue] == [(2024, 1e9), (2025, 1.2505e9)]
    # The comparative repeated in the FY2025 10-K keeps the original FY2024 filing.
    assert revenue[0].accession == "0009999999-25-000001"
    assets = [f for f in facts if f.concept == "Assets"]
    assert [f.end for f in assets] == ["2024-12-31", "2025-12-31"]  # no mid-year instant
    assert not [f for f in facts if f.taxonomy == "dei"]


def test_lookup_metric_falls_back_across_concepts_per_year(store: FactsStore) -> None:
    found = store.lookup("EXRB", "revenue")
    assert [(f.fiscal_year, f.concept) for f in found] == [
        (2023, "SalesRevenueNet"),
        (2024, "RevenueFromContractWithCustomerExcludingAssessedTax"),
        (2025, "RevenueFromContractWithCustomerExcludingAssessedTax"),
    ]
    assert [f.value for f in store.lookup("exrb", "Revenue", [2025])] == [1.2505e9]
    assert store.lookup("EXRB", "net income", [2024])[0].value == -12e6


def test_lookup_by_concept_and_search(store: FactsStore) -> None:
    assert [f.value for f in store.lookup("EXRB", "us-gaap:Assets", [2025])] == [2.4e9]
    assert [f.fiscal_year for f in store.lookup("EXRB", "assets")] == [2024, 2025]
    assert store.lookup("EXRB", "ifrs-full:Assets") == []
    assert store.lookup("NOPE", "revenue") == []
    assert ("us-gaap:EarningsPerShareDiluted", "EPS, Diluted") in store.search_concepts(
        "EXRB", "eps"
    )
    assert store.tickers() == {"EXRB": "Example Robotics Corp."}
    assert store.count() == 8


def test_fact_provenance_and_formatting(store: FactsStore) -> None:
    fact = store.lookup("EXRB", "revenue", [2025])[0]
    assert fact.source_url == (
        "https://www.sec.gov/Archives/edgar/data/9999999/000999999926000001/"
        "0009999999-26-000001-index.htm"
    )
    assert fact.api_url.endswith(
        "CIK0009999999/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax.json"
    )
    assert fact.display == "$1,250 million"
    text = fact.describe()
    assert "fiscal 2025 (2025-01-01 to 2025-12-31)" in text
    assert "exact value 1,250,500,000 USD" in text
    assert "0009999999-26-000001" in text
    assert "as first reported; later restatements are not applied" in text
    d = fact.to_dict()
    assert d["concept"] == "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    assert d["period_end"] == "2025-12-31"
    eps = store.lookup("EXRB", "eps_diluted")[0]
    assert eps.display == "$0.85 per share"
    assert store.lookup("EXRB", "total_assets")[0].period == "as of 2024-12-31"


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (-12e6, "USD", "-$12 million"),
        (5000, "USD", "$5,000"),
        (2.5e9, "shares", "2,500.0 million shares"),
        (300, "shares", "300 shares"),
        (0.25, "pure", "0.25 pure"),
    ],
)
def test_format_value(value: float, unit: str, expected: str) -> None:
    assert format_value(value, unit) == expected


def test_metric_aliases_are_us_gaap_names() -> None:
    assert all(c[0].isupper() and ":" not in c for cs in METRICS.values() for c in cs)


def test_sync_uses_cached_rate_limited_client(tmp_path: Path) -> None:
    seen: list[str] = []
    tickers = {"0": {"cik_str": 9999999, "ticker": "EXRB", "title": "Example Robotics Corp."}}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert "@" in request.headers["User-Agent"]
        if str(request.url).endswith("company_tickers.json"):
            return httpx.Response(200, json=tickers)
        assert str(request.url).endswith("/api/xbrl/companyfacts/CIK0009999999.json")
        return httpx.Response(200, content=FIXTURE.read_bytes())

    client = EdgarClient(
        "EdgarProof tests tests@example.com",
        tmp_path / "cache",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _: None,
    )
    with client, FactsStore(tmp_path / "facts.sqlite") as store:
        assert store.sync(client, "EXRB") == 8
        assert store.sync(client, "EXRB") == 8  # re-sync replaces, served from cache
    assert len(seen) == 2
