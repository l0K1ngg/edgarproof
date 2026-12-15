"""Structured financial facts from SEC XBRL (the companyfacts API).

Text retrieval is the wrong tool for "what was Apple's FY2025 revenue?": the number sits
in a table, chunking can split it from its row label, and a model can misread units.
XBRL facts are the filer's own machine-readable values, so EdgarProof stores them in a
small SQLite table and lets the agent look them up as a routed tool, with provenance
(accession number, filing URL, concept API URL) on every value.

Only annual figures from 10-K filings are kept: duration facts spanning about one year
and instant (balance-sheet) facts dated at a fiscal year end. When a value is repeated
in later 10-Ks (comparative columns), the *original* filing is kept as provenance.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from edgarproof.ingestion.edgar import EdgarClient, fiscal_year_for

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/{taxonomy}/{concept}.json"
FILING_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{nodash}/{accession}-index.htm"
#: companyfacts changes when a company files; a day-old copy is fine.
FACTS_TTL_S = 24 * 3600.0
ANNUAL_FORMS = frozenset({"10-K", "10-K/A", "20-F", "40-F"})
_MIN_ANNUAL_DAYS, _MAX_ANNUAL_DAYS = 340, 380

#: Friendly metric names -> us-gaap concepts, in order of preference. Filers switch
#: concepts over time (e.g. SalesRevenueNet -> RevenueFromContractWith...), so a lookup
#: takes the first concept that has a value *for that fiscal year*.
METRICS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "cost_of_revenue": ("CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"),
    "gross_profit": ("GrossProfit",),
    "research_and_development": ("ResearchAndDevelopmentExpense",),
    "sga_expense": ("SellingGeneralAndAdministrativeExpense",),
    "operating_income": ("OperatingIncomeLoss",),
    "income_tax": ("IncomeTaxExpenseBenefit",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "eps_basic": ("EarningsPerShareBasic",),
    "eps_diluted": ("EarningsPerShareDiluted",),
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "cash_and_equivalents": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
    "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebt"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capital_expenditures": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
    "dividends_paid": ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
    "share_repurchases": ("PaymentsForRepurchaseOfCommonStock",),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    ticker TEXT NOT NULL, cik INTEGER NOT NULL, taxonomy TEXT NOT NULL,
    concept TEXT NOT NULL, label TEXT NOT NULL, unit TEXT NOT NULL, value REAL NOT NULL,
    start TEXT, "end" TEXT NOT NULL, fiscal_year INTEGER NOT NULL, form TEXT NOT NULL,
    accession TEXT NOT NULL, filed TEXT NOT NULL,
    PRIMARY KEY (ticker, taxonomy, concept, unit, start, "end")
);
CREATE INDEX IF NOT EXISTS facts_lookup ON facts (ticker, concept, fiscal_year);
CREATE TABLE IF NOT EXISTS companies (
    ticker TEXT PRIMARY KEY, cik INTEGER NOT NULL, name TEXT NOT NULL, synced_at REAL NOT NULL
);
"""


@dataclass(frozen=True)
class Fact:
    """One reported value with its provenance."""

    ticker: str
    cik: int
    taxonomy: str
    concept: str
    label: str
    unit: str
    value: float
    start: str | None
    end: str
    fiscal_year: int
    form: str
    accession: str
    filed: str

    @property
    def source_url(self) -> str:
        """The EDGAR filing index of the 10-K that first reported this value."""
        return FILING_INDEX_URL.format(
            cik=self.cik, nodash=self.accession.replace("-", ""), accession=self.accession
        )

    @property
    def api_url(self) -> str:
        """The SEC companyconcept API URL listing every reported value of the concept."""
        return CONCEPT_URL.format(cik=self.cik, taxonomy=self.taxonomy, concept=self.concept)

    @property
    def display(self) -> str:
        """Human-readable value, in millions for large currency amounts."""
        return format_value(self.value, self.unit)

    @property
    def period(self) -> str:
        return f"{self.start} to {self.end}" if self.start else f"as of {self.end}"

    def describe(self) -> str:
        """One self-contained sentence, used as agent evidence text."""
        return (
            f"{self.ticker} fiscal {self.fiscal_year} ({self.period}): {self.label} "
            f"[{self.taxonomy}:{self.concept}] = {self.display} "
            f"(exact value {_exact(self.value)} {self.unit}). Source: XBRL data of "
            f"{self.form} accession {self.accession}, filed {self.filed}. "
            "The value is as first reported; later restatements are not applied."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "concept": f"{self.taxonomy}:{self.concept}",
            "label": self.label,
            "fiscal_year": self.fiscal_year,
            "period_start": self.start,
            "period_end": self.end,
            "value": self.value,
            "unit": self.unit,
            "display": self.display,
            "form": self.form,
            "accession": self.accession,
            "filed": self.filed,
            "source_url": self.source_url,
            "api_url": self.api_url,
        }


def format_value(value: float, unit: str) -> str:
    sign, amount = ("-" if value < 0 else ""), abs(value)
    if unit == "USD":
        if amount >= 1e6:
            return f"{sign}${amount / 1e6:,.0f} million"
        return f"{sign}${amount:,.0f}"
    if unit == "USD/shares":
        return f"{sign}${amount:,.2f} per share"
    if unit == "shares":
        return f"{value / 1e6:,.1f} million shares" if amount >= 1e6 else f"{value:,.0f} shares"
    return f"{value:,.10g} {unit}"


def _exact(value: float) -> str:
    return f"{value:,.0f}" if value.is_integer() else f"{value:,}"


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


_Row = tuple[str, str, str, dict[str, Any]]  # taxonomy, concept, unit, value record


def _is_annual(start: str | None, end: str) -> bool:
    return start is not None and _MIN_ANNUAL_DAYS <= _days(start, end) <= _MAX_ANNUAL_DAYS


def _annual_filing_rows(
    payload: Mapping[str, Any],
) -> tuple[list[_Row], dict[str, str], dict[str, tuple[str, int]]]:
    """Rows from 10-K-type filings, each filing's own year end and declared fiscal year."""
    rows: list[_Row] = []
    year_ends: dict[str, str] = {}  # accession -> latest annual period end it reports
    declared: dict[str, tuple[str, int]] = {}  # accession -> (filed, declared fiscal year)
    for taxonomy in ("us-gaap", "ifrs-full"):
        for concept, body in (payload.get("facts", {}).get(taxonomy) or {}).items():
            label = str(body.get("label") or concept)
            for unit, values in (body.get("units") or {}).items():
                for v in values:
                    if v.get("form") not in ANNUAL_FORMS or v.get("fp") != "FY":
                        continue
                    accn, end = str(v["accn"]), str(v["end"])
                    if _is_annual(v.get("start"), end) and end > year_ends.get(accn, ""):
                        year_ends[accn] = end
                    if isinstance(v.get("fy"), int):
                        declared[accn] = (str(v["filed"]), int(v["fy"]))
                    rows.append((taxonomy, concept, unit, {**v, "label": label}))
    return rows, year_ends, declared


def parse_companyfacts(payload: Mapping[str, Any], ticker: str) -> list[Fact]:
    """Extract annual 10-K facts from a companyfacts JSON payload.

    Fiscal years use the same labels as the text index: the fiscal year the company
    declared (dei:DocumentFiscalYearFocus, the "fy" field) in the 10-K whose own year
    ends on the fact's period end, else the period-end heuristic (fiscal_year_for).
    So a fact and a 10-K chunk about the same year line up, NVIDIA included.
    """
    cik = int(payload["cik"])
    rows, year_ends, declared = _annual_filing_rows(payload)
    fy_of_end: dict[str, tuple[str, int]] = {}  # period end -> (filed, fy) of 1st report
    for accn, end in year_ends.items():
        if accn in declared and (end not in fy_of_end or declared[accn] < fy_of_end[end]):
            fy_of_end[end] = declared[accn]
    best: dict[tuple[str, str, str, str | None, str], Fact] = {}
    for taxonomy, concept, unit, v in rows:
        start, end = v.get("start"), str(v["end"])
        if start is not None and not _is_annual(start, end):
            continue  # quarterly or multi-year values shown inside a 10-K
        if start is None and end not in fy_of_end and end not in year_ends.values():
            continue  # instants not dated at a fiscal year end
        fact = Fact(
            ticker=ticker.upper(),
            cik=cik,
            taxonomy=taxonomy,
            concept=concept,
            label=v["label"],
            unit=unit,
            value=float(v["val"]),
            start=start,
            end=end,
            fiscal_year=fy_of_end[end][1] if end in fy_of_end else fiscal_year_for(end),
            form=str(v["form"]),
            accession=str(v["accn"]),
            filed=str(v["filed"]),
        )
        key = (taxonomy, concept, unit, start, end)
        cur = best.get(key)
        # Prefer the filing whose own fiscal year this is (the original report), then
        # the earliest filed one.
        rank = (year_ends.get(fact.accession) != end, fact.filed)
        if cur is None or rank < (year_ends.get(cur.accession) != end, cur.filed):
            best[key] = fact
    return sorted(best.values(), key=lambda f: (f.concept, f.unit, f.end))


class FactsStore:
    """SQLite-backed store of XBRL facts. Thread-safe; one connection per store."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> FactsStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._conn:
            yield self._conn

    # -- writes ------------------------------------------------------------------------
    def replace_company(self, ticker: str, name: str, facts: Iterable[Fact]) -> int:
        rows = [
            (f.ticker, f.cik, f.taxonomy, f.concept, f.label, f.unit, f.value, f.start,
             f.end, f.fiscal_year, f.form, f.accession, f.filed)
            for f in facts
        ]  # fmt: skip
        ticker = ticker.upper()
        with self._tx() as c:
            c.execute("DELETE FROM facts WHERE ticker = ?", (ticker,))
            c.executemany(f"INSERT OR REPLACE INTO facts VALUES ({','.join('?' * 13)})", rows)
            cik = rows[0][1] if rows else 0
            c.execute(
                "INSERT OR REPLACE INTO companies VALUES (?, ?, ?, ?)",
                (ticker, cik, name, time.time()),
            )
        return len(rows)

    def sync(self, client: EdgarClient, ticker: str) -> int:
        """Download (cached, rate-limited) and store one company's facts."""
        cik, name = client.lookup_cik(ticker)
        payload = json.loads(client.get(COMPANYFACTS_URL.format(cik=cik), FACTS_TTL_S))
        return self.replace_company(ticker, name, parse_companyfacts(payload, ticker))

    # -- reads -------------------------------------------------------------------------
    def tickers(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT ticker, name FROM companies ORDER BY ticker")
            return {str(t): str(n) for t, n in rows.fetchall()}

    def _select(self, where: str, params: Iterable[Any]) -> list[Fact]:
        with self._lock:
            rows = self._conn.execute(
                f'SELECT * FROM facts WHERE {where} ORDER BY fiscal_year, "end"', tuple(params)
            ).fetchall()
        return [Fact(*row) for row in rows]

    def concept_facts(
        self, ticker: str, concept: str, fiscal_years: Iterable[int] = ()
    ) -> list[Fact]:
        """Facts of one concept ("us-gaap:Assets" or "Assets"), optionally by year."""
        taxonomy, _, name = concept.rpartition(":")
        where = "ticker = ? AND lower(concept) = lower(?)"
        params: list[Any] = [ticker.upper(), name]
        if taxonomy:
            where += " AND taxonomy = ?"
            params.append(taxonomy)
        years = sorted(set(fiscal_years))
        if years:
            where += f" AND fiscal_year IN ({','.join('?' * len(years))})"
            params.extend(years)
        # One value per (fiscal year, unit): the one ending latest within the year.
        latest: dict[tuple[int, str], Fact] = {}
        for f in self._select(where, params):
            latest[(f.fiscal_year, f.unit)] = f
        return sorted(latest.values(), key=lambda f: (f.fiscal_year, f.unit))

    def lookup(self, ticker: str, metric: str, fiscal_years: Iterable[int] = ()) -> list[Fact]:
        """Resolve a friendly metric (see METRICS) or a concept name to facts.

        For metrics, each fiscal year takes the first alias concept that has a value.
        """
        key = metric.strip().lower().replace(" ", "_").replace("-", "_")
        concepts = METRICS.get(key)
        years = list(fiscal_years)
        if concepts is None:
            return self.concept_facts(ticker, metric.strip(), years)
        chosen: dict[int, Fact] = {}
        for concept in concepts:
            for f in self.concept_facts(ticker, f"us-gaap:{concept}", years):
                chosen.setdefault(f.fiscal_year, f)
        return [chosen[y] for y in sorted(chosen)]

    def search_concepts(self, ticker: str, query: str, limit: int = 20) -> list[tuple[str, str]]:
        """Concepts whose name or label contains the query (case-insensitive)."""
        like = f"%{query.lower()}%"
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT taxonomy || ':' || concept, label FROM facts WHERE ticker = ? "
                "AND (lower(concept) LIKE ? OR lower(label) LIKE ?) ORDER BY 1 LIMIT ?",
                (ticker.upper(), like, like, limit),
            ).fetchall()
        return [(str(a), str(b)) for a, b in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT count(*) FROM facts").fetchone()[0])
