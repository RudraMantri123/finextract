"""Gold values from SEC XBRL companyfacts.

For one 10-K filing (identified by accession number) we read every fact that
*that filing* reported, so prior-year comparatives come out exactly as printed
in the same document (restatements in later filings do not leak in).

Concept mapping: for each field we try us-gaap concepts in priority order and
use the first one that has a fact for the period in this filing. The order is
documented in docs/DATASET.md and in :data:`CONCEPTS`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

CONCEPTS: dict[str, list[str]] = {
    # Top-line first; RevenueFromContract... is often a component (e.g. WMT net
    # sales excl. membership income), so it ranks below Revenues.
    "revenue": [
        "Revenues",
        "RevenuesNetOfInterestExpense",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "RegulatedAndUnregulatedOperatingRevenue",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "diluted_eps": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"],
    "total_assets": ["Assets"],
    "cash_and_equivalents": [
        "CashAndCashEquivalentsAtCarryingValue",
        # Fallback only when the plain concept is absent (e.g. TGT, PG, SBUX tag
        # the cash-flow total). It can include restricted cash: see DATASET.md.
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
}
DURATION_FIELDS = {"revenue", "net_income", "operating_income", "diluted_eps"}
INSTANT_FIELDS = {"total_assets", "cash_and_equivalents"}
UNIT_KEY = {"diluted_eps": "USD/shares"}


@dataclass
class PeriodFacts:
    """Gold values for one fiscal year as reported in one filing."""

    end: str  # ISO date the fiscal year ended
    values: dict[str, float] = field(default_factory=dict)
    concepts: dict[str, str] = field(default_factory=dict)


def _is_annual(fact: dict) -> bool:
    start = fact.get("start")
    if not start:
        return False
    days = (dt.date.fromisoformat(fact["end"]) - dt.date.fromisoformat(start)).days
    return 340 <= days <= 380


def _facts_for(us_gaap: dict, concept: str, unit: str, accession: str) -> list[dict]:
    node = us_gaap.get(concept)
    if not node:
        return []
    return [f for f in node.get("units", {}).get(unit, []) if f.get("accn") == accession]


def annual_period_ends(us_gaap: dict, accession: str) -> list[str]:
    """Fiscal-year end dates for which this filing reports annual income facts."""
    ends: set[str] = set()
    for fld in ("revenue", "net_income"):
        for concept in CONCEPTS[fld]:
            for f in _facts_for(us_gaap, concept, "USD", accession):
                if _is_annual(f):
                    ends.add(f["end"])
    return sorted(ends, reverse=True)


def filing_periods(companyfacts: dict, accession: str) -> dict[str, PeriodFacts]:
    """Map fiscal-year end date -> gold values, for every annual period in a filing.

    A field is omitted for a period when no mapped concept has exactly one
    distinct value for it (missing, or conflicting duplicates).
    """
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    out: dict[str, PeriodFacts] = {}
    for end in annual_period_ends(us_gaap, accession):
        pf = PeriodFacts(end=end)
        for fld, concepts in CONCEPTS.items():
            unit = UNIT_KEY.get(fld, "USD")
            for concept in concepts:
                facts = _facts_for(us_gaap, concept, unit, accession)
                if fld in DURATION_FIELDS:
                    facts = [f for f in facts if f["end"] == end and _is_annual(f)]
                else:
                    facts = [f for f in facts if f["end"] == end and not f.get("start")]
                vals = {float(f["val"]) for f in facts}
                if len(vals) == 1:
                    pf.values[fld] = vals.pop()
                    pf.concepts[fld] = concept
                    break
                if len(vals) > 1:  # conflicting values: do not guess
                    break
        if pf.values:
            out[end] = pf
    return out
