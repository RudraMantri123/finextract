"""Target schema for FinExtract.

A model reads one passage of 10-K text plus a *target fiscal year* and returns
one :class:`Extraction`. Conventions (also in docs/DATASET.md):

* Every field is ``null`` when the passage does not state it for the target
  fiscal year. Null means "not in this passage", never "unknown to the world".
* Monetary fields (revenue, net_income, operating_income, total_assets,
  cash_and_equivalents) are reported **as written in the passage**, in the
  scale given by ``unit``: a table headed "(in millions)" showing ``391,035``
  yields ``revenue = 391035`` and ``unit = "millions"``; a sentence saying
  "$47.9 billion" yields ``47.9`` with ``unit = "billions"``.
* ``diluted_eps`` is dollars per share and is never scaled by ``unit``.
* Sign: losses are negative. ``(1,234)`` in a table or "net loss of $1.2
  billion" in prose is ``-1234`` / ``-1.2``.
* ``unit`` is the scale of the monetary fields and is null when none of them
  is present. ``currency`` is the ISO code of the extracted amounts ("USD") and
  is null when no numeric field is present.
* ``fiscal_year_end`` is the ISO date (YYYY-MM-DD) on which the target fiscal
  year ended, when the passage states that date (month, day and year).
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

MONEY_FIELDS: tuple[str, ...] = (
    "revenue",
    "net_income",
    "operating_income",
    "total_assets",
    "cash_and_equivalents",
)
NUMERIC_FIELDS: tuple[str, ...] = MONEY_FIELDS[:3] + ("diluted_eps",) + MONEY_FIELDS[3:]
META_FIELDS: tuple[str, ...] = ("fiscal_year_end", "currency", "unit")
ALL_FIELDS: tuple[str, ...] = META_FIELDS + NUMERIC_FIELDS

Unit = Literal["thousands", "millions", "billions"]
UNIT_SCALE: dict[str, float] = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}


class Extraction(BaseModel):
    """Structured figures for one fiscal year, as stated in one passage."""

    model_config = ConfigDict(extra="forbid")

    fiscal_year_end: str | None = None
    currency: Literal["USD"] | None = None
    unit: Unit | None = None
    revenue: float | None = None
    net_income: float | None = None
    operating_income: float | None = None
    diluted_eps: float | None = None
    total_assets: float | None = None
    cash_and_equivalents: float | None = None

    @field_validator("fiscal_year_end")
    @classmethod
    def _iso_date(cls, v: str | None) -> str | None:
        if v is None:
            return v
        dt.date.fromisoformat(v)  # raises ValueError on a malformed date
        if len(v) != 10:
            raise ValueError("fiscal_year_end must be YYYY-MM-DD")
        return v


def ollama_json_schema() -> dict:
    """A flat JSON schema for constrained decoding (Ollama ``format``).

    Hand-written rather than ``Extraction.model_json_schema()`` because the
    grammar converters handle ``"type": [..., "null"]`` more reliably than the
    ``anyOf`` + ``$defs`` structure Pydantic emits. Field order is fixed so the
    model writes the metadata first.
    """
    num = {"type": ["number", "null"]}
    return {
        "type": "object",
        "properties": {
            "fiscal_year_end": {
                "type": ["string", "null"],
                # [0-9] not \d: a "\d" pattern crashed the Ollama 0.20.7 runner.
                "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
            },
            "currency": {"enum": ["USD", None]},
            "unit": {"enum": ["thousands", "millions", "billions", None]},
            **{f: num for f in NUMERIC_FIELDS},
        },
        "required": list(ALL_FIELDS),
        "additionalProperties": False,
    }


def parse_extraction(raw: str) -> Extraction:
    """Parse model output text into an :class:`Extraction` (raises on failure)."""
    return Extraction.model_validate_json(raw.strip())
