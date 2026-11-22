"""Prompt shared by the local baseline and the fine-tuning scripts."""

from __future__ import annotations

import json

SYSTEM_PROMPT = """You extract financial figures from a passage of a US company's annual report (Form 10-K).

Return ONE JSON object with exactly these keys:
- fiscal_year_end: end date of the TARGET fiscal year as "YYYY-MM-DD", only if the passage states that date (month, day and year); else null.
- currency: "USD" if you report at least one numeric field below; else null.
- unit: scale of the monetary fields as written in the passage: "thousands", "millions" or "billions" (e.g. a table headed "in millions", or "$4.2 billion" in a sentence); null if no monetary field is reported.
- revenue: total revenue / total net sales.
- net_income: net income attributable to the company (a net loss is negative).
- operating_income: operating income / income from operations (a loss is negative).
- diluted_eps: diluted earnings per share in dollars (never scaled by unit).
- total_assets: total assets at the end of the target fiscal year.
- cash_and_equivalents: cash and cash equivalents at the end of the target fiscal year.

Rules:
- Use only numbers written in the passage, for the TARGET fiscal year only (ignore other years' columns).
- Copy monetary numbers as written, without commas, in the passage's unit (391,035 in a table "in millions" -> 391035 with unit "millions"). Do not convert units.
- Numbers in parentheses, or described as a loss, are negative.
- If the passage does not state a field for the target fiscal year, use null. Never guess or compute."""


def user_prompt(passage: str, fiscal_year: int) -> str:
    return (
        f"TARGET fiscal year: the fiscal year that ended in calendar year {fiscal_year}.\n\n"
        f"PASSAGE:\n{passage}\n\nJSON:"
    )


def messages(passage: str, fiscal_year: int) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(passage, fiscal_year)},
    ]


def target_json(target: dict) -> str:
    """Canonical assistant answer for SFT (key order = schema order)."""
    from .schema import ALL_FIELDS

    def norm(v):
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    return json.dumps({k: norm(target.get(k)) for k in ALL_FIELDS})


def retry_message(error: str) -> dict:
    return {
        "role": "user",
        "content": (
            "Your previous answer was not valid: "
            f"{error[:300]}\nReturn only the corrected JSON object with exactly the required keys."
        ),
    }
