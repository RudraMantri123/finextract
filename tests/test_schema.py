import json

import pytest
from pydantic import ValidationError

from finextract.prompts import target_json
from finextract.schema import ALL_FIELDS, Extraction, ollama_json_schema, parse_extraction


def test_all_null_is_valid():
    e = Extraction()
    assert all(getattr(e, f) is None for f in ALL_FIELDS)


def test_valid_full_extraction():
    raw = json.dumps(
        {
            "fiscal_year_end": "2025-09-27",
            "currency": "USD",
            "unit": "millions",
            "revenue": 416161,
            "net_income": 112010,
            "operating_income": 133050,
            "diluted_eps": 7.46,
            "total_assets": 359241,
            "cash_and_equivalents": 35934,
        }
    )
    e = parse_extraction(raw)
    assert e.revenue == 416161 and e.unit == "millions"


@pytest.mark.parametrize(
    "bad",
    [
        {"unit": "lakhs"},
        {"currency": "EUR"},
        {"fiscal_year_end": "2025-13-01"},
        {"fiscal_year_end": "Sept 27, 2025"},
        {"revenue": "391,035"},
        {"extra_field": 1},
    ],
)
def test_invalid_values_rejected(bad):
    with pytest.raises(ValidationError):
        Extraction.model_validate(bad)


def test_non_json_rejected():
    with pytest.raises((ValidationError, ValueError)):
        parse_extraction("```json\n{}\n```")


def test_ollama_schema_covers_fields_and_avoids_backslash_d():
    s = ollama_json_schema()
    assert s["required"] == list(ALL_FIELDS)
    assert set(s["properties"]) == set(ALL_FIELDS)
    assert "\\d" not in json.dumps(s)


def test_target_json_roundtrip():
    t = {f: None for f in ALL_FIELDS} | {
        "revenue": 391035.0,
        "diluted_eps": 6.08,
        "unit": "millions",
        "currency": "USD",
    }
    out = json.loads(target_json(t))
    assert list(out) == list(ALL_FIELDS)
    assert out["revenue"] == 391035 and isinstance(out["revenue"], int)
    Extraction.model_validate(out)
