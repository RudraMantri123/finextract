import math

from finextract.metrics import percentile, score, values_equal
from finextract.schema import ALL_FIELDS

NULL = {f: None for f in ALL_FIELDS}


def test_values_equal_tolerance_and_types():
    assert values_equal(391035, 391035.0)
    assert values_equal(6.08, 6.084)
    assert not values_equal(6.08, 6.09)
    assert not values_equal(391035, 391035000000)  # unit error is a miss
    assert values_equal(None, None) and not values_equal(0, None)
    assert not values_equal("millions", "billions")


def test_score_null_precision_recall():
    gold = NULL | {"revenue": 100.0, "unit": "millions", "currency": "USD"}
    perfect = dict(gold)
    hallucinating = gold | {"net_income": 5.0}
    lazy = dict(NULL)
    s = score([(perfect, gold), (hallucinating, gold), (lazy, gold)])
    assert s["n"] == 3
    assert math.isclose(s["example_exact_match"], 1 / 3)
    # numeric fields: 6 per example; gold nulls = 5 per example = 15
    # predicted-null & gold-null: 5 + 4 + 5 = 14; predicted-null & gold-value: 1 (lazy)
    assert math.isclose(s["null_recall"], 14 / 15)
    assert math.isclose(s["null_precision"], 14 / 15)
    assert math.isclose(s["hallucination_rate"], 1 / 15)
    assert math.isclose(s["value_recall"], 2 / 3)


def test_invalid_prediction_counts_as_all_null():
    gold = NULL | {"revenue": 1.0}
    s = score([(None, gold)])
    assert s["invalid_final"] == 1 and s["value_recall"] == 0


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5


def test_numeric_exact_ignores_meta_fields():
    gold = NULL | {"revenue": 1.0, "currency": "USD", "unit": "millions"}
    pred = gold | {"fiscal_year_end": "2025-12-31"}
    s = score([(pred, gold)])
    assert s["example_exact_match"] == 0 and s["numeric_exact_match"] == 1
