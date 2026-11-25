"""Scoring for extraction outputs.

Equality rules (stated in docs/BASELINE.md):

* numbers: equal if ``|pred - gold| <= NUM_TOL`` (0.005 absolute). Gold values
  are copied as written (at most 2-3 decimals), so this is exact match up to
  float noise; a unit mistake or a wrong column is always a miss.
* strings (fiscal_year_end, currency, unit): exact string equality.
* null == null counts as correct.
* An output that is still invalid after the retry counts as an all-null
  prediction (the runner's graceful fallback) and is also counted separately.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable

from .schema import ALL_FIELDS, NUMERIC_FIELDS

NUM_TOL = 0.005


def values_equal(pred, gold) -> bool:
    if gold is None or pred is None:
        return gold is None and pred is None
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        if not isinstance(pred, (int, float)) or isinstance(pred, bool):
            return False
        return abs(float(pred) - float(gold)) <= NUM_TOL
    return pred == gold


def percentile(xs: list[float], q: float) -> float:
    """Nearest-rank-with-interpolation percentile (q in [0, 100])."""
    if not xs:
        return math.nan
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def score(pairs: Iterable[tuple[dict | None, dict]]) -> dict:
    """Score (prediction, gold) pairs; prediction None = invalid output."""
    n = 0
    invalid = 0
    field_correct = {f: 0 for f in ALL_FIELDS}
    exact = 0
    exact_numeric = 0
    # null confusion over numeric fields: "positive" = model says null
    tp = fp = fn = tn = 0
    value_hits = value_total = 0
    halluc = 0
    for pred, gold in pairs:
        n += 1
        if pred is None:
            invalid += 1
            pred = {f: None for f in ALL_FIELDS}
        ok_all = True
        for f in ALL_FIELDS:
            ok = values_equal(pred.get(f), gold.get(f))
            field_correct[f] += ok
            ok_all &= ok
        exact += ok_all
        exact_numeric += all(values_equal(pred.get(f), gold.get(f)) for f in NUMERIC_FIELDS)
        for f in NUMERIC_FIELDS:
            p_null, g_null = pred.get(f) is None, gold.get(f) is None
            if p_null and g_null:
                tp += 1
            elif p_null and not g_null:
                fp += 1
            elif not p_null and g_null:
                fn += 1
                halluc += 1
            else:
                tn += 1
            if not g_null:
                value_total += 1
                value_hits += values_equal(pred.get(f), gold.get(f))
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "invalid_final": invalid,
        "example_exact_match": exact / n,
        "numeric_exact_match": exact_numeric / n,
        "field_accuracy": {f: field_correct[f] / n for f in ALL_FIELDS},
        "numeric_field_accuracy": sum(field_correct[f] for f in NUMERIC_FIELDS) / (n * len(NUMERIC_FIELDS)),
        "value_recall": value_hits / value_total if value_total else math.nan,
        "null_precision": tp / (tp + fp) if tp + fp else math.nan,
        "null_recall": tp / (tp + fn) if tp + fn else math.nan,
        "hallucination_rate": halluc / (tp + fn) if tp + fn else math.nan,
        "n_gold_values": value_total,
        "n_gold_nulls": tp + fn,
    }


def latency_summary(rows: list[dict]) -> dict:
    total = [r["timing"]["wall_s"] for r in rows]
    ttft = [r["timing"]["ttft_s"] for r in rows if r["timing"].get("ttft_s") is not None]
    tps = [
        r["timing"]["eval_count"] / (r["timing"]["eval_duration_ns"] / 1e9)
        for r in rows
        if r["timing"].get("eval_duration_ns")
    ]
    ptoks = [r["timing"]["prompt_eval_count"] for r in rows if r["timing"].get("prompt_eval_count")]
    return {
        "latency_p50_s": percentile(total, 50),
        "latency_p95_s": percentile(total, 95),
        "ttft_p50_s": percentile(ttft, 50),
        "ttft_p95_s": percentile(ttft, 95),
        "decode_tok_per_s_mean": statistics.fmean(tps) if tps else math.nan,
        "prompt_tokens_mean": statistics.fmean(ptoks) if ptoks else math.nan,
    }


def example_counts(pred: dict | None, gold: dict) -> dict:
    """Per-example counts behind the numeric metrics (invalid output = all-null, as in :func:`score`)."""
    pred = pred or {f: None for f in ALL_FIELDS}
    gold_null = [f for f in NUMERIC_FIELDS if gold.get(f) is None]
    return {
        "numeric_correct": sum(values_equal(pred.get(f), gold.get(f)) for f in NUMERIC_FIELDS),
        "numeric_total": len(NUMERIC_FIELDS),
        "gold_null": len(gold_null),
        "hallucinated": sum(pred.get(f) is not None for f in gold_null),
    }


def paired_bootstrap(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap of a ratio-of-sums metric, difference b - a.

    ``a[i]`` and ``b[i]`` are (numerator, denominator) for the same example
    under two systems, e.g. (numeric fields correct, 6) for numeric field
    accuracy or (hallucinated, gold-null fields) for the hallucination rate.
    Examples are resampled with replacement and the metric difference is
    recomputed on each resample; the CI is the percentile interval.
    """
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be non-empty and paired")

    def ratio(xs, idx):
        num = sum(xs[i][0] for i in idx)
        den = sum(xs[i][1] for i in idx)
        return num / den if den else math.nan

    n = len(a)
    full = range(n)
    diff = ratio(b, full) - ratio(a, full)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d = ratio(b, idx) - ratio(a, idx)
        if d == d:  # skip NaN (resample without any denominator)
            diffs.append(d)
    diffs.sort()
    lo = percentile(diffs, 100 * alpha / 2)
    hi = percentile(diffs, 100 * (1 - alpha / 2))
    per_ex = [(b[i][0] / b[i][1] if b[i][1] else 0) - (a[i][0] / a[i][1] if a[i][1] else 0) for i in full]
    return {
        "diff": diff,
        "ci_low": lo,
        "ci_high": hi,
        "n": n,
        "n_boot": len(diffs),
        "b_higher": sum(d > 0 for d in per_ex),
        "b_lower": sum(d < 0 for d in per_ex),
        "tied": sum(d == 0 for d in per_ex),
    }
