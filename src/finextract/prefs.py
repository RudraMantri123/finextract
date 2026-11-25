"""Rank sampled extractions with the task metric and build DPO preference pairs.

A sample's utility is computed with the same equality rule as the evaluation
(:func:`finextract.metrics.values_equal`) and the same Pydantic schema:

* invalid JSON / schema violation -> ``INVALID_UTILITY`` (worst);
* otherwise: number of the 9 fields that are exactly right, minus
  ``HALLUC_PENALTY`` for every numeric field where the gold is null and the
  sample wrote a number (a hallucination already costs that field, the penalty
  makes it worse than an equally sized miss).

A pair (chosen, rejected) is kept only where the metric separates the samples:
best utility minus worst utility >= ``min_gap`` and the two texts differ.
"""

from __future__ import annotations

from dataclasses import dataclass

from .metrics import values_equal
from .schema import ALL_FIELDS, NUMERIC_FIELDS, parse_extraction

HALLUC_PENALTY = 1.0
INVALID_UTILITY = -10.0


@dataclass(frozen=True)
class Scored:
    text: str
    utility: float
    valid: bool
    fields_correct: int
    numeric_correct: int
    hallucinated: int


def score_sample(raw: str, gold: dict) -> Scored:
    try:
        pred = parse_extraction(raw).model_dump()
    except ValueError:  # pydantic.ValidationError subclasses ValueError; so does JSON decoding
        return Scored(raw, INVALID_UTILITY, False, 0, 0, 0)
    fields = sum(values_equal(pred[f], gold.get(f)) for f in ALL_FIELDS)
    numeric = sum(values_equal(pred[f], gold.get(f)) for f in NUMERIC_FIELDS)
    halluc = sum(gold.get(f) is None and pred[f] is not None for f in NUMERIC_FIELDS)
    return Scored(raw, fields - HALLUC_PENALTY * halluc, True, fields, numeric, halluc)


def rank_samples(samples: list[str], gold: dict) -> list[Scored]:
    """Score and sort best-first; ties keep sampling order (stable sort)."""
    scored = [score_sample(s.strip(), gold) for s in samples]
    return sorted(scored, key=lambda s: -s.utility)


def build_pair(samples: list[str], gold: dict, min_gap: float = 1.0) -> dict | None:
    """(chosen, rejected) = (best, worst) sample if the metric separates them, else None."""
    if len(samples) < 2:
        return None
    ranked = rank_samples(samples, gold)
    best, worst = ranked[0], ranked[-1]
    if best.utility - worst.utility < min_gap or best.text == worst.text:
        return None
    return {
        "chosen": best.text,
        "rejected": worst.text,
        "chosen_utility": best.utility,
        "rejected_utility": worst.utility,
        "chosen_fields_correct": best.fields_correct,
        "rejected_fields_correct": worst.fields_correct,
        "rejected_hallucinated": worst.hallucinated,
        "rejected_valid": worst.valid,
    }
