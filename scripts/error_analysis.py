"""Classify numeric-field errors of the main runs.

For every numeric field where prediction != gold:
  * gold null, prediction copied from a number in the passage  -> "halluc_copied"
  * gold null, prediction not found in the passage              -> "halluc_invented"
  * gold value, prediction null                                 -> "missed"
  * |pred| == |gold|, sign differs                              -> "sign"
  * pred == gold x 1e3/1e6/1e9 (or gold / ...)                  -> "unit_conversion"
  * pred is another number written in the passage               -> "wrong_cell" (row/column/year)
  * anything else                                               -> "other"

    python scripts/error_analysis.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.align import find_mentions  # noqa: E402
from finextract.metrics import values_equal  # noqa: E402
from finextract.schema import NUMERIC_FIELDS  # noqa: E402

KINDS = ["halluc_copied", "halluc_invented", "missed", "sign", "unit_conversion", "wrong_cell", "other"]


def classify(pv, gv, passage_numbers: set[float]) -> str:
    in_passage = pv is not None and any(abs(abs(pv) - n) < 0.005 for n in passage_numbers)
    if gv is None:
        return "halluc_copied" if in_passage else "halluc_invented"
    if pv is None:
        return "missed"
    if abs(abs(pv) - abs(gv)) < 0.005:
        return "sign"
    for s in (1e3, 1e6, 1e9):
        if abs(pv - gv * s) <= 0.5 * s or (gv and abs(pv * s - gv) <= 0.005 * s):
            return "unit_conversion"
    return "wrong_cell" if in_passage else "other"


def analyze() -> dict[str, collections.Counter]:
    """Error-kind counts per main/noschema run, keyed by run tag."""
    passages = {}
    for line in open(ROOT / "data" / "processed" / "test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        passages[r["id"]] = r["passage"]
    out: dict[str, collections.Counter] = {}
    for path in sorted((ROOT / "results" / "runs").glob("*.jsonl")):
        if not (path.stem.startswith("main_") or path.stem.startswith("noschema_")):
            continue
        c: collections.Counter = collections.Counter()
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            pred = r["pred"] or {f: None for f in NUMERIC_FIELDS}
            nums = {m.value for m in find_mentions(passages[r["id"]])}
            for f in NUMERIC_FIELDS:
                if not values_equal(pred[f], r["gold"][f]):
                    c[classify(pred[f], r["gold"][f], nums)] += 1
        out[path.stem] = c
    return out


def main() -> None:
    out = analyze()
    print("| run | errors | " + " | ".join(KINDS) + " |")
    print("|---|---:|" + "---:|" * len(KINDS))
    for tag, c in out.items():
        print(f"| {tag} | {sum(c.values())} | " + " | ".join(str(c[k]) for k in KINDS) + " |")
    path = ROOT / "results" / "error_analysis.json"
    path.write_text(json.dumps({k: dict(v) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
