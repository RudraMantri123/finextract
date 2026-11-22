"""Counts, field coverage and null rates per split -> results/dataset_stats.json (+ Markdown on stdout)."""

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.schema import ALL_FIELDS, NUMERIC_FIELDS  # noqa: E402

out = {}
for name in ("train", "val", "test"):
    rows = [json.loads(x) for x in open(ROOT / "data" / "processed" / f"{name}.jsonl", encoding="utf-8")]
    n = len(rows)
    nonnull = {f: sum(r["target"][f] is not None for r in rows) for f in ALL_FIELDS}
    out[name] = {
        "examples": n,
        "companies": len({r["ticker"] for r in rows}),
        "filings": len({r["source"]["accession"] for r in rows}),
        "tickers": sorted({r["ticker"] for r in rows}),
        "variants": dict(collections.Counter(r["variant"] for r in rows)),
        "all_numeric_null": sum(all(r["target"][f] is None for f in NUMERIC_FIELDS) for r in rows),
        "non_null": nonnull,
        "null_rate": {f: 1 - nonnull[f] / n for f in ALL_FIELDS},
        "units": dict(collections.Counter(str(r["target"]["unit"]) for r in rows)),
        "negative_values": sum(any((r["target"][f] or 0) < 0 for f in NUMERIC_FIELDS) for r in rows),
        "passage_chars_mean": sum(len(r["passage"]) for r in rows) / n,
        "passage_chars_max": max(len(r["passage"]) for r in rows),
        "concepts": dict(collections.Counter(c for r in rows for c in r["source"]["concepts"].values())),
    }
(ROOT / "results" / "dataset_stats.json").write_text(json.dumps(out, indent=2))

tot = {k: sum(out[s][k] for s in out) for k in ("examples", "companies", "filings", "all_numeric_null")}
print(f"Total: {tot}\n")
print("| split | examples | companies | filings | all-null (numeric) |")
print("|---|---:|---:|---:|---:|")
for s, d in out.items():
    share = d["all_numeric_null"] / d["examples"]
    cells = [s, d["examples"], d["companies"], d["filings"], f"{d['all_numeric_null']} ({share:.0%})"]
    print("| " + " | ".join(str(c) for c in cells) + " |")
print("\n| variant | " + " | ".join(out) + " |\n|---|" + "---:|" * len(out))
for v in sorted({v for d in out.values() for v in d["variants"]}):
    print(f"| {v} | " + " | ".join(str(d["variants"].get(v, 0)) for d in out.values()) + " |")
print(
    "\n| field | " + " | ".join(f"{s} non-null (null rate)" for s in out) + " |\n|---|" + "---:|" * len(out)
)
for f in ALL_FIELDS:
    print(
        f"| {f} | " + " | ".join(f"{d['non_null'][f]} ({d['null_rate'][f]:.0%})" for d in out.values()) + " |"
    )
print("\nunits:", {s: d["units"] for s, d in out.items()})
print("negatives:", {s: d["negative_values"] for s, d in out.items()})
print(
    "passage chars mean/max:",
    {s: (round(d["passage_chars_mean"]), d["passage_chars_max"]) for s, d in out.items()},
)
allc = collections.Counter()
for d in out.values():
    allc.update(d["concepts"])
print("concepts used:", dict(allc))
for s, d in out.items():
    print(s, d["tickers"])
