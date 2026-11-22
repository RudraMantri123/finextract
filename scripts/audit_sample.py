"""Print a random sample of test examples for a manual label audit.

For each example: the target, the evidence the aligner used, the table header
lines, and every passage line that names a target field, so a reviewer can
check both the non-null values and that null fields are really absent.

    python scripts/audit_sample.py --n 30 --seed 2026 > results/audit_sample.txt
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finextract.align import FIELD_CONTEXT  # noqa: E402

ANY = re.compile(
    "|".join(p.pattern for p in FIELD_CONTEXT.values()) + r"|in (millions|thousands|billions)", re.I
)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--split", default="test")
args = ap.parse_args()
root = Path(__file__).resolve().parents[1]
rows = [json.loads(x) for x in open(root / "data" / "processed" / f"{args.split}.jsonl")]
random.Random(args.seed).shuffle(rows)
for i, r in enumerate(rows[: args.n], 1):
    t = {k: v for k, v in r["target"].items() if v is not None}
    print(f"### {i}. {r['id']}  target FY{r['fiscal_year']} (period_end {r['source']['period_end']})")
    print("TARGET:", json.dumps(t))
    print("XBRL  :", json.dumps(r["source"]["xbrl_values"]))
    for f, ev in r["evidence"].items():
        print(f"  ev {f}: {ev['text']!r} <- {ev['context'][:110]!r}")
    fye = r["target"]["fiscal_year_end"]
    end = r["source"]["period_end"]
    import calendar

    y, mo, d = (int(x) for x in end.split("-"))
    md = re.search(
        rf"\b({calendar.month_name[mo]}|{calendar.month_abbr[mo]}\.?|Sept\.?)\s+{d}\b[^|\n]{{0,12}}",
        r["passage"],
        re.I,
    )
    print(f"  fiscal_year_end={fye}; date mention: {md.group(0) if md else None!r}")
    lines = r["passage"].split("\n")
    shown = 0
    for j, ln in enumerate(lines):
        if j < 3 and ln.startswith("|") or ANY.search(ln):
            seg = ln
            if not ln.startswith("|"):  # long prose: show keyword windows
                seg = " ... ".join(ln[max(0, m.start() - 120) : m.end() + 120] for m in ANY.finditer(ln))
            print("   |", seg[:900])
            shown += 1
            if shown > 25:
                break
    print()
