"""Before/after tables for the fine-tuning runs (docs/FINETUNE.md) with paired bootstrap CIs.

    python scripts/summarize_finetune.py               # print tables, write results/finetune_summary.json
    python scripts/summarize_finetune.py --write-docs  # also regenerate marked tables in docs/FINETUNE.md

All variants are Ollama runs of ``finextract.run_ollama`` on the same 249-example
test subset (T=0, schema-constrained), so the only difference is the weights.
Accuracy comes from the ``main_*`` run; latency/memory from the ``timing_*``
re-run when one exists (each model loaded alone), else from the main run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from error_analysis import KINDS, analyze  # noqa: E402
from summarize_baseline import (  # noqa: E402
    ERROR_HEADER,
    FIELD_HEADER,
    RUNS,
    VARIANT_ORDER,
    fmt,
    load,
    md_table,
    replace_blocks,
    summarize,
)

from finextract.metrics import example_counts, paired_bootstrap, values_equal  # noqa: E402
from finextract.schema import ALL_FIELDS, META_FIELDS  # noqa: E402

# run key -> label; row order of the tables
VARIANTS = {
    "qwen3_8b": "qwen3:8b (Ollama library GGUF)",
    "finextract-qwen3-8b-ctrl": "control: MLX 4-bit base -> GGUF, no training",
    "finextract-qwen3-8b-sft": "SFT (QLoRA)",
    "finextract-qwen3-8b-dpo": "SFT + DPO",
}
SHORT = {
    "qwen3_8b": "qwen3:8b",
    "finextract-qwen3-8b-ctrl": "control",
    "finextract-qwen3-8b-sft": "SFT",
    "finextract-qwen3-8b-dpo": "SFT+DPO",
}
# (a, b, question): differences are b - a
COMPARISONS = [
    ("qwen3_8b", "finextract-qwen3-8b-ctrl", "conversion path (control vs library GGUF)"),
    (
        "finextract-qwen3-8b-ctrl",
        "finextract-qwen3-8b-sft",
        "SFT vs base (both via the same conversion path)",
    ),
    ("qwen3_8b", "finextract-qwen3-8b-sft", "SFT vs the baseline qwen3:8b"),
    ("finextract-qwen3-8b-sft", "finextract-qwen3-8b-dpo", "DPO vs SFT"),
    ("qwen3_8b", "finextract-qwen3-8b-dpo", "SFT+DPO vs the baseline qwen3:8b"),
]


def by_id(key: str) -> dict[str, dict]:
    return {r["id"]: r for r in load(f"main_{key}")[0]}


def bootstrap_rows(keys: list[str], n_boot: int) -> list[dict]:
    rows = {k: by_id(k) for k in keys}
    out = []
    for a, b, question in COMPARISONS:
        if a not in rows or b not in rows:
            continue
        ids = sorted(rows[a])
        if sorted(rows[b]) != ids:
            raise ValueError(f"{a} and {b} were not run on the same examples")
        ca = [example_counts(rows[a][i]["pred"], rows[a][i]["gold"]) for i in ids]
        cb = [example_counts(rows[b][i]["pred"], rows[b][i]["gold"]) for i in ids]
        res = {"a": a, "b": b, "question": question}
        for name, num, den in (
            ("numeric_field_accuracy", "numeric_correct", "numeric_total"),
            ("hallucination_rate", "hallucinated", "gold_null"),
        ):
            res[name] = paired_bootstrap(
                [(c[num], c[den]) for c in ca], [(c[num], c[den]) for c in cb], n_boot=n_boot, seed=0
            )
        ea = [(float(c["numeric_correct"] == 6), 1.0) for c in ca]
        eb = [(float(c["numeric_correct"] == 6), 1.0) for c in cb]
        res["numeric_exact_match"] = paired_bootstrap(ea, eb, n_boot=n_boot, seed=0)
        out.append(res)
    return out


def transitions(a: str, b: str) -> dict:
    ra, rb = by_id(a), by_id(b)
    c = Counter()
    for i in ra:
        ok_a = example_counts(ra[i]["pred"], ra[i]["gold"])["numeric_correct"] == 6
        ok_b = example_counts(rb[i]["pred"], rb[i]["gold"])["numeric_correct"] == 6
        c[
            {(True, True): "both_right", (False, False): "both_wrong", (False, True): "fixed"}.get(
                (ok_a, ok_b), "broken"
            )
        ] += 1
    return dict(c)


def meta_null_behaviour(key: str) -> dict:
    """How often each meta field is filled in where the gold is null, and missed where it is not."""
    out = {}
    for f in META_FIELDS:
        filled = missed = wrong = gold_null = gold_val = 0
        for r in by_id(key).values():
            p = (r["pred"] or {}).get(f)
            g = r["gold"].get(f)
            if g is None:
                gold_null += 1
                filled += p is not None
            else:
                gold_val += 1
                missed += p is None
                wrong += p is not None and not values_equal(p, g)
        out[f] = {"gold_null": gold_null, "filled_when_null": filled, "gold_value": gold_val}
        out[f] |= {"missed": missed, "wrong_value": wrong}
    return out


def ci(d: dict, pts: bool = True) -> str:
    s = 100 if pts else 1
    return f"{s * d['diff']:+.1f} [{s * d['ci_low']:+.1f}, {s * d['ci_high']:+.1f}]"


def tables(main: dict, lat: dict, boots: list[dict], errors: dict, meta: dict, trans: dict) -> dict[str, str]:
    keys = [k for k in VARIANTS if k in main]
    pct = fmt
    t = {}
    t["ft_results"] = md_table(
        ["variant", "valid 1st try", "exact (9 fields)", "exact (6 numeric)", "numeric field acc"]
        + ["value recall", "null precision", "null recall", "hallucination", "p50 / p95 latency s"]
        + ["decode tok/s", "/api/ps MiB", "peak ollama RSS MB"],
        ["l"] + ["r"] * 12,
        [
            [VARIANTS[k], pct(s["valid_first"]), pct(s["example_exact_match"]), pct(s["numeric_exact_match"])]
            + [pct(s["numeric_field_accuracy"]), pct(s["value_recall"]), pct(s["null_precision"])]
            + [pct(s["null_recall"]), pct(s["hallucination_rate"])]
            + [f"{fmt(lat[k]['latency_p50_s'], False, 2)} / {fmt(lat[k]['latency_p95_s'], False, 2)}"]
            + [fmt(lat[k]["decode_tok_per_s_mean"], False, 1), str(lat[k]["ollama_ps_size_mb"] or "n/a")]
            + [fmt(lat[k]["peak_ollama_rss_mb"], False, 0)]
            for k in keys
            if (s := main[k])
        ],
    )
    t["ft_bootstrap"] = md_table(
        ["comparison (b - a)", "numeric field acc, pts [95% CI]", "hallucination, pts [95% CI]"]
        + ["exact (6 numeric), pts [95% CI]", "examples b more / fewer numeric fields right / tied"],
        ["l", "r", "r", "r", "r"],
        [
            [f"{b['question']}: {SHORT[b['b']]} - {SHORT[b['a']]}"]
            + [ci(b["numeric_field_accuracy"]), ci(b["hallucination_rate"]), ci(b["numeric_exact_match"])]
            + [
                f"{b['numeric_field_accuracy']['b_higher']} / {b['numeric_field_accuracy']['b_lower']}"
                f" / {b['numeric_field_accuracy']['tied']}"
            ]
            for b in boots
        ],
    )
    t["ft_fields"] = md_table(
        ["variant"] + [FIELD_HEADER.get(f, f) for f in ALL_FIELDS],
        ["l"] + ["r"] * len(ALL_FIELDS),
        [[SHORT[k]] + [pct(main[k]["field_accuracy"][f]) for f in ALL_FIELDS] for k in keys],
    )
    ns = {v: b["n"] for k in keys for v, b in main[k]["by_variant"].items()}
    variants = [v for v in VARIANT_ORDER if v in ns]
    t["ft_variants"] = md_table(
        ["variant"] + [f"{v} (n={ns[v]})" for v in variants],
        ["l"] * (1 + len(variants)),
        [
            [SHORT[k]]
            + [
                " / ".join(
                    fmt(main[k]["by_variant"][v][m], nd=0)
                    for m in ("numeric_exact_match", "value_recall", "hallucination_rate")
                )
                for v in variants
            ]
            for k in keys
        ],
    )
    t["ft_errors"] = md_table(
        ["variant", "errors"] + [ERROR_HEADER.get(kind, kind) for kind in KINDS],
        ["l"] + ["r"] * (1 + len(KINDS)),
        [
            [SHORT[k], str(sum(errors[k].values()))] + [str(errors[k].get(kind, 0)) for kind in KINDS]
            for k in keys
        ],
    )
    t["ft_meta"] = md_table(
        ["variant"]
        + [f"{f}: filled when gold null (of {meta[keys[0]][f]['gold_null']})" for f in META_FIELDS]
        + [f"{f}: missed / wrong (of {meta[keys[0]][f]['gold_value']})" for f in META_FIELDS],
        ["l"] + ["r"] * 6,
        [
            [SHORT[k]]
            + [str(meta[k][f]["filled_when_null"]) for f in META_FIELDS]
            + [f"{meta[k][f]['missed']} / {meta[k][f]['wrong_value']}" for f in META_FIELDS]
            for k in keys
        ],
    )
    t["ft_transitions"] = md_table(
        ["a -> b", "fixed (wrong -> right)", "broken (right -> wrong)", "both right", "both wrong"],
        ["l", "r", "r", "r", "r"],
        [
            [name, str(c.get("fixed", 0)), str(c.get("broken", 0)), str(c.get("both_right", 0))]
            + [str(c.get("both_wrong", 0))]
            for name, c in trans.items()
        ],
    )
    return t


def build(n_boot: int = 10_000) -> tuple[dict, dict[str, str]]:
    keys = [k for k in VARIANTS if (RUNS / f"main_{k}.jsonl").exists()]
    main = {k: summarize(f"main_{k}") for k in keys}
    lat = {k: summarize(f"timing_{k}") if (RUNS / f"timing_{k}.jsonl").exists() else main[k] for k in keys}
    errs = analyze()
    errors = {k: errs[f"main_{k}"] for k in keys}
    meta = {k: meta_null_behaviour(k) for k in keys}
    boots = bootstrap_rows(keys, n_boot)
    trans = {}
    for a, b, _ in COMPARISONS:
        if a in keys and b in keys and a != "qwen3_8b":
            trans[f"{SHORT[a]} -> {SHORT[b]}"] = transitions(a, b)
    summary = {
        "main": main,
        "latency_source": {k: "timing" if lat[k] is not main[k] else "main" for k in keys},
        "bootstrap": boots,
        "errors": {k: dict(v) for k, v in errors.items()},
        "meta_null_behaviour": meta,
        "transitions_numeric_exact": trans,
    }
    return summary, tables(main, lat, boots, errors, meta, trans)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-docs", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    summary, blocks = build(args.n_boot)
    (ROOT / "results" / "finetune_summary.json").write_text(json.dumps(summary, indent=2))
    for name, body in blocks.items():
        print(f"## {name}\n\n{body}\n")
    if args.write_docs:
        doc = ROOT / "docs" / "FINETUNE.md"
        doc.write_text(replace_blocks(doc.read_text(encoding="utf-8"), blocks), encoding="utf-8")


if __name__ == "__main__":
    main()
