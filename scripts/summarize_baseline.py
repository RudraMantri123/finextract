"""Aggregate results/runs/*.jsonl into results/baseline_summary.json and Markdown tables.

python scripts/summarize_baseline.py > results/baseline_tables.md
python scripts/summarize_baseline.py --write-docs > results/baseline_tables.md

With ``--write-docs`` the tables in README.md and docs/BASELINE.md that sit between
``<!-- table:NAME -->`` and ``<!-- /table:NAME -->`` markers are regenerated from the
same summaries (accuracy from the main pass, latency/memory from the timing pass).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.metrics import latency_summary, score  # noqa: E402
from finextract.schema import ALL_FIELDS, parse_extraction  # noqa: E402

RUNS = ROOT / "results" / "runs"
sys.path.insert(0, str(ROOT / "scripts"))
from error_analysis import KINDS, analyze  # noqa: E402

# run key (tag without "main_"/"timing_"/"temp_") -> (display name, short name); row order of doc tables.
# The quantisation label is read from Ollama's /api/ps metadata, not from this table.
DISPLAY = {
    "llama3.2_latest": ("llama3.2 3B", "llama3.2 Q4_K_M"),
    "llama3.2_3b-instruct-q5_K_M": ("llama3.2 3B", "llama3.2 Q5_K_M"),
    "llama3.2_3b-instruct-q8_0": ("llama3.2 3B", "llama3.2 Q8_0"),
    "phi4-mini_latest": ("phi4-mini 3.8B", "phi4-mini"),
    "qwen3_8b": ("qwen3 8B", "qwen3:8b"),
    "mistral_7b-instruct": ("mistral 7B", "mistral:7b"),
}
# fine-tuned Qwen3-8B variants (docs/FINETUNE.md): only added to the README results table;
# the docs/BASELINE.md tables stay baseline-only. Same Ollama runner, subset and settings.
FT_DISPLAY = {
    "finextract-qwen3-8b-ctrl": ("qwen3 8B, MLX 4-bit base -> GGUF, untuned control", "control"),
    "finextract-qwen3-8b-sft": ("qwen3 8B + QLoRA SFT", "SFT"),
    "finextract-qwen3-8b-dpo": ("qwen3 8B + QLoRA SFT + DPO", "SFT+DPO"),
}
QUANT_KEYS = ["llama3.2_latest", "llama3.2_3b-instruct-q5_K_M", "llama3.2_3b-instruct-q8_0"]
VARIANT_ORDER = ["table", "table_prior_year", "narrative", "narrative_prior_year", "distractor"]
FIELD_HEADER = {"cash_and_equivalents": "cash"}
ERROR_HEADER = {
    "halluc_copied": "hallucinated, number copied from passage",
    "halluc_invented": "hallucinated, number not in passage",
    "missed": "missed (pred null)",
    "sign": "sign",
    "unit_conversion": "unit conversion",
    "wrong_cell": "wrong cell (other number from passage)",
    "other": "other",
}


def load(tag: str) -> tuple[list[dict], dict]:
    rows = [json.loads(x) for x in open(RUNS / f"{tag}.jsonl", encoding="utf-8")]
    meta_p = RUNS / f"{tag}.meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return rows, meta


def summarize(tag: str) -> dict:
    rows, meta = load(tag)
    s = score((r["pred"], r["gold"]) for r in rows)
    s["valid_first"] = sum(r["valid_first"] for r in rows) / len(rows)
    s["valid_final"] = sum(r["valid_final"] for r in rows) / len(rows)
    s["retries"] = sum(len(r["raw"]) > 1 for r in rows)
    s.update(latency_summary(rows))
    s["peak_ollama_rss_mb"] = meta.get("peak_ollama_rss_mb")
    ps = (meta.get("api_ps") or [{}])[0]
    s["ollama_ps_size_mb"] = round(ps["size"] / 2**20) if ps.get("size") else None
    s["quant"] = ps.get("details", {}).get("quantization_level")
    s["params"] = ps.get("details", {}).get("parameter_size")
    s["model"] = meta.get("model") or rows[0]["model"]
    by_var = defaultdict(list)
    for r in rows:
        by_var[r["variant"]].append((r["pred"], r["gold"]))
    s["by_variant"] = {
        v: {k: score(p)[k] for k in ("n", "numeric_exact_match", "value_recall", "hallucination_rate")}
        for v, p in sorted(by_var.items())
    }
    return s


def fmt(x, pct=True, nd=1):
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def md_table(header: list[str], align: list[str], rows: list[list[str]]) -> str:
    """Markdown table; align entries are "l" or "r"."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def replace_blocks(text: str, blocks: dict[str, str]) -> str:
    """Replace the body between ``<!-- table:NAME -->`` and ``<!-- /table:NAME -->`` for each NAME
    whose markers appear in ``text``; other blocks are ignored, a half-open marker pair raises."""
    for name, body in blocks.items():
        start, end = f"<!-- table:{name} -->", f"<!-- /table:{name} -->"
        if start not in text and end not in text:
            continue
        pat = re.compile(re.escape(start) + r"\n.*?" + re.escape(end), re.S)
        if not pat.search(text):
            raise ValueError(f"unbalanced markers for table {name!r}")
        text = pat.sub(lambda _m, s=start, b=body, e=end: f"{s}\n{b}\n{e}", text, count=1)
    return text


def label(key: str, s: dict) -> str:
    return f"{(DISPLAY | FT_DISPLAY)[key][0]} ({s['quant']})"


def doc_tables(main: dict, timing: dict, temperature: dict, errors: dict) -> dict[str, str]:
    """Doc tables keyed by block name. ``main``/``timing`` map run key -> summarize() output,
    ``temperature`` maps run key -> temperature summary, ``errors`` maps run key -> error Counter."""
    keys = [k for k in DISPLAY if k in main]
    readme_keys = keys + [k for k in FT_DISPLAY if k in main]
    pct, num = (lambda x: fmt(x)), (lambda x, nd=2: fmt(x, False, nd))
    t: dict[str, str] = {}

    def lat(k):  # latency/memory from the timing pass (each model loaded alone)
        return timing.get(k) or {}

    t["readme_results"] = md_table(
        [
            "model (quant)",
            "valid JSON (1st try)",
            "exact, 6 numeric fields",
            "numeric field acc",
            "value recall",
        ]
        + [
            "null precision",
            "null recall",
            "hallucination",
            "p50 / p95 latency s",
            "decode tok/s",
            "/api/ps MiB",
        ],
        ["l"] + ["r"] * 10,
        [
            [label(k, s := main[k]), pct(s["valid_first"]), pct(s["numeric_exact_match"])]
            + [pct(s["numeric_field_accuracy"]), pct(s["value_recall"]), pct(s["null_precision"])]
            + [pct(s["null_recall"]), pct(s["hallucination_rate"])]
            + [f"{num(lat(k).get('latency_p50_s'))} / {num(lat(k).get('latency_p95_s'))}"]
            + [num(lat(k).get("decode_tok_per_s_mean"), 1), str(lat(k).get("ollama_ps_size_mb") or "n/a")]
            for k in readme_keys
        ],
    )
    t["accuracy"] = md_table(
        ["model (quant)", "n", "valid 1st try", "valid after retry", "exact (9 fields)", "exact (6 numeric)"]
        + ["numeric field acc", "value recall", "null precision", "null recall", "hallucination"],
        ["l"] + ["r"] * 10,
        [
            [label(k, s := main[k]), str(s["n"]), pct(s["valid_first"]), pct(s["valid_final"])]
            + [pct(s["example_exact_match"]), pct(s["numeric_exact_match"]), pct(s["numeric_field_accuracy"])]
            + [pct(s["value_recall"]), pct(s["null_precision"]), pct(s["null_recall"])]
            + [pct(s["hallucination_rate"])]
            for k in keys
        ],
    )
    t["fields"] = md_table(
        ["model"] + [FIELD_HEADER.get(f, f) for f in ALL_FIELDS],
        ["l"] + ["r"] * len(ALL_FIELDS),
        [[DISPLAY[k][1]] + [pct(main[k]["field_accuracy"][f]) for f in ALL_FIELDS] for k in keys],
    )
    ns = {v: b["n"] for k in keys for v, b in main[k]["by_variant"].items()}
    variants = [v for v in VARIANT_ORDER if v in ns] + sorted(set(ns) - set(VARIANT_ORDER))
    t["variants"] = md_table(
        ["model"] + [f"{v} (n={ns[v]})" for v in variants],
        ["l"] * (1 + len(variants)),
        [
            [DISPLAY[k][1]]
            + [
                (
                    " / ".join(
                        fmt(main[k]["by_variant"][v][m], nd=0)
                        for m in ("numeric_exact_match", "value_recall", "hallucination_rate")
                    )
                    if v in main[k]["by_variant"]
                    else "-"
                )
                for v in variants
            ]
            for k in keys
        ],
    )
    t["errors"] = md_table(
        ["model", "errors"] + [ERROR_HEADER.get(kind, kind) for kind in KINDS],
        ["l"] + ["r"] * (1 + len(KINDS)),
        [
            [DISPLAY[k][1], str(sum(errors[k].values()))] + [str(errors[k].get(kind, 0)) for kind in KINDS]
            for k in keys
            if k in errors
        ],
    )
    t["quant"] = md_table(
        ["quant", "exact (9)", "exact (6 numeric)", "numeric field acc", "value recall", "null precision"]
        + ["hallucination", "p50 / p95 latency s", "decode tok/s", "/api/ps size MiB", "peak ollama RSS MB"],
        ["l"] + ["r"] * 10,
        [
            [main[k]["quant"], pct(s["example_exact_match"]), pct(s["numeric_exact_match"])]
            + [pct(s["numeric_field_accuracy"]), pct(s["value_recall"]), pct(s["null_precision"])]
            + [pct(s["hallucination_rate"])]
            + [f"{num(lat(k).get('latency_p50_s'))} / {num(lat(k).get('latency_p95_s'))}"]
            + [num(lat(k).get("decode_tok_per_s_mean"), 1), str(lat(k).get("ollama_ps_size_mb") or "n/a")]
            + [num(lat(k).get("peak_ollama_rss_mb"), 0)]
            for k in QUANT_KEYS
            if k in main and (s := main[k])
        ],
    )
    t["latency"] = md_table(
        [
            "model (quant)",
            "n",
            "p50 latency s",
            "p95 latency s",
            "TTFT p50 s",
            "TTFT p95 s",
            "decode tok/s (mean)",
        ]
        + [
            "prompt tok (mean)",
            "/api/ps size MiB",
            "peak ollama RSS MB",
            "outputs identical to accuracy pass",
        ],
        ["l"] + ["r"] * 10,
        [
            [label(k, main[k]), str(s["n"]), num(s["latency_p50_s"]), num(s["latency_p95_s"])]
            + [num(s["ttft_p50_s"]), num(s["ttft_p95_s"]), num(s["decode_tok_per_s_mean"], 1)]
            + [
                num(s["prompt_tokens_mean"], 0),
                str(s["ollama_ps_size_mb"] or "n/a"),
                num(s["peak_ollama_rss_mb"], 0),
            ]
            + [fmt(s.get("identical_to_main"))]
            for k in keys
            if (s := timing.get(k))
        ],
    )
    t["temperature"] = md_table(
        ["model", "T=0 exact (9)", "T=0 numeric field acc", "T=0.7 exact (9), mean ± sd"]
        + [
            "T=0.7 numeric field acc, mean ± sd",
            "T=0.7 valid 1st try",
            "examples with identical output across the 3 seeds",
        ],
        ["l"] + ["r"] * 6,
        [
            [DISPLAY[k][1], pct(g["t0"]["example_exact_match"]), pct(g["t0"]["numeric_field_accuracy"])]
            + [
                f"{pct(g['t07_' + m + '_mean'])} ± {pct(g['t07_' + m + '_sd'])}"
                for m in ("example_exact_match", "numeric_field_accuracy")
            ]
            + [fmt(g["t07_valid_first_mean"], nd=0), pct(g["t07_identical_across_seeds"])]
            for k in DISPLAY
            if (g := temperature.get(k)) and g.get("t0") and g["t07_runs"]
        ],
    )
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-docs", action="store_true", help="regenerate marked tables in README/BASELINE")
    args = ap.parse_args()
    out: dict = {"main": {}, "temperature": {}, "other": {}}
    tags = sorted(p.stem for p in RUNS.glob("*.jsonl"))
    for t in tags:
        if t.startswith("main_") or t.startswith("noschema_"):
            out["main"][t] = summarize(t)

    print("## Main runs (test subset, temperature 0)\n")
    print(
        "| run | model (quant) | n | valid 1st try | valid after retry | example exact (9 fields) | example exact (6 numeric) | numeric field acc"
        " | value recall | null precision | null recall | hallucination | p50 latency s | p95 latency s"
        " | TTFT p50 s | decode tok/s | prompt tok | peak RSS MB | /api/ps MB |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t, s in out["main"].items():
        print(
            f"| {t} | {s['model']} ({s['quant']}) | {s['n']} | {fmt(s['valid_first'])} | {fmt(s['valid_final'])}"
            f" | {fmt(s['example_exact_match'])} | {fmt(s['numeric_exact_match'])} | {fmt(s['numeric_field_accuracy'])} | {fmt(s['value_recall'])}"
            f" | {fmt(s['null_precision'])} | {fmt(s['null_recall'])} | {fmt(s['hallucination_rate'])}"
            f" | {fmt(s['latency_p50_s'], False, 2)} | {fmt(s['latency_p95_s'], False, 2)}"
            f" | {fmt(s['ttft_p50_s'], False, 2)} | {fmt(s['decode_tok_per_s_mean'], False, 1)}"
            f" | {fmt(s['prompt_tokens_mean'], False, 0)} | {s['peak_ollama_rss_mb']} | {s['ollama_ps_size_mb']} |"
        )

    for t in [t for t in out["main"] if t.startswith("noschema_")]:
        rows, _ = load(t)
        pairs, ok = [], 0
        for r in rows:
            pred = None
            for raw in r["raw"]:
                m = re.search(r"\{.*\}", raw, re.S)
                try:
                    pred = parse_extraction(m.group(0)).model_dump() if m else None
                except ValueError:
                    pred = None
                if pred is not None:
                    break
            ok += pred is not None
            pairs.append((pred, r["gold"]))
        ls = score(pairs)
        out["other"][f"{t}_lenient"] = ls | {"parsed": ok / len(rows)}
        print(
            f"\n{t} with lenient parsing (first {{...}} block, e.g. inside ``` fences): parsed {fmt(ok / len(rows))},"
            f" example exact (9) {fmt(ls['example_exact_match'])}, exact (6 numeric) {fmt(ls['numeric_exact_match'])},"
            f" numeric field acc {fmt(ls['numeric_field_accuracy'])}, value recall {fmt(ls['value_recall'])},"
            f" null precision {fmt(ls['null_precision'])}, null recall {fmt(ls['null_recall'])},"
            f" hallucination {fmt(ls['hallucination_rate'])}"
        )

    print("\n## Per-field accuracy (null==null counts as correct)\n")
    print("| run | " + " | ".join(ALL_FIELDS) + " |")
    print("|---|" + "---:|" * len(ALL_FIELDS))
    for t, s in out["main"].items():
        print(f"| {t} | " + " | ".join(fmt(s["field_accuracy"][f]) for f in ALL_FIELDS) + " |")

    print("\n## By variant (numeric exact match / value recall / hallucination rate)\n")
    variants = sorted({v for s in out["main"].values() for v in s["by_variant"]})
    print("| run | " + " | ".join(variants) + " |")
    print("|---|" + "---|" * len(variants))
    for t, s in out["main"].items():
        cells = []
        for v in variants:
            b = s["by_variant"].get(v)
            cells.append(
                f"n={b['n']}: {fmt(b['numeric_exact_match'], nd=0)} / {fmt(b['value_recall'], nd=0)}"
                f" / {fmt(b['hallucination_rate'], nd=0)}"
                if b
                else "-"
            )
        print(f"| {t} | " + " | ".join(cells) + " |")

    # clean latency/memory re-runs (other models unloaded) + T=0 reproducibility
    timing = [t for t in tags if t.startswith("timing_")]
    if timing:
        print("\n## Latency and memory, re-run with other models unloaded (same subset, T=0)\n")
        print(
            "| model (quant) | n | p50 latency s | p95 latency s | TTFT p50 s | TTFT p95 s | decode tok/s"
            " | peak ollama RSS MB | /api/ps size MB | outputs identical to first pass | exact match (re-run) |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in timing:
        s = summarize(t)
        first = RUNS / f"main_{t[len('timing_'):]}.jsonl"
        ident = "n/a"
        if first.exists():
            a = {r["id"]: r["pred"] for r in load(first.stem)[0]}
            b = {r["id"]: r["pred"] for r in load(t)[0]}
            common = set(a) & set(b)
            s["identical_to_main"] = sum(a[i] == b[i] for i in common) / max(1, len(common))
            ident = fmt(s["identical_to_main"])
        out["other"][t] = s
        print(
            f"| {s['model']} ({s['quant']}) | {s['n']} | {fmt(s['latency_p50_s'], False, 2)}"
            f" | {fmt(s['latency_p95_s'], False, 2)} | {fmt(s['ttft_p50_s'], False, 2)}"
            f" | {fmt(s['ttft_p95_s'], False, 2)} | {fmt(s['decode_tok_per_s_mean'], False, 1)}"
            f" | {s['peak_ollama_rss_mb']} | {s['ollama_ps_size_mb']} | {ident} | {fmt(s['example_exact_match'])} |"
        )

    # temperature study
    groups = defaultdict(dict)
    for t in tags:
        if t.startswith("temp_"):
            model_tag, setting = t[len("temp_") :].rsplit("_t", 1)
            groups[model_tag]["t" + setting] = t
    if groups:
        print("\n## Temperature study (fixed 50-example subset)\n")
        print(
            "| model | T=0 exact | T=0 numeric acc | T=0.7 exact (mean ± sd, 3 seeds) | T=0.7 numeric acc"
            " (mean ± sd) | T=0.7 valid 1st try (mean) | identical outputs across 3 seeds |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|")
    for model_tag, runs in sorted(groups.items()):
        t0 = summarize(runs["t0"]) if "t0" in runs else None
        hot = [k for k in runs if k.startswith("t07")]
        hs = [summarize(runs[k]) for k in sorted(hot)]
        ex = [h["example_exact_match"] for h in hs]
        na = [h["numeric_field_accuracy"] for h in hs]
        vf = [h["valid_first"] for h in hs]
        preds = defaultdict(list)
        for k in sorted(hot):
            for r in load(runs[k])[0]:
                preds[r["id"]].append(json.dumps(r["pred"], sort_keys=True))
        same = sum(len(set(v)) == 1 for v in preds.values() if len(v) == len(hot)) / max(1, len(preds))
        out["temperature"][model_tag] = {
            "t0": t0
            and {k: t0[k] for k in ("n", "example_exact_match", "numeric_field_accuracy", "valid_first")},
            "t07_runs": [
                {k: h[k] for k in ("n", "example_exact_match", "numeric_field_accuracy", "valid_first")}
                for h in hs
            ],
            "t07_identical_across_seeds": same,
        }

        def sd(xs):
            return statistics.stdev(xs) if len(xs) > 1 else float("nan")

        for name, xs in (("example_exact_match", ex), ("numeric_field_accuracy", na), ("valid_first", vf)):
            out["temperature"][model_tag][f"t07_{name}_mean"] = statistics.fmean(xs) if xs else float("nan")
            out["temperature"][model_tag][f"t07_{name}_sd"] = sd(xs)

        print(
            f"| {model_tag} | {fmt(t0['example_exact_match']) if t0 else 'n/a'}"
            f" | {fmt(t0['numeric_field_accuracy']) if t0 else 'n/a'}"
            f" | {fmt(statistics.fmean(ex)) if ex else 'n/a'} ± {fmt(sd(ex)) if ex else ''}"
            f" | {fmt(statistics.fmean(na)) if na else 'n/a'} ± {fmt(sd(na)) if na else ''}"
            f" | {fmt(statistics.fmean(vf)) if vf else 'n/a'} | {fmt(same)} |"
        )

    (ROOT / "results" / "baseline_summary.json").write_text(json.dumps(out, indent=2))

    if args.write_docs:
        main_by_key = {t[len("main_") :]: s for t, s in out["main"].items() if t.startswith("main_")}
        timing_by_key = {t[len("timing_") :]: s for t, s in out["other"].items() if t.startswith("timing_")}
        errors = {t[len("main_") :]: c for t, c in analyze().items() if t.startswith("main_")}
        blocks = doc_tables(main_by_key, timing_by_key, out["temperature"], errors)
        for doc in (ROOT / "README.md", ROOT / "docs" / "BASELINE.md"):
            doc.write_text(replace_blocks(doc.read_text(encoding="utf-8"), blocks), encoding="utf-8")
        if any(k in main_by_key for k in FT_DISPLAY):  # fine-tuning tables in docs/FINETUNE.md
            from summarize_finetune import build

            ft_summary, ft_blocks = build()
            (ROOT / "results" / "finetune_summary.json").write_text(json.dumps(ft_summary, indent=2))
            doc = ROOT / "docs" / "FINETUNE.md"
            doc.write_text(replace_blocks(doc.read_text(encoding="utf-8"), ft_blocks), encoding="utf-8")


if __name__ == "__main__":
    main()
