"""Aggregate results/runs/*.jsonl into results/baseline_summary.json and Markdown tables.

python scripts/summarize_baseline.py > results/baseline_tables.md
"""

from __future__ import annotations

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


def main() -> None:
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
            ident = fmt(sum(a[i] == b[i] for i in common) / max(1, len(common)))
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

        print(
            f"| {model_tag} | {fmt(t0['example_exact_match']) if t0 else 'n/a'}"
            f" | {fmt(t0['numeric_field_accuracy']) if t0 else 'n/a'}"
            f" | {fmt(statistics.fmean(ex)) if ex else 'n/a'} ± {fmt(sd(ex)) if ex else ''}"
            f" | {fmt(statistics.fmean(na)) if na else 'n/a'} ± {fmt(sd(na)) if na else ''}"
            f" | {fmt(statistics.fmean(vf)) if vf else 'n/a'} | {fmt(same)} |"
        )

    (ROOT / "results" / "baseline_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
