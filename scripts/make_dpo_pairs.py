"""Build DPO preference pairs from the SFT model's own samples.

For each training prompt, sample K completions from the SFT model
(temperature > 0), score each with the task metric (fraction of the 9 fields
exactly right; invalid JSON = -1), and keep (best, worst) as (chosen, rejected)
when the gap is at least --min-gap. If no sample is fully correct, the gold
JSON is used as "chosen" (--gold-chosen, on by default) so the pair always
prefers the correct answer over a real model mistake.

    python scripts/make_dpo_pairs.py --adapter runs/sft-qwen3-8b --out data/dpo/pairs.jsonl

GPU required; not run on the Mac where the dataset was built.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from hf_common import field_score, generate, load_model, load_rows, prompt_text

from finextract.prompts import target_json  # hf_common puts src/ on sys.path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", required=True, help="SFT LoRA adapter dir")
    ap.add_argument("--split", default="train")
    ap.add_argument("--k", type=int, default=4, help="samples per prompt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--min-gap", type=float, default=1 / 9, help="min score gap (1 field)")
    ap.add_argument("--gold-chosen", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="data/dpo/pairs.jsonl")
    args = ap.parse_args()

    rows = load_rows(args.split)
    random.Random(13).shuffle(rows)
    rows = rows[: args.limit]
    model, tok = load_model(args.base, args.adapter)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"prompts": 0, "pairs": 0, "all_samples_correct": 0, "gold_used_as_chosen": 0}
    with out.open("w", encoding="utf-8") as fh:
        for i in range(0, len(rows), args.batch):
            batch = rows[i : i + args.batch]
            prompts = [prompt_text(tok, r) for r in batch]
            samples = generate(model, tok, prompts, num_return_sequences=args.k, temperature=args.temperature)
            for r, prompt, outs in zip(batch, prompts, samples, strict=True):
                stats["prompts"] += 1
                scored = sorted(((field_score(o, r["target"])[0], o) for o in outs), key=lambda x: -x[0])
                best_s, best = scored[0]
                worst_s, worst = scored[-1]
                if worst_s >= 1.0:
                    stats["all_samples_correct"] += 1
                    continue
                if best_s < 1.0 and args.gold_chosen:
                    best_s, best = 1.0, target_json(r["target"])
                    stats["gold_used_as_chosen"] += 1
                if best_s - worst_s < args.min_gap:
                    continue
                fh.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "prompt": prompt,
                            "chosen": best,
                            "rejected": worst,
                            "chosen_score": best_s,
                            "rejected_score": worst_s,
                        }
                    )
                    + "\n"
                )
                stats["pairs"] += 1
            print(f"{min(i + args.batch, len(rows))}/{len(rows)} {stats}", flush=True)
    (out.with_suffix(".stats.json")).write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
