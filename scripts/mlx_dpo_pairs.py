"""Sample the SFT model (MLX) and build on-policy DPO preference pairs, the Mac
counterpart of make_dpo_pairs.py.

    python scripts/mlx_dpo_pairs.py --adapter runs/mlx-sft/best --split train --limit 1000 \
        --out data/dpo/mlx_train
    python scripts/mlx_dpo_pairs.py --adapter runs/mlx-sft/best --split val --out data/dpo/mlx_val

For each prompt the SFT model (4-bit base + LoRA adapter) is sampled K times
at temperature T > 0 with the exact inference prompt (``finextract.chatfmt``).
Samples are written to ``<out>/samples.jsonl`` (resumable). Each sample is then
scored with the task metric (``finextract.prefs``: fields exactly right, extra
penalty per hallucinated number, invalid JSON worst) and (best, worst) becomes
(chosen, rejected) only when the metric separates them. Pairs ->
``<out>/pairs.jsonl``, counts -> ``<out>/stats.json``. Only train or val rows
are accepted; the test split is never sampled.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.chatfmt import example_prompt  # noqa: E402
from finextract.prefs import build_pair, rank_samples  # noqa: E402
from finextract.run_ollama import load_split  # noqa: E402


def select_rows(split: str, limit: int | None, seed: int) -> list[dict]:
    if split not in ("train", "val"):
        raise SystemExit("DPO pairs may only be built from train or val")
    rows = sorted(load_split(split), key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def make_pairs(samples_path: Path, rows: list[dict], min_gap: float) -> tuple[list[dict], dict]:
    by_id = {r["id"]: r for r in rows}
    pairs, c = [], Counter()
    for line in samples_path.open(encoding="utf-8"):
        s = json.loads(line)
        r = by_id.get(s["id"])
        if r is None:
            continue
        c["prompts"] += 1
        ranked = rank_samples(s["samples"], r["target"])
        c["samples"] += len(ranked)
        c["samples_invalid"] += sum(not x.valid for x in ranked)
        c["samples_all_fields_correct"] += sum(x.fields_correct == 9 for x in ranked)
        c["prompts_all_samples_identical"] += len({x.text for x in ranked}) == 1
        c["prompts_all_samples_correct"] += all(x.fields_correct == 9 for x in ranked)
        c["prompts_no_sample_correct"] += all(x.fields_correct < 9 for x in ranked)
        pair = build_pair(s["samples"], r["target"], min_gap)
        if pair is None:
            c["prompts_not_separated"] += 1
            continue
        c["pairs"] += 1
        c["pairs_chosen_fully_correct"] += pair["chosen_fields_correct"] == 9
        c["pairs_rejected_hallucinates"] += pair["rejected_hallucinated"] > 0
        c["pairs_rejected_invalid"] += not pair["rejected_valid"]
        pairs.append({"id": r["id"], "variant": r["variant"], "prompt": example_prompt(r), **pair})
    return pairs, dict(c)


def token_budget_chunks(lengths: list[int], max_prompts: int, budget: int) -> list[list[int]]:
    """Consecutive index groups with at most ``max_prompts`` prompts and at most ``budget`` prompt
    tokens in total (a single longer prompt still forms its own group). Bounds the KV-cache memory
    of one batch_generate call: four ~3,000-token prompts x K=4 samples ran out of GPU memory."""
    groups: list[list[int]] = []
    cur: list[int] = []
    tot = 0
    for i, n in enumerate(lengths):
        if cur and (len(cur) == max_prompts or tot + n > budget):
            groups.append(cur)
            cur, tot = [], 0
        cur.append(i)
        tot += n
    if cur:
        groups.append(cur)
    return groups


def sample(args, rows: list[dict], samples_path: Path) -> None:
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    done = set()
    if samples_path.exists():
        done = {json.loads(x)["id"] for x in samples_path.open(encoding="utf-8")}
    todo = [r for r in rows if r["id"] not in done]
    if not todo:
        return
    mx.random.seed(args.seed)
    model, tok = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=args.temperature, top_p=args.top_p)
    t0 = time.time()
    n_tok = 0
    with samples_path.open("a", encoding="utf-8") as fh:
        enc = [tok.encode(example_prompt(r), add_special_tokens=False) for r in todo]
        done_n = 0
        for idx in token_budget_chunks([len(e) for e in enc], args.chunk, args.token_budget // args.k):
            chunk = [todo[j] for j in idx]
            prompts = [enc[j] for j in idx]
            # prefill each prompt once (all but its last token) and share that KV cache between
            # the K samples; batch_generate does not modify the caches it is given
            caches = []
            for p in prompts:
                cache = make_prompt_cache(model)
                model(mx.array(p[:-1])[None], cache=cache)
                mx.eval([c.state for c in cache])
                caches.append(cache)
            flat = [[p[-1]] for p in prompts for _ in range(args.k)]
            res = batch_generate(
                model,
                tok,
                flat,
                prompt_caches=[c for c in caches for _ in range(args.k)],
                max_tokens=args.max_tokens,
                sampler=sampler,
                return_token_ids=True,
                completion_batch_size=len(flat),
                prefill_batch_size=min(8, len(flat)),
            )
            for j, r in enumerate(chunk):
                outs = res.texts[j * args.k : (j + 1) * args.k]
                toks = res.token_ids[j * args.k : (j + 1) * args.k]
                n_tok += sum(len(t) for t in toks)
                fh.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "samples": outs,
                            "truncated": [len(t) >= args.max_tokens for t in toks],
                        }
                    )
                    + "\n"
                )
            fh.flush()
            del caches, res
            mx.clear_cache()  # smoke run without this: 10.8 s/prompt; with it: ~4.5 s/prompt
            el = time.time() - t0
            done_n += len(chunk)
            print(
                f"{done_n}/{len(todo)} prompts, {el:.0f}s, "
                f"{n_tok / el:.1f} gen tok/s, peak {mx.get_peak_memory() / 1e9:.1f} GB",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / "models" / "Qwen3-8B-4bit"))
    ap.add_argument(
        "--adapter", required=True, help="SFT adapter dir (adapters.safetensors + adapter_config.json)"
    )
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--chunk", type=int, default=4, help="prompts per batch_generate call")
    ap.add_argument(
        "--token-budget", type=int, default=16384, help="max prompt tokens x K per batch_generate call"
    )
    ap.add_argument("--min-gap", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--pairs-only", action="store_true", help="rebuild pairs from existing samples")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = select_rows(args.split, args.limit, args.seed)
    samples_path = out / "samples.jsonl"
    t0 = time.time()
    if not args.pairs_only:
        sample(args, rows, samples_path)
    pairs, stats = make_pairs(samples_path, rows, args.min_gap)
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p) + "\n")
    stats.update(
        {
            k: getattr(args, k)
            for k in ("split", "limit", "k", "temperature", "top_p", "max_tokens", "min_gap")
        }
    )
    stats["adapter"] = args.adapter
    if not args.pairs_only:
        stats["wall_s"] = round(time.time() - t0, 1)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
