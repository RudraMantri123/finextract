"""Evaluate a Hugging Face model (+ optional LoRA adapter) on the same test subset
and metrics as the local Ollama baseline, so fine-tuned numbers are comparable.

    python scripts/eval_hf.py --adapter runs/sft-qwen3-8b --tag sft-qwen3-8b
    python scripts/eval_hf.py --tag qwen3-8b-base            # no adapter

Greedy decoding, no constrained decoding (the fine-tuned model is expected to
emit valid JSON on its own); invalid outputs are scored as all-null. GPU required.
"""

from __future__ import annotations

import argparse
import json
import sys

from hf_common import ROOT, generate, load_model, prompt_text

sys.path.insert(0, str(ROOT / "src"))
from finextract.metrics import score  # noqa: E402
from finextract.run_ollama import eval_subset  # noqa: E402
from finextract.schema import parse_extraction  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    rows = eval_subset("test", args.n)
    model, tok = load_model(args.base, args.adapter)
    out = ROOT / "results" / "runs" / f"hf_{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs = []
    with out.open("w", encoding="utf-8") as fh:
        for i in range(0, len(rows), args.batch):
            batch = rows[i : i + args.batch]
            outs = generate(model, tok, [prompt_text(tok, r) for r in batch])
            for r, (raw,) in zip(batch, outs, strict=True):
                try:
                    pred = parse_extraction(raw).model_dump()
                except Exception:
                    pred = None
                pairs.append((pred, r["target"]))
                fh.write(json.dumps({"id": r["id"], "raw": raw, "pred": pred, "gold": r["target"]}) + "\n")
    res = score(pairs)
    (out.with_suffix(".score.json")).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
