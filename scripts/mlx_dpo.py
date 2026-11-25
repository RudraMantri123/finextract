"""DPO on top of the MLX SFT adapter (Qwen3-8B 4-bit + LoRA), the Mac counterpart of
train_dpo.py. Uses the DPO trainer of mlx-lm-lora (pinned in requirements-mlx.txt).

    python scripts/mlx_dpo.py --adapter runs/mlx-sft/best \
        --train-pairs data/dpo/mlx_train/pairs.jsonl --val-pairs data/dpo/mlx_val/pairs.jsonl \
        --out runs/mlx-dpo

* Policy: base + the SFT LoRA adapter, whose LoRA weights keep training (same
  rank/keys as SFT), so the result is a single adapter that can be fused and
  exported exactly like the SFT one.
* Reference: a second, frozen copy of base + the same SFT adapter (eval mode),
  so DPO's KL anchor is the SFT model. (``mlx_lm_lora.train`` would use the
  bare base model as reference, which is why its trainer function is called
  directly here.)
* Selection: DPO loss on the val pairs (built from val prompts) at every
  evaluation; the adapter snapshot with the lowest val loss is copied to
  ``<out>/best``. Logs (loss, chosen/rejected rewards, reward accuracy and
  margin, peak memory) -> ``<out>/log.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm_lora.trainer import dpo_trainer
from mlx_lm_lora.trainer.dpo_trainer import DPOTrainingArgs, evaluate_dpo, train_dpo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.chatfmt import IM_END, tokenize_pair  # noqa: E402

# Completion (JSON answer + <|im_end|>) of every pair lies within the last TAIL positions of the padded
# sequence: samples are capped at 160 generated tokens (+1 end token), and chosen/rejected are padded to
# the longer of the two. Checked per pair in load_pairs.
TAIL = 384


def tail_token_scores(model, x, mask, cache=None):
    """Drop-in for ``dpo_trainer.get_token_scores`` that applies the LM head only to the last TAIL
    positions. The stock version materialises fp32 logits over the whole ~1-3k-token prompt
    (vocab 151,936) for policy and reference, chosen and rejected, which ran out of GPU memory
    on this 24 GB machine; prompt positions have mask 0, so the scores are identical."""
    inputs, targets = x[:, :-1], x[:, 1:]
    h = model.model(inputs, cache)[:, -TAIL:]
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    logits = head(h).astype(mx.float32)
    return -nn.losses.cross_entropy(logits, targets[:, -TAIL:]) * mask[:, 1:][:, -TAIL:]


def load_pairs(path: str, tok, max_len: int) -> list[dict]:
    out = []
    for line in open(path, encoding="utf-8"):
        p = json.loads(line)
        c_ids, c_off = tokenize_pair(tok, p["prompt"], p["chosen"].strip() + IM_END)
        r_ids, r_off = tokenize_pair(tok, p["prompt"], p["rejected"].strip() + IM_END)
        if max(len(c_ids), len(r_ids)) > max_len:
            raise ValueError(f"{p['id']}: longer than --max-seq-length {max_len}")
        if max(len(c_ids), len(r_ids)) - min(c_off, r_off) > TAIL - 1:
            raise ValueError(f"{p['id']}: completion does not fit in the scored tail ({TAIL})")
        out.append(
            {
                "chosen": c_ids,
                "rejected": r_ids,
                "chosen_prompt_length": c_off,
                "rejected_prompt_length": r_off,
            }
        )
    return out


class Logger(TrainingCallback):
    def __init__(self, model, out: Path, accum: int):
        self.model, self.out, self.accum = model, out, accum
        self.log = (out / "log.jsonl").open("a", encoding="utf-8")
        self.best = (math.inf, None)
        self.t0 = time.time()

    def _write(self, rec: dict) -> None:
        # the trainer reports some metrics as 0-d mx.arrays
        rec = {k: (v.item() if isinstance(v, mx.array) else v) for k, v in rec.items()}
        rec["elapsed_s"] = round(time.time() - self.t0, 1)
        rec["peak_mem_gb"] = mx.get_peak_memory() / 1e9
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        print(json.dumps(rec), flush=True)

    def on_train_loss_report(self, info: dict) -> None:
        self._write({"kind": "train", "update": info["iteration"] / self.accum, **info})

    def on_val_loss_report(self, info: dict) -> None:
        # mlx-lm-lora evaluates before micro-step `iteration` is taken
        update = (info["iteration"] - 1) // self.accum
        path = self.out / "checkpoints" / f"{update:05d}_adapters.safetensors"
        path.parent.mkdir(exist_ok=True)
        mx.save_safetensors(str(path), dict(tree_flatten(self.model.trainable_parameters())))
        self._write({"kind": "val", "update": update, **info})
        if info["val_loss"] < self.best[0]:
            self.best = (info["val_loss"], path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / "models" / "Qwen3-8B-4bit"))
    ap.add_argument("--adapter", required=True, help="SFT adapter dir")
    ap.add_argument("--train-pairs", required=True)
    ap.add_argument("--val-pairs", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "mlx-dpo"))
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=5, help="optimizer updates")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=10, help="optimizer updates")
    ap.add_argument("--max-seq-length", type=int, default=3584)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True)
    mx.random.seed(args.seed)
    np.random.seed(args.seed)  # batch order

    dpo_trainer.get_token_scores = tail_token_scores  # used by train_dpo and evaluate_dpo
    policy, tok = load(args.model, adapter_path=args.adapter)
    policy.freeze()
    policy.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    reference, _ = load(args.model, adapter_path=args.adapter)
    reference.freeze()
    reference.eval()

    train_set = load_pairs(args.train_pairs, tok, args.max_seq_length)
    val_set = load_pairs(args.val_pairs, tok, args.max_seq_length)
    iters = int(args.epochs * len(train_set)) // args.grad_accum * args.grad_accum
    updates = iters // args.grad_accum
    warm = optim.linear_schedule(args.lr / 100, args.lr, args.warmup)
    cos = optim.cosine_decay(args.lr, max(1, updates - args.warmup), args.lr / 10)
    opt = optim.Adam(learning_rate=optim.join_schedules([warm, cos], [args.warmup]))

    sft_cfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
    config = {
        **sft_cfg,
        "dpo": {
            **vars(args),
            "train_pairs_n": len(train_set),
            "val_pairs_n": len(val_set),
            "micro_steps": iters,
            "optimizer_updates": updates,
            "trainable_params": sum(v.size for _, v in tree_flatten(policy.trainable_parameters())),
            "loss_type": "sigmoid",
        },
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config["dpo"], indent=2), flush=True)

    targs = DPOTrainingArgs(
        batch_size=1,
        iters=iters,
        val_batches=-1,
        steps_per_report=args.grad_accum,
        steps_per_eval=args.eval_every * args.grad_accum,
        steps_per_save=10**9,
        max_seq_length=args.max_seq_length,
        adapter_file=str(out / "adapters.safetensors"),
        grad_checkpoint=True,
        gradient_accumulation_steps=args.grad_accum,
        beta=args.beta,
    )
    cb = Logger(policy, out, args.grad_accum)
    t0 = time.time()
    train_dpo(
        policy, reference, opt, train_set, val_set, args=targs, training_callback=cb, loss_type="sigmoid"
    )
    # final evaluation of the last weights (the trainer's last evaluation precedes the last step)
    loss, rewards, _, metrics = evaluate_dpo(
        policy, reference, val_set, 1, -1, args.beta, 50.0, args.max_seq_length, "sigmoid"
    )
    cb.on_val_loss_report(
        {
            "iteration": iters + 1,
            "val_loss": loss,
            "val_chosen_reward": rewards[0],
            "val_rejected_reward": rewards[1],
            **{f"val_{k}": v for k, v in metrics.items()},
        }
    )
    best_loss, best_path = cb.best
    (out / "best").mkdir()
    shutil.copy(best_path, out / "best" / "adapters.safetensors")
    shutil.copy(out / "adapter_config.json", out / "best" / "adapter_config.json")
    sel = {
        "selected_checkpoint": best_path.name,
        "selected_update": int(best_path.name.split("_")[0]),
        "val_loss": best_loss,
        "train_wall_s": round(time.time() - t0, 1),
        "peak_mem_gb": mx.get_peak_memory() / 1e9,
    }
    (out / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
