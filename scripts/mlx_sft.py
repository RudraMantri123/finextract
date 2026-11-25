"""QLoRA SFT of Qwen3-8B on Apple silicon with MLX (mlx-lm), the Mac counterpart of
train_sft_qlora.py (which needs CUDA).

    python scripts/mlx_sft.py --out runs/mlx-sft

* Base: a 4-bit MLX checkpoint (mlx-community/Qwen3-8B-4bit, affine 4-bit,
  group size 64); LoRA adapters are trained in higher precision on top of the
  frozen quantized weights (QLoRA).
* Data: train split only. Prompt = exactly the string Ollama renders for the
  baseline's /api/chat request with think=false (``finextract.chatfmt``),
  completion = canonical target JSON + ``<|im_end|>``; loss on the completion
  tokens only.
* Selection: validation loss on the full val split every ``--eval-every``
  optimizer updates; the adapter is snapshotted at every evaluation and the
  snapshot with the lowest val loss is copied to ``<out>/best``. Training stops
  early after ``--patience`` evaluations without improvement. The test split
  is never read.
* Logs: ``<out>/log.jsonl`` (one record per train report / val evaluation, with
  peak MLX memory), ``<out>/selection.json``.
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
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.trainer import TrainingArgs, evaluate, train
from mlx_lm.tuner.utils import linear_to_lora_layers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.chatfmt import example_prompt, sft_completion, tokenize_pair  # noqa: E402
from finextract.run_ollama import load_split  # noqa: E402

LORA_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


class StopTraining(Exception):
    pass


def build_dataset(rows: list[dict], tok, max_len: int) -> list[tuple[list[int], int]]:
    out = []
    for r in rows:
        ids, offset = tokenize_pair(tok, example_prompt(r), sft_completion(r))
        if len(ids) > max_len:
            raise ValueError(f"{r['id']}: {len(ids)} tokens > --max-seq-length {max_len}")
        out.append((ids, offset))
    return out


def lr_schedule(lr: float, total_updates: int, warmup: int):
    warm = optim.linear_schedule(lr / 100, lr, warmup)
    cos = optim.cosine_decay(lr, max(1, total_updates - warmup), lr / 10)
    return optim.join_schedules([warm, cos], [warmup])


class Logger(TrainingCallback):
    """JSONL log + adapter snapshot at every validation + early stopping."""

    def __init__(self, model, out: Path, accum: int, patience: int):
        self.model, self.out, self.accum, self.patience = model, out, accum, patience
        self.log = (out / "log.jsonl").open("a", encoding="utf-8")
        self.best = (math.inf, None)
        self.bad = 0
        self.t0 = time.time()

    def _write(self, rec: dict) -> None:
        rec["elapsed_s"] = round(time.time() - self.t0, 1)
        rec["peak_mem_gb"] = mx.get_peak_memory() / 1e9
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        print(json.dumps(rec), flush=True)

    def on_train_loss_report(self, info: dict) -> None:
        self._write({"kind": "train", "update": info["iteration"] / self.accum, **info})

    def on_val_loss_report(self, info: dict) -> None:
        # mlx-lm evaluates before micro-step `it` and reports it-1 = micro-steps already taken,
        # so the weights saved here are exactly the ones this val loss was measured on.
        steps = info["iteration"]
        update = steps // self.accum
        path = self.out / "checkpoints" / f"{update:05d}_adapters.safetensors"
        path.parent.mkdir(exist_ok=True)
        mx.save_safetensors(str(path), dict(tree_flatten(self.model.trainable_parameters())))
        self._write({"kind": "val", "update": update, "micro_steps": steps, "val_loss": info["val_loss"]})
        if info["val_loss"] < self.best[0]:
            self.best, self.bad = (info["val_loss"], path), 0
        else:
            self.bad += 1
            if self.patience and self.bad >= self.patience:
                raise StopTraining(f"no val improvement in {self.bad} evaluations")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / "models" / "Qwen3-8B-4bit"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "mlx-sft"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10, help="optimizer updates")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--num-layers", type=int, default=-1, help="-1 = all transformer blocks")
    ap.add_argument("--max-seq-length", type=int, default=3584)
    ap.add_argument("--eval-every", type=int, default=25, help="optimizer updates between val evaluations")
    ap.add_argument("--patience", type=int, default=3, help="0 disables early stopping")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N train / val examples")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    mx.random.seed(args.seed)
    np.random.seed(args.seed)  # mlx-lm batch order uses the global numpy RNG

    model, tok = load(args.model)
    train_rows = load_split("train")[: args.limit]
    val_rows = load_split("val")[: args.limit]
    train_set = build_dataset(train_rows, tok, args.max_seq_length)
    val_set = build_dataset(val_rows, tok, args.max_seq_length)

    model.freeze()
    num_layers = len(model.layers) if args.num_layers < 0 else args.num_layers
    lora = {
        "rank": args.lora_r,
        "scale": args.lora_alpha / args.lora_r,
        "dropout": args.lora_dropout,
        "keys": LORA_KEYS,
    }
    linear_to_lora_layers(model, num_layers, lora)
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    n_total = sum(v.size for _, v in tree_flatten(model.parameters()))

    micro_per_epoch = len(train_set) // args.batch_size
    iters = int(args.epochs * micro_per_epoch) // args.grad_accum * args.grad_accum
    updates = iters // args.grad_accum
    config = {
        **vars(args),
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": lora,
        "trainable_params": n_train,
        "total_params_incl_quantized": n_total,
        "train_examples": len(train_set),
        "val_examples": len(val_set),
        "train_tokens": sum(len(x) for x, _ in train_set),
        "train_completion_tokens": sum(len(x) - o for x, o in train_set),
        "micro_steps": iters,
        "optimizer_updates": updates,
        "effective_batch": args.batch_size * args.grad_accum,
        "mlx_version": mx.__version__,
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2), flush=True)

    opt = optim.Adam(learning_rate=lr_schedule(args.lr, updates, args.warmup))
    targs = TrainingArgs(
        batch_size=args.batch_size,
        iters=iters,
        val_batches=-1,
        steps_per_report=args.grad_accum,
        steps_per_eval=args.eval_every * args.grad_accum,
        steps_per_save=10**9,  # snapshots are taken by the logger at each evaluation
        max_seq_length=args.max_seq_length,
        adapter_file=str(out / "adapters.safetensors"),
        grad_checkpoint=not args.no_grad_checkpoint,
        grad_accumulation_steps=args.grad_accum,
    )
    cb = Logger(model, out, args.grad_accum, args.patience)
    t0 = time.time()
    stopped = None
    try:
        train(model, opt, train_set, val_set, args=targs, training_callback=cb)
    except StopTraining as exc:
        stopped = str(exc)
        print(f"early stop: {stopped}", flush=True)
    if stopped is None:  # final evaluation of the last weights (mlx-lm evaluates before the last step)
        model.eval()
        val_loss = evaluate(model, val_set, args.batch_size, -1, args.max_seq_length)
        cb.on_val_loss_report({"iteration": iters, "val_loss": val_loss})
    train_s = time.time() - t0

    best_loss, best_path = cb.best
    (out / "best").mkdir(exist_ok=True)
    shutil.copy(best_path, out / "best" / "adapters.safetensors")
    shutil.copy(out / "adapter_config.json", out / "best" / "adapter_config.json")
    sel = {
        "selected_checkpoint": best_path.name,
        "selected_update": int(best_path.name.split("_")[0]),
        "val_loss": best_loss,
        "early_stop": stopped,
        "train_wall_s": round(train_s, 1),
        "peak_mem_gb": mx.get_peak_memory() / 1e9,
    }
    (out / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))


if __name__ == "__main__":
    main()
