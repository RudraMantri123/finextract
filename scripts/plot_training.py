"""Training curves (PNG) from the MLX SFT / DPO logs, and copies of the logs into results/.

    python scripts/plot_training.py --sft runs/mlx-sft --dpo runs/mlx-dpo

Writes docs/img/sft_loss.png, docs/img/dpo_curves.png and copies log.jsonl,
adapter_config.json and selection.json of each run to results/finetune/
(runs/ is not tracked).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
RES = ROOT / "results" / "finetune"


def read_log(run: Path) -> tuple[list[dict], list[dict]]:
    recs = [json.loads(x) for x in (run / "log.jsonl").open(encoding="utf-8")]
    return [r for r in recs if r["kind"] == "train"], [r for r in recs if r["kind"] == "val"]


def selected_update(run: Path) -> int | None:
    p = run / "selection.json"
    return json.loads(p.read_text())["selected_update"] if p.exists() else None


def copy_run(run: Path, prefix: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    for name in ("log.jsonl", "adapter_config.json", "selection.json"):
        if (run / name).exists():
            shutil.copy(run / name, RES / f"{prefix}_{name}")


def plot_sft(run: Path) -> Path:
    tr, va = read_log(run)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        [r["update"] for r in tr], [r["train_loss"] for r in tr], lw=1, alpha=0.7, label="train (per update)"
    )
    ax.plot([r["update"] for r in va], [r["val_loss"] for r in va], "o-", label="val (full split)")
    sel = selected_update(run)
    if sel is not None:
        ax.axvline(sel, color="grey", ls="--", lw=1, label=f"selected (update {sel})")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer update (16 examples each)")
    ax.set_ylabel("loss on completion tokens (log scale)")
    ax.set_title("QLoRA SFT, Qwen3-8B 4-bit (MLX)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = IMG / "sft_loss.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_dpo(run: Path) -> Path:
    tr, va = read_log(run)
    sel = selected_update(run)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [
        ("loss", "train_loss", "val_loss"),
        ("reward margin (chosen - rejected)", "train_margins", "val_margins"),
        ("reward accuracy", "train_accuracies", "val_accuracies"),
    ]
    for ax, (title, tk, vk) in zip(axes, panels, strict=True):
        ax.plot([r["update"] for r in tr], [r[tk] for r in tr], lw=1, alpha=0.7, label="train")
        ax.plot([r["update"] for r in va], [r[vk] for r in va], "o-", label="val pairs")
        if sel is not None:
            ax.axvline(sel, color="grey", ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("optimizer update")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("DPO on the SFT adapter (beta 0.1, reference = SFT model)")
    fig.tight_layout()
    out = IMG / "dpo_curves.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default=str(ROOT / "runs" / "mlx-sft"))
    ap.add_argument("--dpo", default=str(ROOT / "runs" / "mlx-dpo"))
    args = ap.parse_args()
    IMG.mkdir(parents=True, exist_ok=True)
    for path, prefix, fn in ((Path(args.sft), "sft", plot_sft), (Path(args.dpo), "dpo", plot_dpo)):
        if (path / "log.jsonl").exists():
            copy_run(path, prefix)
            print(fn(path))


if __name__ == "__main__":
    main()
