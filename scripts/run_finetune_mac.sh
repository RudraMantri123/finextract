#!/usr/bin/env bash
# Apple-silicon fine-tuning path (MLX), as run for docs/FINETUNE.md.
# Each step is resumable/idempotent enough to re-run by hand; long steps run under caffeinate -i.
# Prerequisites: requirements-mlx.txt in .venv; llama.cpp (brew) + .tools/ (see docs/FINETUNE.md);
# Ollama running with qwen3:8b pulled (its TEMPLATE/PARAMETERs are copied into the exported models).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
unload() { curl -s localhost:11434/api/ps | $PY -c 'import json,sys,requests
for m in json.load(sys.stdin)["models"]:
    requests.post("http://localhost:11434/api/generate", json={"model": m["model"], "keep_alive": 0})'; }

# 0. base weights (HF xet hosts are TLS-intercepted on the office network; the plain CDN path works)
HF_HUB_DISABLE_XET=1 .venv/bin/hf download mlx-community/Qwen3-8B-4bit --local-dir runs/models/Qwen3-8B-4bit
$PY scripts/check_prompt_render.py --n 5 > results/prompt_render_check.txt

# 1. QLoRA SFT (train split; selection on val loss)
unload
caffeinate -i $PY scripts/mlx_sft.py --out runs/mlx-sft --batch-size 1 --grad-accum 16 --epochs 2 \
  --eval-every 20 --patience 3

# 2. DPO pairs from the SFT model's own samples (train prompts for training, val prompts for selection)
caffeinate -i $PY scripts/mlx_dpo_pairs.py --adapter runs/mlx-sft/best --split train --out data/dpo/mlx_train
caffeinate -i $PY scripts/mlx_dpo_pairs.py --adapter runs/mlx-sft/best --split val --out data/dpo/mlx_val

# 3. DPO (reference = SFT model)
caffeinate -i $PY scripts/mlx_dpo.py --adapter runs/mlx-sft/best --train-pairs data/dpo/mlx_train/pairs.jsonl \
  --val-pairs data/dpo/mlx_val/pairs.jsonl --out runs/mlx-dpo --lr 2e-5 --eval-every 17
# (for docs/FINETUNE.md this step was stopped at micro-step 166/536; steps 4-5 were run for ctrl and SFT only,
#  and the timing pass was not run for them)

# 4. identical export path for all three: fuse + dequantize -> GGUF bf16 -> Q4_K_M -> ollama create
caffeinate -i $PY scripts/export_ollama.py --name finextract-qwen3-8b-ctrl
caffeinate -i $PY scripts/export_ollama.py --name finextract-qwen3-8b-sft --adapter runs/mlx-sft/best
caffeinate -i $PY scripts/export_ollama.py --name finextract-qwen3-8b-dpo --adapter runs/mlx-dpo/best

# 5. evaluation with the unchanged baseline runner (accuracy pass, then timing pass), same 249 examples
for m in finextract-qwen3-8b-ctrl finextract-qwen3-8b-sft finextract-qwen3-8b-dpo; do
  caffeinate -i $PY -m finextract.run_ollama --model "$m" --n 250 --tag "main_${m}"
done
for m in finextract-qwen3-8b-ctrl finextract-qwen3-8b-sft finextract-qwen3-8b-dpo; do
  caffeinate -i $PY -m finextract.run_ollama --model "$m" --n 250 --tag "timing_${m}"
done

# 6. tables, CIs, curves
$PY scripts/error_analysis.py
$PY scripts/plot_training.py
$PY scripts/summarize_baseline.py --write-docs > results/baseline_tables.md   # README + FINETUNE.md tables
echo FINETUNE_DONE
