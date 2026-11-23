#!/usr/bin/env bash
# Local-model baseline on the test split (Ollama on this machine).
# Main runs: 250-example stratified test subset, temperature 0, schema-constrained.
# Temperature study: fixed 50-example subset, T=0 once and T=0.7 x 3 seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
MODELS=("llama3.2:latest" "phi4-mini:latest" "qwen3:8b" "mistral:7b-instruct")

for m in "${MODELS[@]}"; do
  tag=$(echo "$m" | tr ':/' '__')
  $PY -m finextract.run_ollama --model "$m" --n 250 --tag "main_${tag}"
done
# quantisation comparison (same 3B model: Q5_K_M and Q8_0 vs the Q4_K_M default above)
$PY -m finextract.run_ollama --model "llama3.2:3b-instruct-q5_K_M" --n 250 --tag "main_llama3.2_3b-instruct-q5_K_M"
$PY -m finextract.run_ollama --model "llama3.2:3b-instruct-q8_0" --n 250 --tag "main_llama3.2_3b-instruct-q8_0"
# ablation: no constrained decoding (prompt-only JSON), same subset
$PY -m finextract.run_ollama --model "llama3.2:latest" --n 250 --format none --tag "noschema_llama3.2_latest"

for m in "${MODELS[@]}"; do
  tag=$(echo "$m" | tr ':/' '__')
  $PY -m finextract.run_ollama --model "$m" --n 50 --temperature 0 --tag "temp_${tag}_t0"
  for s in 1 2 3; do
    $PY -m finextract.run_ollama --model "$m" --n 50 --temperature 0.7 --seed "$s" --tag "temp_${tag}_t07_s${s}"
  done
done
echo BASELINE_DONE
