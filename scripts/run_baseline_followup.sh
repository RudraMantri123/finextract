#!/usr/bin/env bash
# Follow-up runs added after the first pass of run_baseline.sh:
#  * qwen3:8b main run repeated for latency/memory only: in the first pass,
#    examples 120-170 decoded at 6-9 tok/s instead of ~48 (other models were
#    still resident and system memory was under pressure). The runner now
#    unloads other models first. Accuracy numbers come from the first pass.
#  * memory-only re-measurement of the other main models under the same rule.
# Q5_K_M and mistral:7b-instruct were added later; their main runs (run_baseline.sh) and
# timing runs (below) were both made with every other model unloaded.
# Sleep killed the first attempt of the Q8_0 timing run; it was redone in full under caffeinate -i.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
caffeinate -i $PY -m finextract.run_ollama --model "qwen3:8b" --n 250 --tag "timing_qwen3_8b"
for m in "llama3.2:latest" "phi4-mini:latest" "llama3.2:3b-instruct-q8_0" \
  "llama3.2:3b-instruct-q5_K_M" "mistral:7b-instruct"; do
  tag=$(echo "$m" | tr ':/' '__')
  caffeinate -i $PY -m finextract.run_ollama --model "$m" --n 250 --tag "timing_${tag}"
done
echo FOLLOWUP_DONE
