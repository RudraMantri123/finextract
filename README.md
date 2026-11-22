# FinExtract

Structured JSON extraction of financial figures from messy SEC 10-K text,
with labels taken from SEC XBRL, a measured local small-model baseline, and
ready-to-run QLoRA SFT + DPO scripts for Qwen3-8B.

## What and why

Financial documents state the same handful of numbers (revenue, net income,
EPS, total assets...) in wildly different shapes: statement tables with
three year-columns, MD&A sentences ("$47.9 billion, up 4%"), segment tables
whose "Total" is not the consolidated total, parentheses for losses, "in
millions, except per share". Small local models are attractive for this
(cheap, private, fast), but you only know whether they are good enough with a
benchmark whose labels you can trust and that also tests **refusing**: saying
null when the passage does not state the figure.

FinExtract provides:

1. **A dataset** of 3,178 passage -> JSON examples from 177 10-K filings of 59
   large US companies, split by company. Every non-null label is an XBRL fact
   that is literally written in the passage (unit scaling and signs handled);
   null means "not in this passage". Hard variants: multi-year tables asking
   for a prior year, MD&A prose, and distractors. Details, alignment method,
   failure modes and a 30-example manual audit: [docs/DATASET.md](docs/DATASET.md).
2. **A local-model baseline** (Ollama on an Apple M5 Pro laptop) with
   JSON-schema-constrained decoding, Pydantic validation and one re-prompt on
   invalid output: accuracy, null/refusal precision-recall, latency, tokens/s,
   memory, temperature variance and a quantisation comparison:
   [docs/BASELINE.md](docs/BASELINE.md).
3. **Fine-tuning scripts** (not yet run): Qwen3-8B 4-bit QLoRA SFT, DPO pairs
   sampled from the SFT model and ranked by the task metric, DPO training, and
   an evaluator that reuses the baseline's test subset and metrics.

## Results (measured)

Local baseline, zero-shot, Ollama 0.20.7 on an Apple M5 Pro (24 GB), JSON-schema-constrained
decoding, temperature 0, 249-example stratified test subset (13 held-out companies).
Latency/memory from a second pass with each model loaded alone. Full setup, per-field,
per-variant, error taxonomy and temperature study: [docs/BASELINE.md](docs/BASELINE.md).

| model (quant) | valid JSON (1st try) | exact, 6 numeric fields | numeric field acc | value recall | null precision | null recall | hallucination | p50 / p95 latency s | decode tok/s | /api/ps MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama3.2 3B (Q4_K_M) | 100% | 21.7% | 63.3% | 33.8% | 99.1% | 70.5% | 29.5% | 1.63 / 2.35 | 107.5 | 3238 |
| llama3.2 3B (Q8_0) | 100% | 20.9% | 63.3% | 35.2% | 99.4% | 70.2% | 29.8% | 2.01 / 2.71 | 72.6 | 4576 |
| phi4-mini 3.8B (Q4_K_M) | 100% | 39.8% | 79.7% | 22.9% | 93.1% | 93.5% | 6.5% | 2.15 / 2.93 | 88.3 | 3905 |
| qwen3 8B (Q4_K_M) | 100% | 51.0% | 85.8% | 83.6% | 99.9% | 86.3% | 13.7% | 3.41 / 6.02 | 47.4 | 6250 |

Dataset: 3,178 examples (train 2,121 / val 376 / test 681; 39 / 7 / 13 companies).
Manual audit of 30 random test examples: 0 wrong numeric labels or nulls, 1 debatable
`fiscal_year_end` (see docs/DATASET.md). Fine-tuned Qwen3-8B results: not measured yet.

## Repository layout

```
src/finextract/
  sec.py          polite, disk-cached EDGAR client (<= 8 req/s, fixed User-Agent)
  companies.py    the 59-company universe (7 sectors)
  xbrl.py         gold values per filing/fiscal year from companyfacts (+ concept mapping)
  htmltext.py     10-K HTML -> text with Markdown tables (adapted from FinGround)
  passages.py     candidate passages: tables, MD&A prose windows, distractors
  align.py        value-in-passage alignment -> target JSON (or drop as ambiguous)
  build.py        end-to-end dataset build and company-level splits
  schema.py       Pydantic target schema + JSON schema for constrained decoding
  prompts.py      the extraction prompt (shared by baseline and fine-tuning)
  run_ollama.py   baseline runner (schema format, validation, one retry, timings, memory)
  metrics.py      exact match, null precision/recall, hallucination, latency percentiles
scripts/
  run_baseline.sh         all baseline runs used in docs/BASELINE.md
  summarize_baseline.py   tables in docs/BASELINE.md
  error_analysis.py       error taxonomy for the main runs
  dataset_stats.py        counts / coverage in docs/DATASET.md
  audit_sample.py         prints the random audit sample
  train_sft_qlora.py      QLoRA SFT (TRL + PEFT)      [GPU, untested here]
  make_dpo_pairs.py       sample + rank -> DPO pairs  [GPU, untested here]
  train_dpo.py            DPO on the SFT adapter      [GPU, untested here]
  eval_hf.py              HF/PEFT model on the same test subset + metrics [GPU, untested here]
notebooks/finetune_colab.ipynb   Colab/Kaggle outline with the exact commands
data/processed/                  train/val/test JSONL + build stats
results/                         per-example model outputs, summaries, audit printout
tests/                           schema, alignment, metrics, split leakage
```

## Reproduce

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PYTHONPATH=src

# 1. dataset (first run downloads ~1 GB from SEC into data/raw/, cached afterwards)
.venv/bin/python -m finextract.build
.venv/bin/python scripts/dataset_stats.py
.venv/bin/python scripts/audit_sample.py --n 30 --seed 2026

# 2. local baseline (needs Ollama running; pulls are listed in docs/BASELINE.md)
ollama pull llama3.2 && ollama pull phi4-mini && ollama pull qwen3:8b && ollama pull llama3.2:3b-instruct-q8_0
scripts/run_baseline.sh
.venv/bin/python scripts/summarize_baseline.py
.venv/bin/python scripts/error_analysis.py

# tests and lint
.venv/bin/python -m pytest -q
.venv/bin/ruff check src scripts tests && .venv/bin/black --check src scripts tests
```

Set `FINEXTRACT_SEC_UA` to your own contact string if you rebuild from scratch.

## Fine-tuning (Colab / Kaggle, not run yet)

The scripts below were written and syntax-checked on a Mac without a CUDA GPU;
**none of them has been executed**, so expect to fix version drift on first
run. Use a Colab A100 (bf16) if available; a T4 16 GB should fit Qwen3-8B in
4-bit with batch size 1 and gradient checkpointing (fp16), but is much slower.
No GPU timings are claimed because none were measured.

```bash
pip install -r requirements-train.txt
python scripts/eval_hf.py --tag qwen3-8b-base                       # zero-shot reference, same 250 test examples
python scripts/train_sft_qlora.py --limit 64 --epochs 0.1 --out runs/sft-smoke   # smoke test
python scripts/train_sft_qlora.py --out runs/sft-qwen3-8b           # r=16, all proj layers, 2 epochs, lr 2e-4
python scripts/eval_hf.py --adapter runs/sft-qwen3-8b --tag sft-qwen3-8b
python scripts/make_dpo_pairs.py --adapter runs/sft-qwen3-8b --out data/dpo/pairs.jsonl   # K=4 samples @ T=0.8
python scripts/train_dpo.py --adapter runs/sft-qwen3-8b --pairs data/dpo/pairs.jsonl --out runs/dpo-qwen3-8b
python scripts/eval_hf.py --adapter runs/dpo-qwen3-8b/train --tag dpo-qwen3-8b
```

The same steps are in [notebooks/finetune_colab.ipynb](notebooks/finetune_colab.ipynb).
DPO pairs: for each training prompt the SFT model is sampled K times, each
sample is scored as the fraction of the 9 fields exactly right (invalid JSON =
-1), and (best, worst) is kept when they differ by at least one field; if no
sample is fully correct the gold JSON is used as "chosen". The SFT adapter is
loaded twice (trainable + frozen reference) so DPO's reference policy is the
SFT model.

## Data and licence

Code: MIT (see LICENSE). Passages are excerpts of public SEC filings and labels
are public XBRL facts from data.sec.gov. HTML-to-Markdown table conversion is
adapted from the author's FinGround project (MIT).
