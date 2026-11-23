## Main runs (test subset, temperature 0)

| run | model (quant) | n | valid 1st try | valid after retry | example exact (9 fields) | example exact (6 numeric) | numeric field acc | value recall | null precision | null recall | hallucination | p50 latency s | p95 latency s | TTFT p50 s | decode tok/s | prompt tok | peak RSS MB | /api/ps MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main_llama3.2_3b-instruct-q5_K_M | llama3.2:3b-instruct-q5_K_M (Q5_K_M) | 249 | 100.0% | 100.0% | 13.3% | 19.3% | 59.1% | 35.2% | 99.5% | 64.9% | 35.1% | 1.82 | 2.68 | 0.43 | 92.4 | 837 | 3371.9 | 3527 |
| main_llama3.2_3b-instruct-q8_0 | llama3.2:3b-instruct-q8_0 (Q8_0) | 249 | 100.0% | 100.0% | 14.9% | 20.9% | 63.3% | 35.2% | 99.4% | 70.2% | 29.8% | 2.12 | 3.02 | 0.43 | 68.7 | 837 | 12378.7 | 4576 |
| main_llama3.2_latest | llama3.2:latest (Q4_K_M) | 249 | 100.0% | 100.0% | 15.3% | 21.7% | 63.3% | 33.8% | 99.1% | 70.5% | 29.5% | 1.68 | 2.60 | 0.41 | 104.6 | 837 | 3078.0 | 3238 |
| main_mistral_7b-instruct | mistral:7b-instruct (Q4_K_M) | 249 | 100.0% | 100.0% | 24.1% | 46.2% | 84.4% | 72.4% | 99.7% | 87.3% | 12.7% | 3.23 | 5.52 | 1.12 | 55.9 | 1034 | 5285.4 | 5682 |
| main_phi4-mini_latest | phi4-mini:latest (Q4_K_M) | 249 | 100.0% | 100.0% | 20.1% | 39.8% | 79.7% | 22.9% | 93.1% | 93.5% | 6.5% | 2.15 | 3.00 | 0.47 | 87.3 | 813 | 7637.0 | 3905 |
| main_qwen3_8b | qwen3:8b (Q4_K_M) | 249 | 100.0% | 100.0% | 24.5% | 51.0% | 85.8% | 83.6% | 99.9% | 86.3% | 13.7% | 3.70 | 18.21 | 1.49 | 40.2 | 940 | 12805.5 | 6250 |
| noschema_llama3.2_latest | llama3.2:latest (Q4_K_M) | 249 | 0.0% | 0.0% | 28.5% | 38.6% | 80.4% | 0.0% | 80.4% | 100.0% | 0.0% | 2.50 | 4.21 | 0.47 | 103.5 | 832 | 5849.3 | 3238 |

noschema_llama3.2_latest with lenient parsing (first {...} block, e.g. inside ``` fences): parsed 94.8%, example exact (9) 15.7%, exact (6 numeric) 22.1%, numeric field acc 64.2%, value recall 27.0%, null precision 96.5%, null recall 73.3%, hallucination 26.7%

## Per-field accuracy (null==null counts as correct)

| run | fiscal_year_end | currency | unit | revenue | net_income | operating_income | diluted_eps | total_assets | cash_and_equivalents |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main_llama3.2_3b-instruct-q5_K_M | 58.6% | 74.7% | 57.0% | 53.8% | 34.9% | 44.2% | 71.1% | 77.5% | 73.1% |
| main_llama3.2_3b-instruct-q8_0 | 59.4% | 74.7% | 57.0% | 61.0% | 38.2% | 51.4% | 76.7% | 77.9% | 74.7% |
| main_llama3.2_latest | 61.4% | 75.5% | 43.0% | 64.3% | 37.8% | 54.2% | 78.7% | 73.1% | 71.9% |
| main_mistral_7b-instruct | 55.0% | 65.9% | 68.7% | 84.3% | 73.9% | 88.4% | 85.1% | 86.7% | 88.0% |
| main_phi4-mini_latest | 62.2% | 75.5% | 70.7% | 69.9% | 65.1% | 85.5% | 79.1% | 92.0% | 86.3% |
| main_qwen3_8b | 50.2% | 61.4% | 67.1% | 79.9% | 79.1% | 79.1% | 91.2% | 93.2% | 92.4% |
| noschema_llama3.2_latest | 48.6% | 38.6% | 42.6% | 70.3% | 66.3% | 91.2% | 75.5% | 92.0% | 87.1% |

## By variant (numeric exact match / value recall / hallucination rate)

| run | distractor | narrative | narrative_prior_year | table | table_prior_year |
|---|---|---|---|---|---|
| main_llama3.2_3b-instruct-q5_K_M | n=43: 67% / n/a / 15% | n=18: 6% / 9% / 12% | n=14: 0% / 0% / 30% | n=120: 11% / 54% / 47% | n=54: 9% / 14% / 39% |
| main_llama3.2_3b-instruct-q8_0 | n=43: 70% / n/a / 13% | n=18: 6% / 18% / 9% | n=14: 7% / 0% / 26% | n=120: 12% / 53% / 39% | n=54: 9% / 15% / 35% |
| main_llama3.2_latest | n=43: 70% / n/a / 15% | n=18: 6% / 36% / 12% | n=14: 7% / 0% / 29% | n=120: 16% / 51% / 37% | n=54: 6% / 10% / 34% |
| main_mistral_7b-instruct | n=43: 70% / n/a / 8% | n=18: 44% / 64% / 3% | n=14: 0% / 0% / 22% | n=120: 47% / 86% / 14% | n=54: 39% / 58% / 15% |
| main_phi4-mini_latest | n=43: 98% / n/a / 0% | n=18: 33% / 45% / 2% | n=14: 43% / 0% / 9% | n=120: 29% / 35% / 9% | n=54: 19% / 2% / 9% |
| main_qwen3_8b | n=43: 81% / n/a / 6% | n=18: 0% / 18% / 3% | n=14: 0% / 0% / 21% | n=120: 56% / 93% / 16% | n=54: 46% / 89% / 18% |
| noschema_llama3.2_latest | n=43: 100% / n/a / 0% | n=18: 11% / 0% / 0% | n=14: 64% / 0% / 0% | n=120: 22% / 0% / 0% | n=54: 28% / 0% / 0% |

## Latency and memory, re-run with other models unloaded (same subset, T=0)

| model (quant) | n | p50 latency s | p95 latency s | TTFT p50 s | TTFT p95 s | decode tok/s | peak ollama RSS MB | /api/ps size MB | outputs identical to first pass | exact match (re-run) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama3.2:3b-instruct-q5_K_M (Q5_K_M) | 249 | 1.79 | 2.53 | 0.43 | 1.08 | 94.2 | 3367.0 | 3527 | 100.0% | 13.3% |
| llama3.2:3b-instruct-q8_0 (Q8_0) | 249 | 2.01 | 2.71 | 0.40 | 1.00 | 72.6 | 4432.0 | 4576 | 100.0% | 14.9% |
| llama3.2:latest (Q4_K_M) | 249 | 1.63 | 2.35 | 0.40 | 1.03 | 107.5 | 3160.4 | 3238 | 100.0% | 15.3% |
| mistral:7b-instruct (Q4_K_M) | 249 | 3.24 | 5.62 | 1.15 | 3.41 | 56.1 | 5329.1 | 5682 | 100.0% | 24.1% |
| phi4-mini:latest (Q4_K_M) | 249 | 2.15 | 2.93 | 0.46 | 1.17 | 88.3 | 3555.2 | 3905 | 100.0% | 20.1% |
| qwen3:8b (Q4_K_M) | 249 | 3.41 | 6.02 | 1.34 | 3.96 | 47.4 | 8675.1 | 6250 | 100.0% | 24.5% |

## Temperature study (fixed 50-example subset)

| model | T=0 exact | T=0 numeric acc | T=0.7 exact (mean ± sd, 3 seeds) | T=0.7 numeric acc (mean ± sd) | T=0.7 valid 1st try (mean) | identical outputs across 3 seeds |
|---|---:|---:|---:|---:|---:|---:|
| llama3.2_latest | 14.0% | 63.0% | 13.3% ± 6.4% | 56.9% ± 8.1% | 100.0% | 4.0% |
| mistral_7b-instruct | 22.0% | 83.7% | 19.3% ± 3.1% | 82.9% ± 0.8% | 99.3% | 42.0% |
| phi4-mini_latest | 16.0% | 77.7% | 21.3% ± 3.1% | 77.7% ± 1.0% | 100.0% | 18.0% |
| qwen3_8b | 28.0% | 86.0% | 28.0% ± 2.0% | 86.1% ± 0.2% | 100.0% | 94.0% |
