"""Tests for the fine-tuning helpers: chat rendering, pair ranking, bootstrap, export helpers."""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_ollama import build_modelfile, modelfile_parts  # noqa: E402

from finextract.chatfmt import EMPTY_THINK, example_prompt, render_prompt, sft_completion, tokenize_pair
from finextract.metrics import example_counts, paired_bootstrap, score
from finextract.prefs import INVALID_UTILITY, build_pair, rank_samples, score_sample
from finextract.prompts import SYSTEM_PROMPT, target_json
from finextract.schema import ALL_FIELDS

NULL = {f: None for f in ALL_FIELDS}
GOLD = NULL | {"currency": "USD", "unit": "millions", "revenue": 100.0}


def js(**kw) -> str:
    return json.dumps(NULL | kw)


# ---- chat rendering (must equal Ollama's qwen3 TEMPLATE with think=false) ----


def test_render_prompt_matches_ollama_qwen3_layout():
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "U"}]
    assert render_prompt(msgs) == (
        "<|im_start|>system\n\nSYS<|im_end|>\n"
        "<|im_start|>user\nU /no_think<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert render_prompt(msgs, think=True).endswith("U /think<|im_end|>\n<|im_start|>assistant\n")


def test_render_prompt_marks_only_last_user_turn():
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    out = render_prompt(msgs)
    assert "user\na<|im_end|>" in out and "user\nc /no_think<|im_end|>" in out
    assert "<|im_start|>assistant\nb<|im_end|>\n" in out
    with pytest.raises(ValueError):
        render_prompt(msgs[:2])


def test_example_prompt_and_completion():
    row = {"passage": "Revenue 100", "fiscal_year": 2024, "target": GOLD}
    p = example_prompt(row)
    assert SYSTEM_PROMPT in p and "calendar year 2024" in p and p.endswith(EMPTY_THINK)
    assert sft_completion(row) == target_json(GOLD) + "<|im_end|>"
    assert json.loads(sft_completion(row)[: -len("<|im_end|>")])["revenue"] == 100


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_tokenize_pair_offset_is_prompt_length():
    ids, off = tokenize_pair(FakeTok(), "abc", "de")
    assert ids == [97, 98, 99, 100, 101] and off == 3


# ---- ranking and DPO pairs ----


def test_score_sample_counts_and_penalty():
    perfect = score_sample(js(currency="USD", unit="millions", revenue=100), GOLD)
    assert perfect.valid and perfect.fields_correct == 9 and perfect.utility == 9
    halluc = score_sample(js(currency="USD", unit="millions", revenue=100, net_income=5), GOLD)
    assert halluc.fields_correct == 8 and halluc.hallucinated == 1 and halluc.utility == 7
    missed = score_sample(js(currency="USD", unit="millions"), GOLD)
    assert missed.fields_correct == 8 and missed.utility == 8  # a miss is better than a hallucination
    bad = score_sample("{not json", GOLD)
    assert not bad.valid and bad.utility == INVALID_UTILITY
    wrong_key = score_sample(json.dumps(NULL | {"extra": 1}), GOLD)
    assert not wrong_key.valid


def test_score_sample_uses_eval_equality():
    s = score_sample(js(currency="USD", unit="millions", revenue=100.004), GOLD)
    assert s.fields_correct == 9  # within NUM_TOL, same rule as metrics.values_equal


def test_rank_samples_best_first_stable():
    a = js(currency="USD", unit="millions")  # 8
    b = js(currency="USD", unit="millions", revenue=100)  # 9
    c = js(currency="USD", unit="millions", revenue=7)  # 8 (wrong value, no hallucination)
    ranked = rank_samples([a, b, c], GOLD)
    assert [r.text for r in ranked] == [b, a, c]


def test_build_pair_requires_separation():
    good = js(currency="USD", unit="millions", revenue=100)
    halluc = js(currency="USD", unit="millions", revenue=100, total_assets=9)
    pair = build_pair([good, good, halluc, good], GOLD)
    assert pair["chosen"] == good and pair["rejected"] == halluc
    assert pair["chosen_utility"] - pair["rejected_utility"] == 2
    assert pair["rejected_hallucinated"] == 1 and pair["rejected_valid"]
    assert build_pair([good, good], GOLD) is None  # identical -> no signal
    assert build_pair([good], GOLD) is None
    # equal utility but different text (wrong value vs miss differ by 0) -> no pair
    miss = js(currency="USD", unit="millions")
    wrong = js(currency="USD", unit="millions", revenue=7)
    assert build_pair([miss, wrong], GOLD) is None
    # invalid sample is the rejected one
    p2 = build_pair([miss, "oops"], GOLD)
    assert p2["rejected"] == "oops" and not p2["rejected_valid"]
    # min_gap is honoured
    assert build_pair([good, miss], GOLD, min_gap=2.0) is None


def test_build_pair_strips_whitespace():
    good = js(currency="USD", unit="millions", revenue=100)
    assert build_pair([good + "\n", " " + good], GOLD) is None


# ---- per-example counts and paired bootstrap ----


def test_example_counts_agree_with_score():
    gold = GOLD
    preds = [
        NULL | {"revenue": 100.0},
        NULL | {"revenue": 100.0, "net_income": 3.0},
        None,
    ]
    counts = [example_counts(p, gold) for p in preds]
    s = score((p, gold) for p in preds)
    assert math.isclose(
        sum(c["numeric_correct"] for c in counts) / sum(c["numeric_total"] for c in counts),
        s["numeric_field_accuracy"],
    )
    assert math.isclose(
        sum(c["hallucinated"] for c in counts) / sum(c["gold_null"] for c in counts),
        s["hallucination_rate"],
    )


def test_paired_bootstrap_identical_and_shifted():
    a = [(3, 6), (6, 6), (0, 6), (5, 6)] * 10
    same = paired_bootstrap(a, a, n_boot=200)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0 and same["tied"] == 40
    b = [(min(6, x + 1), d) for x, d in a]
    up = paired_bootstrap(a, b, n_boot=500, seed=1)
    assert up["diff"] > 0 and up["ci_low"] > 0 and up["ci_low"] <= up["diff"] <= up["ci_high"]
    assert up["b_higher"] == 30 and up["tied"] == 10  # the (6, 6) examples cannot improve
    assert paired_bootstrap(a, b, n_boot=300, seed=4) == paired_bootstrap(a, b, n_boot=300, seed=4)
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:-1])


# ---- export helpers ----

SHOWN = '''# Modelfile generated by "ollama show"
FROM /blobs/sha256-abc
TEMPLATE """{{ .System }}
<|im_start|>assistant
"""
PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
PARAMETER temperature 0.6
LICENSE """Apache"""
'''


def test_modelfile_parts_and_build():
    tmpl, params = modelfile_parts(SHOWN)
    assert tmpl == "{{ .System }}\n<|im_start|>assistant\n"
    assert params == ["PARAMETER stop <|im_start|>", "PARAMETER stop <|im_end|>", "PARAMETER temperature 0.6"]
    mf = build_modelfile(Path("/x/model.gguf"), tmpl, params)
    assert mf.startswith('FROM /x/model.gguf\nTEMPLATE """{{ .System }}')
    assert modelfile_parts(mf) == (tmpl, params)
    assert "LICENSE" not in mf
    with pytest.raises(ValueError):
        build_modelfile(Path("m"), 'a"""b', [])
    with pytest.raises(ValueError):
        modelfile_parts("FROM x\n")


# ---- README / BASELINE table split ----


def test_finetuned_rows_only_in_readme_table():
    import summarize_baseline as sb

    gold = NULL | {"revenue": 10.0, "unit": "millions", "currency": "USD"}
    s = score([(dict(gold), gold)])
    s.update(valid_first=1.0, valid_final=1.0, quant="Q4_K_M", by_variant={"table": {"n": 1} | s})
    main = {"qwen3_8b": s, "finextract-qwen3-8b-sft": s}
    t = sb.doc_tables(main, {}, {}, {"qwen3_8b": {}, "finextract-qwen3-8b-sft": {}})
    rows = [r.split(" | ")[0] for r in t["readme_results"].splitlines()[2:]]
    assert rows == ["| qwen3 8B (Q4_K_M)", "| qwen3 8B + QLoRA SFT (Q4_K_M)"]
    assert "SFT" not in t["accuracy"] and "SFT" not in t["fields"] and "SFT" not in t["errors"]


def test_token_budget_chunks():
    from mlx_dpo_pairs import token_budget_chunks

    assert token_budget_chunks([100, 100, 100, 100, 100], 4, 1000) == [[0, 1, 2, 3], [4]]
    assert token_budget_chunks([600, 600, 300, 3000, 10], 4, 1000) == [[0], [1, 2], [3], [4]]
    assert token_budget_chunks([], 4, 1000) == []
    groups = token_budget_chunks([5, 7, 900, 120, 3, 3], 3, 1000)
    assert [i for g in groups for i in g] == list(range(6))  # order and coverage preserved


def test_tail_token_scores_match_full_scores():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from mlx_dpo import TAIL, tail_token_scores
    from mlx_lm_lora.trainer.dpo_trainer import get_token_scores

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(50, 8)
            self.mix = nn.Linear(8, 8)

        def __call__(self, x, cache=None):
            return mx.tanh(self.mix(mx.cumsum(self.embed_tokens(x), axis=1)))

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.lm_head = nn.Linear(8, 50)
            self.args = type("A", (), {"tie_word_embeddings": False})()

        def __call__(self, x, cache=None):
            return self.lm_head(self.model(x, cache))

    mx.random.seed(0)
    m = Tiny()
    n, prompt = TAIL + 200, TAIL + 120  # completion inside the tail, long prompt outside it
    x = mx.random.randint(0, 50, (1, n))
    mask = mx.concatenate([mx.zeros((1, prompt)), mx.ones((1, n - prompt - 30)), mx.zeros((1, 30))], axis=1)
    full = get_token_scores(m, x, mask).sum().item()
    tail = tail_token_scores(m, x, mask).sum().item()
    assert abs(full - tail) < 1e-4 and full < 0
