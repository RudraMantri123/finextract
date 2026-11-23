import collections
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_baseline as sb  # noqa: E402
from error_analysis import classify  # noqa: E402

from finextract.metrics import score  # noqa: E402
from finextract.schema import ALL_FIELDS  # noqa: E402

NULL = {f: None for f in ALL_FIELDS}


def test_md_table_alignment_and_rows():
    t = sb.md_table(["a", "b"], ["l", "r"], [["x", "1"], ["y", "2"]])
    assert t.splitlines() == ["| a | b |", "|---|---:|", "| x | 1 |", "| y | 2 |"]


def test_replace_blocks_replaces_only_marked_and_is_idempotent():
    doc = "intro\n<!-- table:t1 -->\n| old |\n<!-- /table:t1 -->\nmiddle\n<!-- table:t2 -->\nkeep?\n<!-- /table:t2 -->\n"
    new = sb.replace_blocks(doc, {"t1": "| new |", "absent": "| x |"})
    assert "| new |" in new and "| old |" not in new
    assert "keep?" in new  # t2 not provided -> untouched
    assert new.startswith("intro\n") and "middle\n" in new
    assert sb.replace_blocks(new, {"t1": "| new |"}) == new


def test_replace_blocks_body_with_backslashes_is_literal():
    doc = "<!-- table:t -->\nx\n<!-- /table:t -->"
    assert sb.replace_blocks(doc, {"t": r"a \1 b"}) == "<!-- table:t -->\na \\1 b\n<!-- /table:t -->"


def test_replace_blocks_unbalanced_raises():
    with pytest.raises(ValueError):
        sb.replace_blocks("<!-- table:t1 -->\nno end", {"t1": "| x |"})


def _summary(pairs, quant):
    s = score(pairs)
    s.update(valid_first=1.0, valid_final=1.0, quant=quant, by_variant={"table": {"n": len(pairs)} | s})
    return s


def test_doc_tables_rows_labels_and_missing_timing():
    gold = NULL | {"revenue": 10.0, "unit": "millions", "currency": "USD"}
    good = _summary([(dict(gold), gold)], "Q4_K_M")
    bad = _summary([(gold | {"revenue": 11.0, "net_income": 3.0}, gold)], "Q5_K_M")
    main = {"llama3.2_latest": good, "llama3.2_3b-instruct-q5_K_M": bad, "mistral_7b-instruct": good}
    timing = {
        "llama3.2_latest": good
        | {
            "n": 1,
            "latency_p50_s": 1.234,
            "latency_p95_s": 2.0,
            "ttft_p50_s": 0.1,
            "ttft_p95_s": 0.2,
            "decode_tok_per_s_mean": 100.04,
            "prompt_tokens_mean": 800.4,
            "ollama_ps_size_mb": 3238,
            "peak_ollama_rss_mb": 3160.4,
            "identical_to_main": 1.0,
        }
    }
    errors = {
        "llama3.2_latest": collections.Counter(),
        "llama3.2_3b-instruct-q5_K_M": collections.Counter(sign=1),
    }
    temp = {
        "mistral_7b-instruct": {
            "t0": {"example_exact_match": 0.5, "numeric_field_accuracy": 0.75},
            "t07_runs": [{}, {}, {}],
            "t07_example_exact_match_mean": 0.4,
            "t07_example_exact_match_sd": 0.02,
            "t07_numeric_field_accuracy_mean": 0.7,
            "t07_numeric_field_accuracy_sd": 0.01,
            "t07_valid_first_mean": 1.0,
            "t07_identical_across_seeds": 0.5,
        }
    }
    t = sb.doc_tables(main, timing, temp, errors)
    rows = t["readme_results"].splitlines()[2:]
    # DISPLAY order, quant taken from the run metadata
    assert [r.split(" | ")[0] for r in rows] == [
        "| llama3.2 3B (Q4_K_M)",
        "| llama3.2 3B (Q5_K_M)",
        "| mistral 7B (Q4_K_M)",
    ]
    assert "1.23 / 2.00" in rows[0] and "| 100.0 | 3238 |" in rows[0]
    assert "n/a / n/a" in rows[1]  # no timing pass -> n/a, never a fabricated number
    acc = t["accuracy"].splitlines()[3]
    assert "| 0.0% |" in acc  # bad run: no exact match
    # quantisation table: only llama3.2 keys, in Q4 -> Q5 -> Q8 order
    qrows = t["quant"].splitlines()[2:]
    assert [r.split(" | ")[0] for r in qrows] == ["| Q4_K_M", "| Q5_K_M"]
    assert qrows[0].endswith("| 3160 |")
    # latency table only lists runs with a timing pass
    assert len(t["latency"].splitlines()) == 3
    assert t["errors"].splitlines()[3].startswith("| llama3.2 Q5_K_M | 1 |")
    assert (
        t["temperature"].splitlines()[2]
        == "| mistral:7b | 50.0% | 75.0% | 40.0% ± 2.0% | 70.0% ± 1.0% | 100% | 50.0% |"
    )
    assert "nan" not in "".join(t.values()).lower()


def test_classify_error_kinds():
    nums = {391035.0, 383285.0}
    assert classify(391035.0, None, nums) == "halluc_copied"
    assert classify(5.0, None, nums) == "halluc_invented"
    assert classify(None, 391035.0, nums) == "missed"
    assert classify(-391035.0, 391035.0, nums) == "sign"
    assert classify(391035000.0, 391035.0, nums) == "unit_conversion"
    assert classify(383285.0, 391035.0, nums) == "wrong_cell"
    assert classify(7.0, 391035.0, nums) == "other"
