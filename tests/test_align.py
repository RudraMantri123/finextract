from finextract.align import align, declared_scales, find_mentions, states_period_end

STATEMENT = """CONSOLIDATED STATEMENTS OF OPERATIONS (In millions, except number of shares, which are reflected in thousands, and per-share amounts)
| | 2025 | 2024 | 2023 |
| --- | --- | --- | --- |
| Net sales: | | | |
| Products | $307,003 | $294,866 | $298,085 |
| Total net sales | 416,161 | 391,035 | 383,285 |
| Operating income (loss) | (2,214) | 123,216 | 114,301 |
| Net income | $112,010 | $93,736 | $96,995 |
| Earnings per share: | | | |
| Diluted | $7.46 | $6.08 | $6.13 |
| Diluted | 15,004,697 | 15,408,095 | 15,812,547 |"""


def test_declared_scale_ignores_except_clause():
    assert [w for _, w in declared_scales(STATEMENT)] == ["millions"]


def test_table_alignment_picks_target_year_and_scales():
    gold = {"revenue": 391035e6, "net_income": 93736e6, "diluted_eps": 6.08}
    r = align(STATEMENT, gold, "2024-09-28")
    assert r.status == "ok"
    t = r.target
    assert (t["revenue"], t["net_income"], t["diluted_eps"]) == (391035, 93736, 6.08)
    assert t["unit"] == "millions" and t["currency"] == "USD"
    assert t["fiscal_year_end"] is None  # no "September 28" in the passage


def test_parentheses_negative():
    r = align(STATEMENT, {"operating_income": -2214e6}, "2025-09-27")
    assert r.target["operating_income"] == -2214


def test_positive_gold_does_not_match_parenthesised_number():
    # 2,214 positive must not align to "(2,214)"
    r = align(STATEMENT, {"operating_income": 2214e6}, "2025-09-27")
    assert r.status == "ambiguous" or r.target["operating_income"] is None


def test_value_absent_gives_null():
    r = align(STATEMENT, {"total_assets": 359241e6, "revenue": 416161e6}, "2025-09-27")
    assert r.target["total_assets"] is None
    assert r.target["revenue"] == 416161


def test_narrative_scale_word_and_rounding():
    p = "Net sales were $47.9 billion in 2025, and the net loss was $1.25 billion."
    r = align(p, {"revenue": 47941e6, "net_income": -1249e6}, "2025-12-31")
    assert r.target["revenue"] == 47.9 and r.target["unit"] == "billions"
    assert r.target["net_income"] == -1.25  # "loss" wording carries the sign


def test_coarse_numbers_do_not_align():
    p = "Revenue was approximately $48 billion in 2025."
    r = align(p, {"revenue": 47941e6}, "2025-12-31")
    assert r.target["revenue"] is None


def test_thousands_scale():
    p = "(in thousands)\n| | 2025 |\n| --- | --- |\n| Revenues | $45,183,036 |"
    r = align(p, {"revenue": 45183036000}, "2025-12-31")
    assert r.target["revenue"] == 45183036 and r.target["unit"] == "thousands"


def test_value_without_field_label_is_ambiguous():
    p = "(in millions)\n| | 2025 |\n| --- | --- |\n| Total liabilities and equity | 359,241 |"
    r = align(p, {"total_assets": 359241e6}, "2025-09-27")
    assert r.status == "ambiguous"


def test_mixed_scales_rejected():
    p = (
        "(dollars in millions)\n| | 2025 |\n| --- | --- |\n| Total net sales | 416,161 |\n"
        "Total assets were $359.2 billion."
    )
    r = align(p, {"revenue": 416161e6, "total_assets": 359241e6}, "2025-09-27")
    assert r.status == "mixed_scale"


def test_percentages_ignored():
    p = "Diluted earnings per share grew 6.08% to $7.46."
    r = align(p, {"diluted_eps": 6.08}, "2025-09-27")
    assert r.target["diluted_eps"] is None


def test_period_end_detection():
    assert states_period_end("Years ended September 27, 2025", "2025-09-27")
    assert states_period_end("| Dec 27, 2025 | Dec 28, 2024 |", "2025-12-27")
    assert states_period_end("Sept. 27, 2025", "2025-09-27")
    assert not states_period_end("| 2025 | 2024 |", "2025-09-27")


def test_mentions_skip_numbers_in_row_labels():
    ms = find_mentions("| Note 12 revenue | 1,234 |")
    assert [m.value for m in ms] == [1234]


def test_restricted_cash_rows_do_not_label_cash():
    p = (
        "(in millions)\n| | 2025 |\n| --- | --- |\n"
        "| Cash, cash equivalents and restricted cash and cash equivalents, end of period | 36,305 |"
    )
    r = align(p, {"cash_and_equivalents": 36305e6}, "2025-09-27")
    assert r.status == "ambiguous"
