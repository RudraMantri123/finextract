import json
from pathlib import Path

import pytest

from finextract.build import assign_splits
from finextract.companies import TICKERS

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def test_assign_splits_is_company_level_and_deterministic():
    a, b = assign_splits(TICKERS), assign_splits(TICKERS)
    assert a == b
    assert set(a) == set(TICKERS)
    assert {"train", "val", "test"} == set(a.values())


@pytest.mark.skipif(not (DATA / "test.jsonl").exists(), reason="dataset not built")
def test_no_company_or_passage_leaks_across_splits():
    tickers, passages = {}, {}
    for name in ("train", "val", "test"):
        rows = [json.loads(x) for x in open(DATA / f"{name}.jsonl", encoding="utf-8")]
        tickers[name] = {r["ticker"] for r in rows}
        passages[name] = {r["passage"] for r in rows}
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids))
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not tickers[x] & tickers[y], f"company leak {x}/{y}"
        assert not passages[x] & passages[y], f"passage leak {x}/{y}"


@pytest.mark.skipif(not (DATA / "test.jsonl").exists(), reason="dataset not built")
def test_every_nonnull_label_traces_to_xbrl():
    from finextract.schema import NUMERIC_FIELDS, UNIT_SCALE, Extraction

    for name in ("train", "val", "test"):
        for line in open(DATA / f"{name}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            Extraction.model_validate(r["target"])
            t, xb = r["target"], r["source"]["xbrl_values"]
            for f in NUMERIC_FIELDS:
                if t[f] is None:
                    continue
                assert f in r["source"]["concepts"]
                scale = 1.0 if f == "diluted_eps" else UNIT_SCALE[t["unit"]]
                # written value * scale must round to the XBRL fact
                assert abs(t[f] * scale - xb[f]) <= 0.5 * scale * 1.0001
