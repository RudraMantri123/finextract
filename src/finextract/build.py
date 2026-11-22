"""Build the FinExtract dataset: XBRL gold + 10-K passages -> JSONL splits.

python -m finextract.build            # full build (downloads are cached)
python -m finextract.build --limit 3  # quick smoke run on 3 companies
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from . import sec
from .align import align
from .companies import SECTOR_OF, SECTORS, TICKERS
from .htmltext import html_to_text
from .passages import candidates_for_filing
from .schema import NUMERIC_FIELDS, Extraction
from .xbrl import filing_periods

ROOT = sec.ROOT
TEXT_DIR = ROOT / "data" / "interim" / "text"
OUT_DIR = ROOT / "data" / "processed"
SEED = 13
N_FILINGS = 3
# Some tickers now resolve to a new holding-company CIK with no 10-K history.
CIK_OVERRIDES = {"XOM": "0000034088"}

CAPS = {"table": 10, "table_prior_year": 5, "narrative": 5, "narrative_prior_year": 3, "distractor": 3}
# Non-distractor passages whose label comes out all-null are still useful hard
# negatives (e.g. a segment table), but cap them per filing and variant so null
# examples do not swamp the set.
MAX_ALL_NULL = {
    "table": 2,
    "table_prior_year": 1,
    "narrative": 1,
    "narrative_prior_year": 1,
    "distractor": 99,
}


def _submission_pages(cik: str):
    """The "recent" block, then older pages (prolific filers such as big banks
    push their 10-Ks out of "recent" with thousands of 424B2 filings)."""
    sub = sec.submissions(cik)
    yield sub["filings"]["recent"]
    for page in sub["filings"].get("files", []):
        yield sec.fetch_json(f"https://data.sec.gov/submissions/{page['name']}")


def recent_10ks(cik: str, n: int = N_FILINGS) -> list[dict]:
    out: list[dict] = []
    for rec in _submission_pages(cik):
        _collect_10ks(rec, out, n)
        if len(out) == n:
            break
    return out


def _collect_10ks(rec: dict, out: list[dict], n: int) -> None:
    for i, form in enumerate(rec["form"]):
        if form == "10-K":
            out.append(
                {
                    "accession": rec["accessionNumber"][i],
                    "primary_document": rec["primaryDocument"][i],
                    "filing_date": rec["filingDate"][i],
                    "report_date": rec["reportDate"][i],
                }
            )
        if len(out) == n:
            return


def filing_text(ticker: str, cik: str, f: dict) -> str:
    path = TEXT_DIR / f"{ticker}-{f['accession']}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    html = sec.filing_document(cik, f["accession"], f["primary_document"])
    text = html_to_text(html)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def assign_splits(tickers: list[str], seed: int = SEED) -> dict[str, str]:
    """Company-level split, stratified by sector: ~20% test, ~10% val, rest train."""
    out = {}
    for group in SECTORS.values():
        group = [t for t in group if t in tickers]
        order = sorted(group, key=lambda t: hashlib.sha1(f"{seed}-{t}".encode()).hexdigest())
        n_test = max(1, round(0.2 * len(order)))
        n_val = max(1, round(0.1 * len(order)))
        for i, t in enumerate(order):
            out[t] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def build_filing(
    ticker: str, cik: str, facts: dict, f: dict, stats: collections.Counter, rng: random.Random
) -> list[dict]:
    periods = filing_periods(facts, f["accession"])
    if not periods:
        stats["filing_no_xbrl_periods"] += 1
        return []
    years = collections.Counter(end[:4] for end in periods)
    periods = {e: p for e, p in periods.items() if years[e[:4]] == 1}  # unambiguous FY label
    ends = sorted(periods, reverse=True)
    if not ends:
        stats["filing_fy_collision"] += 1
        return []
    current = f["report_date"] if f["report_date"] in periods else ends[0]
    priors = [e for e in ends if e != current]
    text = filing_text(ticker, cik, f)
    all_gold = [v for p in periods.values() for v in p.values.values()]
    cands = candidates_for_filing(text, all_gold, rng)

    examples: list[dict] = []
    for kind, cand_list in cands.items():
        cap = CAPS[kind]
        kept = 0
        kept_null = 0
        for cand in cand_list:
            if kept >= cap:
                break
            if kind.endswith("prior_year"):
                if not priors:
                    break
                end = rng.choice(priors)
            else:
                end = current
            pf = periods[end]
            res = align(cand.text, pf.values, end)
            if res.status != "ok":
                stats[f"drop_{res.status}"] += 1
                if res.status == "ambiguous":
                    stats[f"drop_ambiguous_{res.reason.split()[0]}"] += 1
                continue
            Extraction.model_validate(res.target)  # schema guard
            if all(res.target[k] is None for k in NUMERIC_FIELDS):
                if kept_null >= MAX_ALL_NULL[kind]:
                    stats["skip_all_null_over_cap"] += 1
                    continue
                kept_null += 1
            stats[f"kept_{kind}"] += 1
            kept += 1
            examples.append(
                {
                    "ticker": ticker,
                    "fiscal_year": int(end[:4]),
                    "variant": kind,
                    "passage": cand.text,
                    "target": res.target,
                    "source": {
                        "accession": f["accession"],
                        "filing_date": f["filing_date"],
                        "period_end": end,
                        "char_offset": cand.start,
                        "concepts": {k: pf.concepts[k] for k in NUMERIC_FIELDS if res.target[k] is not None},
                        "xbrl_values": pf.values,
                    },
                    "evidence": res.evidence,
                }
            )
    return examples


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N companies")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    tickers = TICKERS[: args.limit] if args.limit else TICKERS
    tmap = sec.ticker_map() | CIK_OVERRIDES
    rng = random.Random(SEED)
    stats: collections.Counter = collections.Counter()
    examples: list[dict] = []
    seen: set[str] = set()
    for t in tickers:
        cik = tmap[t]
        facts = sec.company_facts(cik)
        filings = recent_10ks(cik)
        n_before = len(examples)
        for f in filings:
            try:
                exs = build_filing(t, cik, facts, f, stats, rng)
            except Exception as exc:  # keep going; report in stats
                stats["filing_error"] += 1
                print(f"  ! {t} {f['accession']}: {exc!r}")
                continue
            for ex in exs:
                h = hashlib.sha1(ex["passage"].encode()).hexdigest()
                key = f"{h}-{ex['fiscal_year']}"
                if key in seen:
                    stats["drop_duplicate"] += 1
                    continue
                seen.add(key)
                examples.append(ex)
        print(f"{t}: {len(filings)} filings, {len(examples) - n_before} examples", flush=True)

    splits = assign_splits(tickers)
    args.out.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict]] = collections.defaultdict(list)
    counters: collections.Counter = collections.Counter()
    for ex in examples:
        base = f"{ex['ticker']}-FY{ex['fiscal_year']}-{ex['source']['accession']}-{ex['variant']}"
        counters[base] += 1
        ex = {"id": f"{base}-{counters[base]:02d}", **ex, "sector": SECTOR_OF[ex["ticker"]]}
        by_split[splits[ex["ticker"]]].append(ex)
    for name in ("train", "val", "test"):
        rows = by_split.get(name, [])
        rng.shuffle(rows)
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for ex in rows:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} examples, {len({e['ticker'] for e in rows})} companies")
    meta = {"stats": dict(stats), "splits": splits}
    (args.out / "build_stats.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
