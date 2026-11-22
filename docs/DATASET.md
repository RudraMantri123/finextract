# FinExtract dataset card

Structured extraction of headline financial figures from messy 10-K text.
Every non-null label is an SEC XBRL fact that is **written in the passage**;
null means "this passage does not state it for the target fiscal year".

Built by `python -m finextract.build` (deterministic; a rebuild from the
on-disk cache reproduces the JSONL files byte for byte).

## Task

Input: one passage of 10-K text (Markdown tables and/or prose) plus a target
fiscal year ("the fiscal year that ended in calendar year 2024").
Output: one JSON object (`src/finextract/schema.py`, Pydantic `Extraction`):

| field | type | definition |
|---|---|---|
| `fiscal_year_end` | `"YYYY-MM-DD"` or null | end date of the target fiscal year, if the passage states its month, day and year |
| `currency` | `"USD"` or null | currency of the extracted amounts; null when no numeric field is non-null |
| `unit` | `"thousands"`/`"millions"`/`"billions"` or null | scale of the monetary fields as written; null when no monetary field is non-null |
| `revenue` | number or null | total revenue / total net sales |
| `net_income` | number or null | net income attributable to the company |
| `operating_income` | number or null | operating income / income from operations |
| `diluted_eps` | number or null | diluted EPS in dollars per share (never scaled by `unit`) |
| `total_assets` | number or null | total assets at fiscal-year end |
| `cash_and_equivalents` | number or null | cash and cash equivalents at fiscal-year end |

Conventions:

* **Values as written, in the passage's unit.** A table headed "(in millions)"
  showing `391,035` gives `revenue = 391035, unit = "millions"`; a sentence
  "total assets were $100.5 billion" gives `100.5, unit = "billions"`. All
  monetary fields of one example share one unit (examples where they would not
  are dropped, see below).
* **Signs.** Losses are negative: `(2,214)` in a table, `-2,214`, or prose such
  as "a net loss of $1.25 billion" (sign carried by the word "loss").
* **Null** = not stated in this passage for the target year, not "unknown".
  A passage that shows 2025 and 2024 but is asked about 2023 is all-null.

Record format (`data/processed/{train,val,test}.jsonl`):

```json
{"id": "AAPL-FY2025-0000320193-25-000079-table-01", "ticker": "AAPL", "fiscal_year": 2025,
 "variant": "table", "passage": "...", "target": {...9 fields...},
 "source": {"accession": "0000320193-25-000079", "filing_date": "...", "period_end": "2025-09-27",
            "char_offset": 123456, "concepts": {"revenue": "RevenueFromContractWithCustomerExcludingAssessedTax", ...},
            "xbrl_values": {"revenue": 416161000000.0, ...}},
 "evidence": {"revenue": {"text": "416,161", "context": "Net sales: Total net sales"}, ...},
 "sector": "tech"}
```

`source.xbrl_values` holds all gold facts for that fiscal year (also the ones
that are null in this passage); `evidence` is the exact string and row label
or sentence the aligner matched, for auditing.

## Sources

* **Companies:** 59 large US filers in 7 sectors (`src/finextract/companies.py`),
  including the 8 FinGround tickers (AAPL MSFT AMZN GOOGL NVDA TSLA JPM KO).
  CIKs come from SEC `company_tickers.json` (XOM pinned to its historical CIK
  0000034088 because the ticker now maps to a new holding-company CIK without
  10-K history).
* **Filings:** the 3 most recent `10-K` filings per company from
  `data.sec.gov/submissions` (older pages followed when needed, e.g. banks),
  177 filings in total; the primary document only (no exhibits).
* **Labels:** `data.sec.gov/api/xbrl/companyfacts`. For a filing we use only
  facts whose `accn` is that filing's accession, so comparatives for prior
  years are the values printed in that same document (later restatements do
  not leak in). Duration facts must span 340-380 days; balance-sheet facts are
  instants at the fiscal-year end. A field with two different values for the
  same filing/period is left out rather than guessed.
* All HTTP responses are cached under `data/raw/` (git-ignored, ~1.0 GB);
  requests are throttled to <= 8/s with the User-Agent
  `FinExtract research rudramantri.dev@gmail.com`.

### XBRL concept mapping (first concept with a fact wins)

| field | us-gaap concepts in priority order | labels using each (all splits) |
|---|---|---|
| revenue | `Revenues`, `RevenuesNetOfInterestExpense`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `RevenueFromContractWithCustomerIncludingAssessedTax`, `SalesRevenueNet`, `RegulatedAndUnregulatedOperatingRevenue` | 460 / 61 / 353 / 9 / 0 / 0 |
| net_income | `NetIncomeLoss`, `ProfitLoss` | 1097 / 16 |
| operating_income | `OperatingIncomeLoss` | 529 |
| diluted_eps | `EarningsPerShareDiluted`, `EarningsPerShareBasicAndDiluted` | 762 / 0 |
| total_assets | `Assets` | 315 |
| cash_and_equivalents | `CashAndCashEquivalentsAtCarryingValue`, then `CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents` (fallback only when the first is absent for that period) | 375 / 94 |

`Revenues` ranks above `RevenueFromContract...` because the latter is often a
component (e.g. Walmart net sales excluding membership income). Banks have no
`OperatingIncomeLoss` and tag "cash and due from banks" differently, so those
fields are null for them by construction.

## Passage construction

The primary HTML document is converted to text with tables rendered as
Markdown (`htmltext.py`, adapted from FinGround). Candidates per filing:

* `table`: Markdown tables whose row labels name a target field (income
  statement, balance sheet, cash-flow statement, statement of equity, MD&A
  summary and segment tables, EPS notes...), plus up to ~600 characters of the
  preceding text (usually the title and the "(in millions)" line). Tables are
  picked round-robin across fields so balance-sheet tables are not crowded out
  by income-statement-like tables; up to 10 per filing. Passages are capped at
  5,000 characters (long tables are cut at a row boundary).
* `table_prior_year`: the same top tables, but the target is an earlier fiscal
  year from the same filing, so the model must pick the right column (or
  correctly answer null when that year is not shown). Up to 5 per filing.
* `narrative` / `narrative_prior_year`: ~1,200-character sentence-aligned
  windows of prose (mostly MD&A) around a number that equals some gold value of
  the filing at >= 3 significant digits ("$52.9 billion", "Operating income was
  $68.6 billion and $80.0 billion for 2024 and 2025"). Up to 5 + 3 per filing.
* `distractor`: random prose windows and tables without field labels from the
  same filing (2 + 2 per filing, all kept); normally all-null.

Non-distractor passages whose label comes out all-null (e.g. a segment table
whose "Total revenues" is a segment subtotal) are kept as hard negatives but
capped (2 per filing for `table`, 1 for the others); 1,876 more were skipped.

## Alignment (how a label is decided)

`src/finextract/align.py`, unit-tested in `tests/test_align.py`. For each
field with an XBRL value V for the target year:

1. Parse every number in the passage with its sign (parentheses, leading
   minus), decimals, a trailing scale word ("million"/"billion"), a following
   `%` (percentages are ignored), and the scale declared by the nearest
   preceding "(in millions)", "$ in thousands", "(millions of dollars)"...
   declaration (a later scale inside the same parenthetical after "except", as
   in "(In millions, except ... shares, which are reflected in thousands)",
   is treated as an exception, not a new declaration).
2. A number matches if `written * scale` equals |V| to the written precision
   (`|written * scale - |V|| <= 0.5 * 10^-decimals * scale`) and has at least 3
   significant digits (EPS: no scale, at least 2 decimals).
3. It must sit next to a label that names the field: the table row label plus
   the nearest preceding section-header row ("Revenues:" + "Total"), or the
   ~200 characters before / 60 after a number in prose. Keyword patterns:
   revenue = `revenue|net sales|sales`; net income = `net income/earnings/loss,
   profit`; operating income = `operating income/profit/loss, income from
   operations`; EPS = `dilut`; total assets = `total assets`; cash = `cash and
   (cash) equivalents` but never a context containing `restricted`.
4. Sign: V > 0 never matches a negative rendering; V < 0 matches a negative
   rendering or a positive number whose context says "loss".
5. Label = the matched number as written (with sign), most precise rendering
   if several. If V appears at a matching scale **without** a field label (or
   with no determinable scale), the example is **dropped as ambiguous** instead
   of being labelled either way (400 dropped: revenue 115, cash 89, net income
   66, EPS 56, total assets 51, operating income 23). If the monetary fields
   only match at different scales, the example is dropped (3).
6. `unit` = the shared scale of the matched monetary fields; `currency` =
   "USD" if any numeric field is non-null; `fiscal_year_end` = the period end
   date if the passage contains its month+day (full, abbreviated or "Sept.")
   and its year.

## Counts

3,178 examples, 59 companies, 177 filings. Splits are **by company**
(stratified by sector, ~20% test / ~10% val): no company, filing or passage
appears in more than one split (checked in `tests/test_splits.py`).

| split | examples | companies | filings | all-null (6 numeric fields) |
|---|---:|---:|---:|---:|
| train | 2121 | 39 | 117 | 754 (36%) |
| val | 376 | 7 | 21 | 132 (35%) |
| test | 681 | 13 | 39 | 261 (38%) |

Test companies: AAPL AMZN COST DIS GE GS HON INTC MRK PEP PFE QCOM XOM.
Val companies: AXP DUK JNJ NFLX ORCL RTX WMT.

| variant | train | val | test |
|---|---:|---:|---:|
| table | 1034 | 193 | 328 |
| table_prior_year | 455 | 83 | 148 |
| narrative | 169 | 22 | 49 |
| narrative_prior_year | 112 | 15 | 39 |
| distractor | 351 | 63 | 117 |

### Field coverage (non-null count, null rate)

| field | train | val | test |
|---|---:|---:|---:|
| fiscal_year_end | 1217 (43%) | 243 (35%) | 332 (51%) |
| currency | 1367 (36%) | 244 (35%) | 420 (38%) |
| unit | 1322 (38%) | 230 (39%) | 399 (41%) |
| revenue | 606 (71%) | 80 (79%) | 197 (71%) |
| net_income | 765 (64%) | 136 (64%) | 212 (69%) |
| operating_income | 403 (81%) | 62 (84%) | 64 (91%) |
| diluted_eps | 517 (76%) | 95 (75%) | 150 (78%) |
| total_assets | 207 (90%) | 28 (93%) | 80 (88%) |
| cash_and_equivalents | 318 (85%) | 62 (84%) | 89 (87%) |

Units: train millions 1157 / billions 165 / none 799; val millions 173 /
thousands 39 (all NFLX) / billions 18 / none 146; test millions 342 / billions
57 / none 282. Examples with a negative value: train 7, val 0, test 14.
Passage length: mean ~1,500 characters, max 4,990.

## Quality audit (test split)

`python scripts/audit_sample.py --n 30 --seed 2026` (raw printout in
`results/audit_sample.txt`). I checked each of the 30 randomly sampled test
examples by hand against its passage: every non-null value (is it the right
row, column/year, sign and unit?) and every null (is the field really not
stated for that year?), plus `fiscal_year_end`.

| # | example | verdict |
|---:|---|---|
| 1 | DIS FY2026 balance sheet | correct (total assets, cash, date) |
| 2 | QCOM distractor (investment income table) | correct (all null) |
| 3 | PEP deferred-tax table | correct (all null) |
| 4 | QCOM segment reconciliation, unlabeled total row under "Revenues:" | correct (43,120 = consolidated revenue) |
| 5 | AMZN FY2022 income statement (years in ascending order) | correct (incl. negative NI and EPS) |
| 6 | INTC narrative "$52.9 billion" | correct |
| 7 | QCOM FY2022 cash-flow statement | correct (cash 3,099) |
| 8 | PFE narrative "$ 213 billion" total assets | correct |
| 9 | GS EPS table, prior year | correct (EPS 22.87; "net earnings to common" correctly not net income) |
| 10 | XOM narrative cash "$10.7 billion" | correct |
| 11 | PFE narrative total assets | correct |
| 12 | COST sales-per-warehouse table | correct (all null) |
| 13 | QCOM statement of equity | correct |
| 14 | INTC narrative, prior year not stated | correct (all null) |
| 15 | COST comprehensive income | correct |
| 16 | GS FY2021 selected data | values correct; `fiscal_year_end = 2021-12-31` is **debatable**: the passage says "Year Ended December" and "December 31, 2022" elsewhere, never "December 31, 2021" |
| 17 | QCOM tax-rate table | correct (all null) |
| 18 | GS deferred-tax table | correct (all null) |
| 19 | DIS subsidiary balance sheet (not consolidated) | correct (null; date correct) |
| 20 | AAPL comprehensive income | correct |
| 21 | XOM balance sheet with separate restricted-cash line | correct |
| 22 | QCOM distractor | correct |
| 23 | PEP statement of equity | correct |
| 24 | AMZN FX-effect table | correct (as-reported column) |
| 25 | MRK statement of equity (years stacked vertically) | correct |
| 26 | COST balance sheet, prior year | correct |
| 27 | DIS MD&A summary | correct (NI attributable to Disney, not total NI) |
| 28 | GE distractor | correct |
| 29 | AAPL segment table, prior year | correct |
| 30 | GE quarterly table (no annual figures) | correct (all null) |

**Result: 0 of 30 examples have a wrong numeric label or a wrong null
(0/180 numeric field labels); 1 of 30 has a debatable `fiscal_year_end`
(1/270 field labels overall).** With n = 30 this only bounds the example-level
error rate loosely (0/30 is compatible with a true rate up to ~10% at 95%
confidence, rule of three), so treat it as a sanity check, not a guarantee.

Before this final build, a concept-usage review (not the audit) found that the
restricted-cash fallback concept was being matched to rows such as "Cash, cash
equivalents and restricted cash, end of period"; the `restricted` exclusion was
added and the dataset rebuilt before the audit above.

## Known failure modes and biases

1. **False nulls from concept/label mismatch.** If the passage states the
   field with a different number than the chosen XBRL concept (e.g. a company
   whose "Revenues" includes items the passage's "Net sales" line excludes;
   restricted-cash-inclusive fallback vs. the balance-sheet cash line), the
   label is null although a reader would extract a value. The aligner cannot
   detect this case.
2. **Selection bias from dropping ambiguous examples.** 400 candidates were
   dropped because the gold value appeared without a field label (e.g. only
   in "Total liabilities and equity", or a "Cash, cash equivalents and
   restricted cash" row). The kept set over-represents cleanly labelled rows.
3. **Coarse context.** The section header used for context is the nearest
   preceding row with no values, which is sometimes an unrelated section
   ("Operating expenses: Net income"). Value equality at >= 3 significant
   digits keeps this from producing wrong labels in practice (none found in
   the audit), but a coincidental equal number in a labelled row would be
   accepted.
4. **Rounded prose values.** "$52.9 billion" is accepted as a rendering of
   52,853 million; the label is the rounded written value (52.9, billions).
5. **`fiscal_year_end` heuristic**: month+day and year anywhere in the passage
   (see audit #16). Treat this field as noisier than the numeric fields.
6. **Segment / subsidiary totals** look like consolidated figures (audit #19,
   GS #25 in an earlier sample) and are labelled null; models that extract
   them are scored as hallucinating. This is intended but strict.
7. **Coverage gaps.** No whole-dollar ("units") passages; "thousands" appears
   only for NFLX (val); only 21 examples contain a negative value; banks have
   no operating income or cash labels; WFC contributes 9 examples because its
   statements are in Exhibit 13, which is not downloaded.
8. **Markdown conversion artefacts** (column headers shifted relative to
   values, repeated header rows) are left in on purpose ("messy" input), but a
   few passages are hard even for a careful human.
9. **Prior-year variants reuse passages** of the current-year examples with a
   different target year, so passages repeat within a split (never across
   splits).
