"""Cut candidate passages out of a 10-K's text.

Three kinds of candidates are produced; the label for each comes later from
:func:`finextract.align.align`:

* ``table``      - a Markdown table whose row labels name a target field (income
  statement, balance sheet, cash-flow statement, MD&A summary tables, EPS
  notes...), with up to ~600 chars of the text right before it (which usually
  carries the title and the "(in millions)" declaration).
* ``narrative``  - a window of prose (MD&A-style sentences) around a number that
  equals a gold value of this filing.
* ``distractor`` - prose or tables from the same filing with no field labels;
  normally all-null after alignment.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .align import FIELD_CONTEXT, find_mentions

MAX_CHARS = 5000
PRE_CONTEXT = 600
_ANY_FIELD = re.compile("|".join(p.pattern for p in FIELD_CONTEXT.values()), re.I)


@dataclass
class Candidate:
    kind: str
    text: str
    start: int  # char offset in the filing text (for dedup / provenance)


@dataclass
class Block:
    start: int
    text: str
    is_table: bool


def blocks(text: str) -> list[Block]:
    out: list[Block] = []
    pos = 0
    cur: list[str] = []
    cur_start = 0
    cur_table = None
    for line in text.split("\n"):
        is_tbl = line.lstrip().startswith("|")
        if cur and is_tbl != cur_table:
            out.append(Block(cur_start, "\n".join(cur), bool(cur_table)))
            cur = []
        if not cur:
            cur_start, cur_table = pos, is_tbl
        cur.append(line)
        pos += len(line) + 1
    if cur:
        out.append(Block(cur_start, "\n".join(cur), bool(cur_table)))
    return out


def _row_labels(table: str) -> list[str]:
    return [ln.strip().strip("|").split("|")[0].strip() for ln in table.split("\n")]


def table_score(table: str) -> int:
    """Number of rows whose label names one of the target fields."""
    return sum(1 for lab in _row_labels(table) if _ANY_FIELD.search(lab))


def _tail_sentences(prose: str, limit: int) -> str:
    """Last <= ``limit`` chars of ``prose``, starting at a sentence boundary if possible."""
    if len(prose) <= limit:
        return prose.strip()
    tail = prose[-limit:]
    m = re.search(r"(?<=[.:;])\s+(?=[A-Z(])", tail)
    return (tail[m.end() :] if m else tail).strip()


def _fit_table(table: str, budget: int) -> str:
    lines = table.split("\n")
    out, size = [], 0
    for ln in lines:
        if size + len(ln) + 1 > budget:
            break
        out.append(ln)
        size += len(ln) + 1
    return "\n".join(out) if len(out) >= 3 else ""


def table_candidates(text: str) -> list[tuple[int, Candidate]]:
    bl = blocks(text)
    out = []
    for i, b in enumerate(bl):
        if not b.is_table or b.text.count("\n") < 2:
            continue
        score = table_score(b.text)
        pre = _tail_sentences(bl[i - 1].text, PRE_CONTEXT) if i > 0 and not bl[i - 1].is_table else ""
        tbl = _fit_table(b.text, MAX_CHARS - len(pre) - 1)
        if not tbl:
            continue
        out.append((score, Candidate("table", f"{pre}\n{tbl}".strip(), b.start)))
    return out


def _sentence_window(line: str, pos: int, half: int = 600) -> tuple[int, int]:
    lo, hi = max(0, pos - half), min(len(line), pos + half)
    if lo > 0:
        m = re.search(r"(?<=[.;])\s+(?=[A-Z])", line[lo:pos])
        lo = lo + m.end() if m else lo
    if hi < len(line):
        ends = [m.end() for m in re.finditer(r"[.;](?=\s|$)", line[pos:hi])]
        hi = pos + ends[-1] if ends else hi
    return lo, hi


def narrative_candidates(text: str, gold_values: list[float]) -> list[tuple[int, Candidate]]:
    """Prose windows around numbers that equal (at some scale) any gold value."""
    golds = [abs(g) for g in gold_values if g]
    out = []
    for b in blocks(text):
        if b.is_table or len(b.text) < 200:
            continue
        hits = []
        for mt in find_mentions(b.text):
            if mt.percent or not _ANY_FIELD.search(mt.context):
                continue
            if mt.decimals < 2 and len(re.sub(r"\D", "", f"{mt.value:.{mt.decimals}f}").lstrip("0")) < 3:
                continue  # "$1.6 billion" is too coarse to identify a gold value
            scales = [1.0] if mt.scale_word is None and mt.decimals >= 2 else []
            if mt.scale_word:
                scales.append({"thousands": 1e3, "millions": 1e6, "billions": 1e9}[mt.scale_word])
            elif mt.declared:
                scales.append({"thousands": 1e3, "millions": 1e6, "billions": 1e9}[mt.declared])
            tol = 0.5 * 10 ** (-mt.decimals)
            if any(abs(mt.value * s - g) <= tol * s * 1.000001 for s in scales for g in golds):
                hits.append(mt.start)
        used_until = -1
        for h in hits:
            if h < used_until:
                continue
            lo, hi = _sentence_window(b.text, h)
            n_hits = sum(1 for x in hits if lo <= x < hi)
            out.append((n_hits, Candidate("narrative", b.text[lo:hi].strip(), b.start + lo)))
            used_until = hi
    return out


def distractor_candidates(text: str, rng: random.Random, n_prose: int, n_table: int) -> list[Candidate]:
    bl = blocks(text)
    prose = [b for b in bl if not b.is_table and len(b.text) > 1500]
    tables = [
        b
        for b in bl
        if b.is_table and b.text.count("\n") >= 3 and table_score(b.text) == 0 and len(b.text) < MAX_CHARS
    ]
    out = []
    for b in rng.sample(prose, min(n_prose, len(prose))):
        lo = rng.randrange(0, max(1, len(b.text) - 1400))
        lo2, hi = _sentence_window(b.text, lo + 700, half=700)
        out.append(Candidate("distractor", b.text[lo2:hi].strip(), b.start + lo2))
    for b in rng.sample(tables, min(n_table, len(tables))):
        out.append(Candidate("distractor", b.text, b.start))
    return out


def _round_robin_tables(scored: list[tuple[int, Candidate]]) -> list[Candidate]:
    """Order tables so every field gets its best tables early.

    Ranking by raw keyword count favours long income-statement-like tables and
    starves the balance sheet (total assets, cash); instead we take, field by
    field in turn, the next table whose row labels name that field (tables
    naming more distinct fields first).
    """

    def fields_in(c: Candidate) -> set[str]:
        labels = _row_labels("\n".join(ln for ln in c.text.split("\n") if ln.startswith("|")))
        return {f for f, rx in FIELD_CONTEXT.items() if any(rx.search(lab) for lab in labels)}

    info = [(c, fields_in(c)) for _s, c in scored]
    queues = {f: [c for c, fs in sorted(info, key=lambda x: -len(x[1])) if f in fs] for f in FIELD_CONTEXT}
    out: list[Candidate] = []
    seen: set[int] = set()
    while any(queues.values()):
        for f in FIELD_CONTEXT:
            while queues[f]:
                c = queues[f].pop(0)
                if id(c) not in seen:
                    seen.add(id(c))
                    out.append(c)
                    break
    return out


def candidates_for_filing(
    text: str, gold_values: list[float], rng: random.Random
) -> dict[str, list[Candidate]]:
    """Ordered candidate lists per variant (best first); caps are applied by the caller.

    The ``*_prior_year`` variants reuse the best table / narrative passages but
    ask for an earlier fiscal year shown in the same passage, so the model has
    to pick the right column or clause.
    """
    tables = _round_robin_tables(table_candidates(text))
    narr = [c for _s, c in sorted(narrative_candidates(text, gold_values), key=lambda x: -x[0])]
    return {
        "table": tables,
        "table_prior_year": tables[:6],
        "narrative": narr,
        "narrative_prior_year": narr[:4],
        "distractor": distractor_candidates(text, rng, n_prose=2, n_table=2),
    }
