"""Align XBRL gold values to passage text.

A field's label is the XBRL value **only if that value is actually written in
the passage** (after unit scaling, with parentheses/minus/"loss" signs, at the
precision written) **next to a label that names the field** (the table row
label or the words right around a number in prose). Otherwise the label is
null. Examples where the value appears only without such a label are dropped
as *ambiguous* instead of being labelled either way.

Everything here is pure and network-free (unit-tested in tests/test_align.py).
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field

from .schema import MONEY_FIELDS, NUMERIC_FIELDS

SCALES: dict[str, float] = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}
_SCALE_WORD = {"thousand": "thousands", "million": "millions", "billion": "billions"}

# "(In millions, except per share)", "dollars in millions", "($ in thousands)",
# "(millions of dollars)", "in billions of U.S. dollars".
_DECLARED_RE = re.compile(
    r"\b(?:in|of)\s+(thousands|millions|billions)\b"
    r"|\(\s*(?:\$|dollars|usd)?\s*(thousands|millions|billions)\b"
    r"|\b(thousands|millions|billions)\s+of\s+(?:u\.s\.\s+)?dollars\b",
    re.I,
)

_NUM_RE = re.compile(
    r"(?<![\w.,/])"
    r"(?P<lp>\()?(?P<neg>[-−])?\$?\s?(?P<lp2>\()?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?![\d,]*\d)(?P<rp>\s?\))?(?P<pct>\s?%)?"
    r"(?:\s?(?P<scale>thousand|million|billion)s?\b)?",
    re.I,
)

FIELD_CONTEXT: dict[str, re.Pattern] = {
    "revenue": re.compile(r"revenue|net sales|\bsales\b", re.I),
    "net_income": re.compile(r"net\s+\(?(?:income|earnings|loss)|net\s+\(?loss\)?\s*income|\bprofit\b", re.I),
    "operating_income": re.compile(
        r"operating\s+\(?(?:income|profit|earnings|loss)|(?:income|earnings|loss)\)?\s+from\s+operations",
        re.I,
    ),
    "diluted_eps": re.compile(r"dilut", re.I),
    "total_assets": re.compile(r"total\s+assets", re.I),
    "cash_and_equivalents": re.compile(r"cash\s+and\s+(?:cash\s+)?equivalents", re.I),
}
# Context that disqualifies a mention even if the field keyword is present.
FIELD_EXCLUDE: dict[str, re.Pattern] = {
    # "Cash, cash equivalents and restricted cash" is a different (larger) total.
    "cash_and_equivalents": re.compile(r"restricted", re.I),
}
_LOSS_RE = re.compile(r"\bloss", re.I)


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    text: str
    value: float  # absolute value as written (no scaling)
    decimals: int
    negative: bool
    percent: bool
    scale_word: str | None  # "millions" if followed by "million", else None
    declared: str | None  # scale declared by the nearest preceding "(in millions)"
    in_table: bool
    context: str

    @property
    def sig_digits(self) -> int:
        return len(re.sub(r"[^\d]", "", self.text.split("%")[0]).lstrip("0"))

    def money_scale(self) -> str | None:
        return self.scale_word or self.declared


@dataclass
class AlignResult:
    status: str  # "ok" | "ambiguous" | "mixed_scale"
    target: dict | None
    evidence: dict = field(default_factory=dict)
    reason: str = ""


def declared_scales(text: str) -> list[tuple[int, str]]:
    """Positions and scales of "(in millions...)"-style declarations.

    A later scale inside the same parenthetical is an exception, not a new
    declaration: "(In millions, except shares, which are reflected in
    thousands)" declares millions.
    """
    out: list[tuple[int, str]] = []
    for m in _DECLARED_RE.finditer(text):
        word = next(g for g in m.groups() if g)
        if out:
            between = text[out[-1][0] : m.start()]
            if ")" not in between and "\n" not in between and "except" in between.lower():
                continue
        out.append((m.start(), word.lower()))
    return out


def _declared_at(decls: list[tuple[int, str]], pos: int) -> str | None:
    before = [w for p, w in decls if p < pos]
    if before:
        return before[-1]
    return decls[0][1] if decls else None


def _table_context(lines: list[tuple[int, str]], idx: int) -> str:
    """Row label plus the nearest preceding section-header row of the table."""

    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    label = cells(lines[idx][1])[0]
    header = ""
    j = idx - 1
    while j >= 0 and lines[j][1].lstrip().startswith("|"):
        cs = cells(lines[j][1])
        if cs and cs[0] and not any(cs[1:]) and "---" not in cs[0]:
            header = cs[0]
            break
        j -= 1
    return f"{header} {label}".strip()


def find_mentions(text: str) -> list[Mention]:
    decls = declared_scales(text)
    lines: list[tuple[int, str]] = []
    pos = 0
    for line in text.split("\n"):
        lines.append((pos, line))
        pos += len(line) + 1
    out: list[Mention] = []
    for li, (lstart, line) in enumerate(lines):
        in_table = line.lstrip().startswith("|")
        for m in _NUM_RE.finditer(line):
            num = m.group("num")
            lp = bool(m.group("lp") or m.group("lp2"))
            rp = bool(m.group("rp"))
            negative = bool(m.group("neg")) or (lp and rp)
            if in_table:
                cell0 = line.strip().strip("|").split("|")[0]
                if m.start() < line.find(cell0) + len(cell0):
                    continue  # a number inside the row label (e.g. "Note 12")
                context = _table_context(lines, li)
            else:
                context = line[max(0, m.start() - 200) : m.end() + 60]
            scale = m.group("scale")
            out.append(
                Mention(
                    start=lstart + m.start(),
                    end=lstart + m.end(),
                    text=m.group(0).strip(),
                    value=float(num.replace(",", "")),
                    decimals=len(num.split(".")[1]) if "." in num else 0,
                    negative=negative,
                    percent=bool(m.group("pct")),
                    scale_word=_SCALE_WORD[scale.lower()] if scale else None,
                    declared=_declared_at(decls, lstart + m.start()),
                    in_table=in_table,
                    context=context,
                )
            )
    return out


def _numeric_equal(written: float, decimals: int, scale: float, gold_abs: float) -> bool:
    tol = 0.5 * 10 ** (-decimals) * scale
    return abs(written * scale - gold_abs) <= tol * (1 + 1e-9)


def _sig_digits(value: float, decimals: int) -> int:
    digits = f"{value:.{decimals}f}".replace(".", "").lstrip("0")
    return len(digits)


def match_field(field_name: str, gold: float, mentions: list[Mention]) -> tuple[list, bool]:
    """Return (contextual matches, any_numeric_match).

    Each contextual match is ``(signed_value_as_written, scale_name|None, mention)``.
    ``any_numeric_match`` is True if the value appears anywhere at any plausible
    scale, ignoring sign and context (used to flag ambiguous examples).
    """
    if gold == 0:
        return [], False
    gabs = abs(gold)
    ctx_re = FIELD_CONTEXT[field_name]
    matches = []
    anywhere = False
    for mt in mentions:
        if mt.percent:
            continue
        if field_name == "diluted_eps":
            if mt.scale_word or mt.decimals < 2:
                continue
            if not _numeric_equal(mt.value, mt.decimals, 1.0, gabs):
                continue
            scale_name = None
        else:
            if _sig_digits(mt.value, mt.decimals) < 3:
                continue
            scale_name = mt.money_scale()
            if scale_name is None:
                if any(_numeric_equal(mt.value, mt.decimals, s, gabs) for s in SCALES.values()):
                    anywhere = True
                continue
            if not _numeric_equal(mt.value, mt.decimals, SCALES[scale_name], gabs):
                continue
        anywhere = True
        if not ctx_re.search(mt.context):
            continue
        excl = FIELD_EXCLUDE.get(field_name)
        if excl and excl.search(mt.context):
            continue
        if gold > 0 and mt.negative:
            continue
        if gold < 0 and not (mt.negative or _LOSS_RE.search(mt.context)):
            continue
        signed = -mt.value if gold < 0 else mt.value
        matches.append((signed, scale_name, mt))
    return matches, anywhere


_MONTHS = {i: (calendar.month_name[i], calendar.month_abbr[i]) for i in range(1, 13)}


def states_period_end(text: str, end_iso: str) -> bool:
    """True if the passage states the month+day of ``end_iso`` and its year."""
    y, mth, d = (int(x) for x in end_iso.split("-"))
    full, abbr = _MONTHS[mth]
    names = [full, abbr + r"\.?"] + ([r"Sept\.?"] if mth == 9 else [])
    md = re.compile(rf"\b(?:{'|'.join(names)})\s+{d}\b", re.I)
    return bool(md.search(text)) and re.search(rf"\b{y}\b", text) is not None


def align(passage: str, gold: dict[str, float], period_end: str) -> AlignResult:
    """Build the target for ``passage`` from XBRL ``gold`` values of one fiscal year."""
    mentions = find_mentions(passage)
    target: dict = {f: None for f in ("fiscal_year_end", "currency", "unit", *NUMERIC_FIELDS)}
    evidence: dict = {}
    per_field: dict[str, list] = {}
    for fld in NUMERIC_FIELDS:
        if fld not in gold:
            continue
        matches, anywhere = match_field(fld, gold[fld], mentions)
        if matches:
            per_field[fld] = matches
        elif anywhere:
            return AlignResult("ambiguous", None, reason=f"{fld} value present without label")

    # Monetary fields must share one scale (the passage's `unit`).
    money = [f for f in per_field if f in MONEY_FIELDS]
    unit = None
    if money:
        common = set.intersection(*({s for _, s, _ in per_field[f]} for f in money))
        if not common:
            return AlignResult("mixed_scale", None, reason="monetary values at different scales")
        unit = min(common, key=lambda s: SCALES[s])  # most precise shared scale
    for fld, matches in per_field.items():
        if fld in MONEY_FIELDS:
            matches = [m for m in matches if m[1] == unit]
        best = max(matches, key=lambda m: m[2].decimals)  # most precise rendering
        target[fld] = best[0]
        evidence[fld] = {"text": best[2].text, "context": best[2].context[:160]}
    if per_field:
        target["currency"] = "USD"
        target["unit"] = unit
    if states_period_end(passage, period_end):
        target["fiscal_year_end"] = period_end
    return AlignResult("ok", target, evidence)
