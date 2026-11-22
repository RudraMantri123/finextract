"""Filing HTML -> plain text with financial tables rendered as Markdown.

Adapted from FinGround (``finground.ingest``, MIT, same author): the table
renderer keeps every value on its row and under its column header, which is
what makes statement passages extractable at all.
"""

from __future__ import annotations

import re
import warnings

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


# Cells that are only a currency sign / opening paren belong to the number on
# their right; a lone ")" or "%" belongs to the number on its left. SEC filings
# (Workiva, Toppan Merrill, ...) put each of these in its own <td>.
_PREFIX_CELL_RE = re.compile(r"^[\$€£¥(]+$")
_SUFFIX_CELL_RE = re.compile(r"^(?:\)|%|\)%|%\))$")
_NUMERIC_CELL_RE = re.compile(r"^[\$€£¥(]*\s*-?[\d,.]+\s*\)?%?$|^[—–-]+$")


def _cell_text(cell) -> str:
    text = cell.get_text(" ", strip=True).replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    # Inline-XBRL wraps the digits in their own tag, so "(" 321 ")" arrive as
    # separate strings; re-attach signs and parens to the number they mark.
    text = re.sub(r"([\$€£¥(])\s+(?=[\d.(])", r"\1", text)
    text = re.sub(r"(?<=[\d%])\s+(?=\))", "", text)
    return text.replace("|", "\\|")


def _row_cells(tr) -> list[tuple[str, int, int]]:
    """Non-empty logical cells of a row as ``(text, first_col, last_col)``.

    Column indices come from expanding ``colspan`` so cells in different rows
    can be aligned; currency/paren marker cells are fused into their number.
    """
    raw: list[tuple[str, int, int]] = []
    col = 0
    for cell in tr.find_all(["td", "th"], recursive=False):
        try:
            span = max(1, int(cell.get("colspan", 1)))
        except (TypeError, ValueError):
            span = 1
        text = _cell_text(cell)
        if text:
            raw.append((text, col, col + span - 1))
        col += span
    fused: list[tuple[str, int, int]] = []
    pending: tuple[str, int] | None = None  # prefix text + its first column
    for text, c0, c1 in raw:
        if _PREFIX_CELL_RE.match(text):
            pending = (pending[0] + text, pending[1]) if pending else (text, c0)
            continue
        if pending:
            text, c0 = pending[0] + text, pending[1]
            pending = None
        if _SUFFIX_CELL_RE.match(text) and fused:
            prev, p0, _p1 = fused[-1]
            fused[-1] = (prev + text, p0, c1)
            continue
        fused.append((text, c0, c1))
    if pending:
        fused.append((pending[0], pending[1], pending[1]))
    return fused


def _column_slots(rows: list[list[tuple[str, int, int]]]) -> list[tuple[int, int]]:
    """Cluster cell column-ranges into the table's logical columns.

    A cell spanning two or more disjoint ranges (e.g. "Years ended" over three
    fiscal-year columns) is a grouping header, not a column, so it is ignored
    here; spacer cells are already gone, so their columns simply vanish.
    """
    spans = sorted({(c0, c1) for row in rows for _t, c0, c1 in row})

    def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return a[0] <= b[1] and b[0] <= a[1]

    def _is_grouping(sp: tuple[int, int]) -> bool:
        inner = [o for o in spans if o != sp and _overlaps(o, sp)]
        return any(not _overlaps(x, y) for i, x in enumerate(inner) for y in inner[i + 1 :])

    slots: list[list[int]] = []
    for sp in (sp for sp in spans if not _is_grouping(sp)):
        if slots and sp[0] <= slots[-1][1]:
            slots[-1][1] = max(slots[-1][1], sp[1])
        else:
            slots.append([sp[0], sp[1]])
    return [(a, b) for a, b in slots]


def table_to_markdown(table) -> str:
    """Render one HTML ``<table>`` as a Markdown table (or plain lines).

    Flattening a financial statement with ``get_text`` interleaves line items
    and numbers into an unreadable stream, and the model then misattributes
    figures to years or rows. Markdown keeps each value on its row and under
    its column header, which both the retriever and the answerer can read.

    Leading rows with an empty first cell (the fiscal-year headings in SEC
    statements) or made of ``<th>`` are merged into the header; if there are
    none the first row serves as header. Layout-only tables (one logical
    column, a single row such as an "Item 1A. | Risk Factors" heading, or
    bullet/footnote-marker + text) are emitted as plain lines.
    """
    rows: list[list[tuple[str, int, int]]] = []
    th_rows: list[bool] = []  # row made only of <th> cells
    for tr in table.find_all("tr"):
        cells = _row_cells(tr)
        if cells:
            rows.append(cells)
            th_rows.append(not tr.find_all("td", recursive=False))
    if not rows:
        return ""
    slots = _column_slots(rows)
    if not slots:
        return ""

    def _slot_of(c0: int, c1: int) -> int:
        for i, (a, b) in enumerate(slots):
            if c0 <= b and a <= c1:
                return i
        return len(slots) - 1

    grid: list[list[str]] = []
    for row in rows:
        out = [""] * len(slots)
        for text, c0, c1 in row:
            i = _slot_of(c0, c1)
            out[i] = f"{out[i]} {text}".strip()
        grid.append(out)

    width = len(slots)
    if (
        width == 1
        or len(grid) == 1
        or (width == 2 and all(len(r[0]) <= 4 and not _NUMERIC_CELL_RE.match(r[1]) for r in grid))
    ):
        return "\n".join(" ".join(c for c in r if c) for r in grid)

    n_head = 0
    for cells, is_th in zip(grid, th_rows, strict=True):
        if cells[0] and not is_th:  # a row label: the header block is over
            break
        n_head += 1
    if n_head == 0 or n_head == len(grid):
        n_head = 1

    def _line(cells: list[str]) -> str:
        return "|" + "".join(f" {c} |" if c else " |" for c in cells)

    header = [" ".join(c for c in col if c) for col in zip(*grid[:n_head], strict=True)]
    lines = [_line(header), "|" + " --- |" * width]
    lines += [_line(r) for r in grid[n_head:]]
    return "\n".join(lines)


def html_to_text(html: str) -> str:
    """Extract readable text from a filing's primary HTML document.

    Tables become Markdown (see :func:`table_to_markdown`) on their own lines so
    the chunker can recognise and keep them whole; everything else is flattened
    to whitespace-normalised text as before.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    # Innermost tables first so a nested table is rendered before its parent.
    for table in reversed(soup.find_all("table")):
        md = table_to_markdown(table)
        table.replace_with(NavigableString(f"\n{md}\n" if md else " "))
    text = soup.get_text(separator=" ")
    # Normalize whitespace: collapse runs, but keep it readable.
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
