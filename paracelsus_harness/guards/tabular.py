"""Deterministic EHR/MIS tabular lab-sheet column helper for Gate 1 & conflict guard (GUARD 0.4.1).

Strictly a verification helper (NEVER replaces LLM extraction):
1. Masks explicit reference-range columns so ``multi_value_conflict`` does not confuse
   reference ranges (``62-106``, ``< 115``, ``Ref Range`` column) with competing measurements,
   and so Gate 1 rejects hallucinated numbers quoted from reference-range cells.
2. Preserves row-level boundaries so nearest-preceding analyte anchors do not bleed across
   unpunctuated adjacent rows in copy-pasted EHR/MIS tables.
3. NEVER masks bare single numbers unless their column has an explicit reference header,
   guaranteeing multi-date dynamic tables (e.g. ``Креатинин | 90 | 240 | мкмоль/л``) retain
   ``multi_value_conflict`` detection, and NEVER classifies single prose lines with double spaces
   as tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

TabularDelimiter = Literal["pipe", "tab", "spaces"]

_MD_SEP_LINE_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")

_REF_HEADER_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"ref(?:erence|\.)?(?:\s*(?:range|interval|values?|limits?))?|"
    r"normal(?:\s*(?:range|values?|limits?))?|"
    r"range|limits?|"
    r"референс\w*|референтн\w*|"
    r"норм(?:а|ы|и|альн\w*)|"
    r"меж[іи]\s+норм\w*|предел\w*\s+норм\w*|"
    r"интервал\w*|інтервал\w*"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_GENERIC_HEADER_RE = re.compile(
    r"(?<![a-zа-яёіїєґ])(?:"
    r"param(?:eter)?s?|analyte|test|name|component|lab|indicator|"
    r"value|result|measured|finding|"
    r"unit(?:s)?|uom|"
    r"date|time|"
    r"параметр\w*|показ(?:ател\w*|ник\w*)|анализ\w*|аналіз\w*|назв(?:ание|а)|тест|"
    r"значен\w*|результат\w*|"
    r"ед(?:\.\s*изм\.?|иниц\w*)?|од(?:\.\s*вим\.?|иниц\w*)?|"
    r"дата|час|время"
    r")(?![a-zа-яёіїєґ])",
    re.IGNORECASE,
)

_HEADER_DATE_TOKEN_RE = re.compile(
    r"^\s*(?:"
    r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
    r"|\d{4}[./-]\d{1,2}[./-]\d{1,2}"
    r"|(?:0[1-9]|[12]\d|3[01])[./](?:0[1-9]|1[0-2])"
    r")\s*$"
)

# Explicit reference-range or inequality syntax inside a cell (without parentheses required).
# Intentionally excludes bare single numbers (e.g. "90", "240"), dates ("01.01.2026"),
# and slash blood-pressure pairs ("120/80").
_REF_CELL_VALUE_RE = re.compile(
    r"^\s*(?:"
    r"(?:[\[\(]\s*)?\d+(?:[.,]\d+)?\s*(?:-|–|—)\s*\d+(?:[.,]\d+)?(?:\s*[\]\)])?"
    r"|(?:<=|>=|≤|≥|<|>)\s*\d+(?:[.,]\d+)?"
    r"|(?:до|up\s+to)\s+\d+(?:[.,]\d+)?"
    r"|(?:від|от|from)\s+\d+(?:[.,]\d+)?\s+(?:до|to)\s+\d+(?:[.,]\d+)?"
    r")(?:\s+[^\d\s].*)?\s*$",
    re.IGNORECASE,
)

_MULTI_SPACE_SPLIT_RE = re.compile(r"[ ]{2,}")


@dataclass(frozen=True, slots=True)
class TabularCell:
    """Single cell inside a detected tabular lab-sheet row with exact source offsets."""

    col_index: int
    text: str
    start_offset: int
    end_offset: int
    is_reference: bool = False


@dataclass(frozen=True, slots=True)
class TabularRow:
    """Detected tabular lab-sheet row with exact source offsets."""

    row_index: int
    start_offset: int
    end_offset: int
    delimiter: TabularDelimiter
    cells: tuple[TabularCell, ...]
    is_header: bool = False


@dataclass(frozen=True, slots=True)
class TabularLabInfo:
    """Parsed tabular lab-sheet metadata for a clinical note."""

    rows: tuple[TabularRow, ...] = ()
    reference_spans: tuple[tuple[int, int], ...] = ()

    def is_in_reference_span(self, orig_start: int, orig_end: int | None = None) -> bool:
        """Return True if ``orig_start`` (or ``[orig_start, orig_end)``) hits a reference cell."""
        if not self.reference_spans:
            return False
        end = orig_start + 1 if orig_end is None or orig_end <= orig_start else orig_end
        return any(r_st < end and orig_start < r_en for r_st, r_en in self.reference_spans)

    def row_for_offset(self, orig_offset: int) -> TabularRow | None:
        """Return the ``TabularRow`` containing ``orig_offset``, if any."""
        for row in self.rows:
            if row.start_offset <= orig_offset < row.end_offset:
                return row
        return None

    def row_bounds_for_offset(self, orig_offset: int) -> tuple[int, int] | None:
        """Return ``(row_start, row_end)`` for ``orig_offset`` inside a tabular row, else None."""
        row = self.row_for_offset(orig_offset)
        if row is None:
            return None
        return (row.start_offset, row.end_offset)


@dataclass(slots=True)
class _RawCandidateLine:
    line_index: int
    start_offset: int
    end_offset: int
    delimiter: TabularDelimiter
    cells: list[tuple[int, str, int, int]]
    is_md_separator: bool = False


def _split_delimited_cells(
    line: str,
    line_start: int,
    delimiter: TabularDelimiter,
) -> list[tuple[int, str, int, int]]:
    """Split a line into ``(raw_col_idx, trimmed_text, orig_start, orig_end)`` cells."""
    raw_spans: list[tuple[int, int]] = []
    if delimiter == "pipe":
        inner_start = 0
        inner_end = len(line)
        stripped_l = line.lstrip(" \t")
        if stripped_l.startswith("|"):
            inner_start = line.index("|") + 1
        stripped_r = line.rstrip(" \t")
        if stripped_r.endswith("|") and len(stripped_r) - 1 >= inner_start:
            inner_end = len(stripped_r) - 1
        pos = inner_start
        while True:
            bar = line.find("|", pos, inner_end)
            if bar == -1:
                raw_spans.append((pos, inner_end))
                break
            raw_spans.append((pos, bar))
            pos = bar + 1
    elif delimiter == "tab":
        pos = 0
        while True:
            tb = line.find("\t", pos)
            if tb == -1:
                raw_spans.append((pos, len(line)))
                break
            raw_spans.append((pos, tb))
            pos = tb + 1
    else:
        pos = 0
        for m in _MULTI_SPACE_SPLIT_RE.finditer(line):
            raw_spans.append((pos, m.start()))
            pos = m.end()
        raw_spans.append((pos, len(line)))

    cells: list[tuple[int, str, int, int]] = []
    for raw_col_idx, (st, en) in enumerate(raw_spans):
        seg = line[st:en]
        ltrim = len(seg) - len(seg.lstrip(" \t"))
        rtrim = len(seg) - len(seg.rstrip(" \t"))
        c_st = st + ltrim
        c_en = en - rtrim
        if c_en > c_st:
            cells.append((raw_col_idx, line[c_st:c_en], line_start + c_st, line_start + c_en))
    return cells


def _is_header_row(cells: list[tuple[int, str, int, int]]) -> bool:
    """Return True if a row looks like a lab-table column header."""
    if len(cells) < 2:
        return False
    header_hits = 0
    date_hits = 0
    has_ref_header = False
    for _, text, _, _ in cells:
        if _REF_HEADER_RE.search(text) is not None:
            header_hits += 1
            has_ref_header = True
        elif _GENERIC_HEADER_RE.search(text) is not None:
            header_hits += 1
        elif _HEADER_DATE_TOKEN_RE.match(text) is not None:
            date_hits += 1
    if has_ref_header and (header_hits >= 2 or date_hits >= 1):
        return True
    if header_hits >= 2:
        return True
    if header_hits >= 1 and date_hits >= 2:
        return True
    return False


def _classify_raw_line(line: str, line_index: int, line_start: int) -> _RawCandidateLine | None:
    """Classify a single line as a pipe, tab, or multi-space tabular candidate."""
    if not line.strip():
        return None
    line_end = line_start + len(line)

    if "|" in line:
        if _MD_SEP_LINE_RE.match(line) is not None:
            return _RawCandidateLine(
                line_index=line_index,
                start_offset=line_start,
                end_offset=line_end,
                delimiter="pipe",
                cells=[],
                is_md_separator=True,
            )
        cells = _split_delimited_cells(line, line_start, "pipe")
        if len(cells) >= 3 or (line.count("|") >= 2 and len(cells) >= 2):
            return _RawCandidateLine(
                line_index=line_index,
                start_offset=line_start,
                end_offset=line_end,
                delimiter="pipe",
                cells=cells,
            )
        return None

    if "\t" in line:
        cells = _split_delimited_cells(line, line_start, "tab")
        if len(cells) >= 3:
            return _RawCandidateLine(
                line_index=line_index,
                start_offset=line_start,
                end_offset=line_end,
                delimiter="tab",
                cells=cells,
            )
        return None

    if "  " in line.strip():
        cells = _split_delimited_cells(line, line_start, "spaces")
        # Require >= 3 compact cells; multi-space blocks still require >= 2 consecutive rows below.
        if len(cells) >= 3 and max(len(c[1]) for c in cells) <= 48:
            return _RawCandidateLine(
                line_index=line_index,
                start_offset=line_start,
                end_offset=line_end,
                delimiter="spaces",
                cells=cells,
            )
    return None


def parse_tabular_lab_sheet(text: str) -> TabularLabInfo:
    """Detect structured EHR/MIS tabular lab rows and reference-range cell spans."""
    if not text:
        return TabularLabInfo()
    # Fast-path exit for notes containing none of the three tabular delimiters
    if "|" not in text and "\t" not in text and "  " not in text:
        return TabularLabInfo()

    # Split into contiguous blocks of same-delimiter candidate lines
    blocks: list[list[_RawCandidateLine]] = []
    current_block: list[_RawCandidateLine] = []
    offset = 0
    for line_idx, raw_line in enumerate(text.splitlines(keepends=True)):
        line_no_nl = raw_line.rstrip("\r\n")
        cand = _classify_raw_line(line_no_nl, line_idx, offset)
        offset += len(raw_line)

        if cand is None:
            if current_block:
                blocks.append(current_block)
                current_block = []
            continue

        if current_block and current_block[-1].delimiter != cand.delimiter:
            blocks.append(current_block)
            current_block = [cand]
        else:
            current_block.append(cand)

    if current_block:
        blocks.append(current_block)

    rows: list[TabularRow] = []
    ref_spans: list[tuple[int, int]] = []

    for block in blocks:
        data_or_hdr = [ln for ln in block if not ln.is_md_separator]
        if not data_or_hdr:
            continue
        delimiter = data_or_hdr[0].delimiter

        # Multi-space tables MUST have >= 2 consecutive lines with compatible column count
        # (prevents single prose lines like "BP 120/80 mmHg  HR 110 bpm  RR 24" from matching).
        if delimiter == "spaces":
            if len(data_or_hdr) < 2:
                continue
            col_counts = [len(ln.cells) for ln in data_or_hdr]
            has_hdr = _is_header_row(data_or_hdr[0].cells)
            if not has_hdr and (max(col_counts) - min(col_counts) > 1 or min(col_counts) < 3):
                continue

        # Identify explicit reference-range column indices strictly from table header row.
        # Column 0 is always the parameter name and MUST NEVER be marked as a reference column
        # (e.g. "Интервал QT | Значение | Ед.").
        ref_col_indices: set[int] = set()
        first_is_header = _is_header_row(data_or_hdr[0].cells)
        if first_is_header:
            for col_idx, c_text, _, _ in data_or_hdr[0].cells:
                if col_idx > 0 and _REF_HEADER_RE.search(c_text) is not None:
                    ref_col_indices.add(col_idx)

        for idx_in_block, raw_row in enumerate(data_or_hdr):
            is_hdr = idx_in_block == 0 and first_is_header
            built_cells: list[TabularCell] = []
            for col_idx, c_text, c_st, c_en in raw_row.cells:
                is_ref = False
                if not is_hdr:
                    # Condition (a): explicit reference column header in this table (col_idx > 0)
                    # Condition (b): explicit range/inequality syntax inside the cell (col_idx > 0)
                    # Bare single numbers without a reference header are NEVER masked!
                    if col_idx > 0 and (
                        col_idx in ref_col_indices or _REF_CELL_VALUE_RE.match(c_text) is not None
                    ):
                        is_ref = True
                        ref_spans.append((c_st, c_en))
                built_cells.append(
                    TabularCell(
                        col_index=col_idx,
                        text=c_text,
                        start_offset=c_st,
                        end_offset=c_en,
                        is_reference=is_ref,
                    )
                )
            rows.append(
                TabularRow(
                    row_index=raw_row.line_index,
                    start_offset=raw_row.start_offset,
                    end_offset=raw_row.end_offset,
                    delimiter=raw_row.delimiter,
                    cells=tuple(built_cells),
                    is_header=is_hdr,
                )
            )

    return TabularLabInfo(rows=tuple(rows), reference_spans=tuple(ref_spans))


__all__ = [
    "TabularCell",
    "TabularDelimiter",
    "TabularLabInfo",
    "TabularRow",
    "parse_tabular_lab_sheet",
]
