"""Table detection with PyMuPDF's `Page.find_tables()` (no extra dependency).

Structure (header, rows, merged cells, bbox) is kept as detected. When a
"Table N" caption exists but no table structure could be detected (borderless
or image tables), a caption-only record with `structure_preserved=False` and
an explicit issue is produced instead of pretending the text is a table.
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional

from .extractor import CAPTION_RE
from .schemas import Provenance, Table, TableQuality, TextBlock

logger = logging.getLogger(__name__)
TABLE_CAPTION_RE = re.compile(r"^\s*(table|tab\.)\s*([0-9]+[a-z]?|[IVXL]+)\s*[:.\-–]?", re.IGNORECASE)


def _clean_cell(v) -> Optional[str]:
    if v is None:
        return None
    return re.sub(r"\s+", " ", str(v)).strip()


def _quality(header: List[str], rows: List[List[Optional[str]]], n_cols: int, header_detected: bool,
             merged: int) -> TableQuality:
    issues = []
    cells = [c for r in rows for c in r]
    total = len(cells) or 1
    empty = sum(1 for c in cells if c is None or c == "")
    empty_ratio = empty / total
    score = 1.0
    if len(rows) < 1 or n_cols < 2:
        score -= 0.4; issues.append("fewer than 2 columns or no body rows")
    if not header_detected:
        score -= 0.2; issues.append("no header row detected")
    if empty_ratio > 0.3:
        issues.append(f"{empty_ratio:.0%} of cells are empty")
    score -= 0.5 * empty_ratio
    if merged:
        issues.append(f"{merged} merged/spanned cell(s); values kept in the first cell of each span")
    widths = {len(r) for r in rows}
    if len(widths) > 1:
        score -= 0.2; issues.append("inconsistent row widths")
    basis = "1.0 - 0.4*(<2 cols or no rows) - 0.2*(no header) - 0.5*empty_cell_ratio - 0.2*(ragged rows)"
    return TableQuality(score=round(max(0.0, min(1.0, score)), 2), basis=basis, issues=issues)


class TableExtractor:
    def extract_page(self, page, page_number: int, captions: List[TextBlock], source_file: str,
                     start_index: int = 0) -> List[Table]:
        tables: List[Table] = []
        try:
            found = page.find_tables()
            detected = list(found.tables)
        except Exception as e:
            logger.info("table detection failed on page %s: %s", page_number, e)
            detected = []
        used_captions = set()
        cap_blocks = [c for c in captions if TABLE_CAPTION_RE.match(c.text)]
        for t in detected:
            try:
                data = t.extract() or []
            except Exception as e:
                logger.info("table extraction failed on page %s: %s", page_number, e)
                continue
            if not data:
                continue
            n_cols = max(len(r) for r in data)
            header_names: List[str] = []
            header_detected = False
            external = False
            try:
                hdr = t.header
                external = bool(hdr.external)
                names = [_clean_cell(n) or "" for n in (hdr.names or [])]
                header_detected = any(names) and not all(re.fullmatch(r"Col\d+", n or "") for n in names)
                header_names = names if header_detected else []
            except Exception:
                pass
            body = data if external or not header_detected else data[1:]
            rows = [[_clean_cell(c) for c in r] + [None] * (n_cols - len(r)) for r in body]
            merged = [[ri, ci] for ri, r in enumerate(body) for ci, c in enumerate(r) if c is None]
            if len(rows) == 0 and not header_names:
                continue
            bbox = [round(v, 2) for v in t.bbox]
            caption, number = self._caption_for(bbox, cap_blocks, used_captions)
            idx = start_index + len(tables) + 1
            tables.append(Table(
                id=f"tab-p{page_number}-{idx}", page=page_number, bbox=bbox, caption=caption, number=number,
                header=header_names, rows=rows, n_rows=len(rows), n_cols=n_cols, merged_cells=merged,
                structure_preserved=True, quality=_quality(header_names, rows, n_cols, header_detected, len(merged)),
                provenance=Provenance(source_file=source_file, page=page_number, bbox=bbox,
                                      method="pymupdf.find_tables", confidence=None),
            ))
        # captions with no detected structure -> honest caption-only records
        for c in cap_blocks:
            if c.id in used_captions:
                continue
            m = TABLE_CAPTION_RE.match(c.text)
            idx = start_index + len(tables) + 1
            tables.append(Table(
                id=f"tab-p{page_number}-{idx}", page=page_number, bbox=None, caption=c.text, number=m.group(2),
                structure_preserved=False,
                quality=TableQuality(score=0.0, basis="no structure detected",
                                     issues=["caption found but no table structure detected "
                                             "(borderless or image table); cells were NOT extracted"]),
                provenance=Provenance(source_file=source_file, page=page_number, bbox=c.bbox,
                                      method="caption_only", confidence=None),
            ))
        return tables

    @staticmethod
    def _caption_for(bbox, caps: List[TextBlock], used: set):
        best, best_d = None, 1e9
        for c in caps:
            if c.id in used:
                continue
            if c.bbox[3] <= bbox[1] + 3:        # caption above the table (typical)
                d = bbox[1] - c.bbox[3]
            elif c.bbox[1] >= bbox[3] - 3:      # caption below
                d = c.bbox[1] - bbox[3] + 10    # slight preference for "above"
            else:
                continue
            if d < best_d and d < 80:
                best, best_d = c, d
        if best is None:
            return None, None
        used.add(best.id)
        return best.text, TABLE_CAPTION_RE.match(best.text).group(2)


# ------------------------------------------------------------- exporters
def table_to_rows(t: Table) -> List[List[str]]:
    out = []
    if t.header:
        out.append([h or "" for h in t.header])
    out.extend([[c if c is not None else "" for c in r] for r in t.rows])
    return out


def table_to_csv(t: Table) -> str:
    import csv
    import io
    buf = io.StringIO()
    csv.writer(buf).writerows(table_to_rows(t))
    return buf.getvalue()


def table_to_markdown(t: Table) -> str:
    if not t.structure_preserved:
        return f"> {t.caption or 'Table'} — structure not extracted"
    rows = table_to_rows(t)
    if not rows:
        return ""
    esc = lambda s: (s or "").replace("|", "\\|").replace("\n", " ")
    header = rows[0] if t.header else [f"col{i + 1}" for i in range(t.n_cols)]
    body = rows[1:] if t.header else rows
    lines = ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in body]
    md = "\n".join(lines)
    return (f"**{t.caption}**\n\n" + md) if t.caption else md
