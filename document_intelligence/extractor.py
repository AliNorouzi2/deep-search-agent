"""Layout-aware text extraction.

RawPage -> TextBlocks with roles, columns and reading order, then
document-level header/footer detection and paragraph reconstruction.
Text keeps its page and bounding box all the way through.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from .parser import RawBlock, RawLine, RawPage
from .schemas import Page, Paragraph, TextBlock

# "Figure 2: ..." / "TABLE IV. ..." / "Fig. 3 -" ; NOT "Table 1 shows ..." (a sentence)
CAPTION_RE = re.compile(r"^\s*(fig\.?|figure|table|tab\.)\s*([0-9]+[a-z]?|[IVXL]+)\s*([:.|\-–—]|$)", re.IGNORECASE)
# looser form, accepted only for text set smaller than the body font (e.g. "Figure 3 Overview of ...")
CAPTION_LOOSE_RE = re.compile(r"^\s*(fig\.?|figure|table)\s*([0-9]+[a-z]?)\s+[A-Z]", re.IGNORECASE)
PAGE_NUMBER_RE = re.compile(r"^\s*(page\s*)?[0-9ivxlc]{1,4}(\s*(of|/)\s*[0-9]{1,4})?\s*$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?:;\"”’)\]]\s*$")
_WS = re.compile(r"[ \t\u00a0]+")

BAND = 0.075          # top/bottom fraction of the page treated as header/footer band
FULL_WIDTH = 0.55     # blocks wider than this fraction of the page span both columns


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")              # soft hyphens
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\ufb00", "ff")
    text = text.replace("\ufb03", "ffi").replace("\ufb04", "ffl")
    text = _WS.sub(" ", text)
    return text.strip()


def join_lines(lines: List[str]) -> str:
    """Join PDF lines into running text, repairing end-of-line hyphenation."""
    out = ""
    for ln in lines:
        ln = clean_text(ln)
        if not ln:
            continue
        if not out:
            out = ln
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[:1].islower():
            out = out[:-1] + ln                     # "hyphen-\nation" -> "hyphenation"
        else:
            out += " " + ln
    return out


def _style(line: RawLine) -> Tuple[float, bool]:
    return (round(line.size or 0, 1), line.bold)


def split_block_by_style(block: RawBlock) -> List[List[RawLine]]:
    """Split a PyMuPDF block where the typography changes, so a heading
    merged with the paragraph after it becomes its own block."""
    groups: List[List[RawLine]] = []
    for ln in block.lines:
        if groups:
            prev = groups[-1][-1]
            ps, pb = _style(prev)
            s, b = _style(ln)
            if abs(ps - s) <= 0.6 and pb == b:
                groups[-1].append(ln)
                continue
        groups.append([ln])
    return groups


def _bbox(lines: List[RawLine]) -> List[float]:
    return [round(min(l.bbox[0] for l in lines), 2), round(min(l.bbox[1] for l in lines), 2),
            round(max(l.bbox[2] for l in lines), 2), round(max(l.bbox[3] for l in lines), 2)]


LineInfo = Dict[str, List[Tuple[float, str]]]   # block id -> [(x0, line text)] (in memory only)


def build_page_blocks(raw: RawPage, line_info: Optional[LineInfo] = None) -> List[TextBlock]:
    """Blocks for one page with column assignment and reading order.
    `line_info`, when given, receives each block's lines with their x position
    (used for author lines and hanging-indent reference lists)."""
    blocks: List[TextBlock] = []
    lines_of: Dict[int, List[Tuple[float, str]]] = {}
    for rb in raw.blocks:
        for group in split_block_by_style(rb):
            text = join_lines([l.text for l in group])
            if not text:
                continue
            sizes = Counter()
            for l in group:
                sizes[(l.size, l.font, l.bold)] += len(l.text)
            (size, font, bold), _ = sizes.most_common(1)[0]
            role = "body"
            if not all(l.horizontal for l in group):
                role = "other"                      # rotated margin text (e.g. arXiv stamp)
            elif CAPTION_RE.match(text):
                role = "caption"
            blk = TextBlock(id="", page=raw.number, bbox=_bbox(group), text=text, role=role,
                            font_size=size, font_name=font, bold=bold)
            lines_of[id(blk)] = [(l.bbox[0], clean_text(l.text)) for l in group]
            blocks.append(blk)
    assign_columns_and_order(blocks, raw.width, raw.height)
    for i, b in enumerate(blocks):
        b.id = f"p{raw.number}-b{i + 1}"
        if line_info is not None:
            line_info[b.id] = lines_of.get(id(b), [])
    return blocks


def assign_columns_and_order(blocks: List[TextBlock], width: float, height: float) -> int:
    """Detect a two-column layout and order blocks: full-width regions top to
    bottom, and inside each region the left column before the right one.
    Returns the number of columns detected (1 or 2)."""
    if not blocks or width <= 0:
        return 1
    content = [b for b in blocks if b.role != "other"]
    mid = width / 2

    tol = 0.02 * width

    def is_narrow(b):
        # a column block is narrow AND stays on one side of the page middle;
        # centred blocks crossing the middle (title, authors) span both columns
        return ((b.bbox[2] - b.bbox[0]) < FULL_WIDTH * width
                and (b.bbox[2] <= mid + tol or b.bbox[0] >= mid - tol))

    left = [b for b in content if is_narrow(b) and b.bbox[2] <= mid + tol]
    right = [b for b in content if is_narrow(b) and b.bbox[0] >= mid - tol]
    lh = sum(b.bbox[3] - b.bbox[1] for b in left)
    rh = sum(b.bbox[3] - b.bbox[1] for b in right)
    two_col = bool(left and right and lh > 0.12 * height and rh > 0.12 * height)

    if not two_col:
        for b in blocks:
            b.column = 0 if b.role != "other" else None
        ordered = sorted(blocks, key=lambda b: (b.role == "other", round(b.bbox[1], 0), b.bbox[0]))
    else:
        ordered, pend_l, pend_r = [], [], []

        def flush():
            ordered.extend(sorted(pend_l, key=lambda b: b.bbox[1]))
            ordered.extend(sorted(pend_r, key=lambda b: b.bbox[1]))
            pend_l.clear(); pend_r.clear()

        for b in sorted(content, key=lambda b: (b.bbox[1], b.bbox[0])):
            if not is_narrow(b):
                b.column = 0
                flush()
                ordered.append(b)
            elif (b.bbox[0] + b.bbox[2]) / 2 < mid:
                b.column = 1; pend_l.append(b)
            else:
                b.column = 2; pend_r.append(b)
        flush()
        others = [b for b in blocks if b.role == "other"]
        ordered.extend(others)
    blocks[:] = ordered
    for i, b in enumerate(blocks):
        b.reading_order = i
    return 2 if two_col else 1


def _norm_repeat(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower()).strip()


def mark_headers_footers(pages: List[Page], blocks_by_page: Dict[int, List[TextBlock]]) -> int:
    """Mark running headers/footers and page numbers. A text in the top or
    bottom band repeated (digits ignored) on >= 50% of text pages (min 2)
    is a header/footer. Returns how many blocks were marked."""
    dims = {p.number: (p.width, p.height) for p in pages}
    counts: Counter = Counter()
    text_pages = 0
    for num, blocks in blocks_by_page.items():
        if not blocks:
            continue
        text_pages += 1
        seen = set()
        for b in blocks:
            w, h = dims[num]
            if b.bbox[3] <= BAND * h * 1.4 or b.bbox[1] >= (1 - BAND) * h:
                seen.add(_norm_repeat(b.text))
        counts.update(seen)
    threshold = max(2, int(0.5 * text_pages + 0.5))
    repeated = {t for t, c in counts.items() if c >= threshold and t}
    marked = 0
    for num, blocks in blocks_by_page.items():
        w, h = dims[num]
        for b in blocks:
            top = b.bbox[3] <= BAND * h * 1.4
            bottom = b.bbox[1] >= (1 - BAND) * h
            if not (top or bottom):
                continue
            if PAGE_NUMBER_RE.match(b.text):
                b.role = "page_number"; marked += 1
            elif _norm_repeat(b.text) in repeated:
                b.role = "header" if top else "footer"; marked += 1
    return marked


CONTENT_ROLES = ("body", "heading", "caption", "title", "table")


def page_text(blocks: List[TextBlock]) -> str:
    return "\n\n".join(b.text for b in blocks if b.role in CONTENT_ROLES)


def build_paragraphs(blocks: List[TextBlock]) -> List[Paragraph]:
    """Paragraphs from body blocks in reading order. A block continues the
    previous paragraph (across columns/pages) when the previous one does not
    end a sentence and this one starts in lower case."""
    paragraphs: List[Paragraph] = []
    last_body: Optional[Paragraph] = None
    for b in blocks:
        if b.role in ("heading", "title"):
            last_body = None
            continue
        if b.role != "body":
            continue
        if (last_body is not None and not _SENTENCE_END.search(last_body.text)
                and b.text[:1].islower() and last_body.source == b.source):
            if last_body.text.endswith("-") and last_body.text[-2:-1].isalpha():
                last_body.text = last_body.text[:-1] + b.text
            else:
                last_body.text += " " + b.text
            last_body.block_ids.append(b.id)
            if b.page not in last_body.pages:
                last_body.pages.append(b.page)
            continue
        para = Paragraph(id=f"para-{len(paragraphs) + 1}", text=b.text, pages=[b.page],
                         block_ids=[b.id], source=b.source)
        paragraphs.append(para)
        last_body = para
    return paragraphs


def promote_loose_captions(blocks: List[TextBlock]) -> int:
    """Captions without punctuation ("Figure 3 Overview ...") are accepted when
    set in a smaller font than the body text."""
    size = body_font_size(blocks)
    n = 0
    if not size:
        return 0
    for b in blocks:
        if b.role == "body" and b.font_size and b.font_size < size - 0.4 and CAPTION_LOOSE_RE.match(b.text):
            b.role = "caption"; n += 1
    return n


def mark_figure_text(blocks: List[TextBlock], figure_bboxes: List[List[float]], max_words: int = 15) -> int:
    """Short labels drawn inside a figure (axis labels, boxes in a diagram)
    are figure text, not prose. Long blocks are left alone on purpose."""
    n = 0
    for b in blocks:
        if b.role != "body" or len(b.text.split()) > max_words:
            continue
        cx, cy = (b.bbox[0] + b.bbox[2]) / 2, (b.bbox[1] + b.bbox[3]) / 2
        if any(f[0] <= cx <= f[2] and f[1] <= cy <= f[3] for f in figure_bboxes):
            b.role = "figure"; n += 1
    return n


def mark_table_blocks(blocks: List[TextBlock], table_bboxes: List[List[float]]) -> int:
    """Text inside a detected table belongs to the table, not to paragraphs."""
    n = 0
    for b in blocks:
        if b.role not in ("body", "heading"):
            continue
        cx, cy = (b.bbox[0] + b.bbox[2]) / 2, (b.bbox[1] + b.bbox[3]) / 2
        for t in table_bboxes:
            if t[0] - 2 <= cx <= t[2] + 2 and t[1] - 2 <= cy <= t[3] + 2:
                b.role = "table"; n += 1
                break
    return n


def body_font_size(blocks: List[TextBlock]) -> Optional[float]:
    """Character-weighted most common font size of body text."""
    weights: Counter = Counter()
    for b in blocks:
        if b.role == "body" and b.font_size:
            weights[round(b.font_size, 1)] += len(b.text)
    if not weights:
        return None
    return weights.most_common(1)[0][0]


def duplicate_ratio(paragraphs: List[Paragraph]) -> Tuple[float, int]:
    texts = [re.sub(r"\s+", " ", p.text.lower()).strip() for p in paragraphs if len(p.text) > 40]
    if not texts:
        return 0.0, 0
    c = Counter(texts)
    dups = sum(n - 1 for n in c.values() if n > 1)
    return dups / len(texts), dups
