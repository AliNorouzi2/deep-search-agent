"""Deterministic PDF fixtures generated with PyMuPDF (no binary files in git)."""
from __future__ import annotations

import pymupdf

W, H = 612, 792
M = 54                      # margin
COL_W = (W - 2 * M - 18) / 2
LEFT, RIGHT = M, M + COL_W + 18

LOREM = ("The proposed agent decomposes a research question into sub-goals and retrieves "
         "papers for each of them. We evaluate the system on three benchmarks and report "
         "consistent improvements over strong baselines while keeping inference cheap. ")


def _header_footer(page, n):
    page.insert_text((M, 30), "Preprint. Under review at ICML 2024.", fontsize=8, fontname="helv")
    page.insert_text((W / 2 - 4, H - 24), str(n), fontsize=9, fontname="helv")


def _box(page, rect, text, size=10, font="helv", align=0):
    x0, y0, x1, y1 = rect
    for _ in range(20):
        rc = page.insert_textbox(pymupdf.Rect(x0, y0, x1, y1), text, fontsize=size, fontname=font, align=align)
        if rc >= 0:
            return y1 - rc  # y where text ended
        y1 += -rc + 2       # nothing was written: grow the box and retry
    raise AssertionError(f"cannot fit fixture text: {text[:40]}")


def _image_pixmap(w=240, h=140):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h), False)
    pix.clear_with(255)
    pix.set_rect(pymupdf.IRect(20, 20, w // 2, h - 20), (30, 90, 200))
    pix.set_rect(pymupdf.IRect(w // 2 + 10, 40, w - 20, h - 40), (220, 60, 40))
    return pix


def make_paper(path: str, with_metadata: bool = True) -> str:
    doc = pymupdf.open()
    # ---------------------------------------------------------------- page 1
    p = doc.new_page(width=W, height=H)
    _header_footer(p, 1)
    _box(p, (M, 60, W - M, 110), "Hierarchical Planning Agents for\nScientific Literature Search", 20, "hebo", 1)
    _box(p, (M, 115, W - M, 135), "Alice Nguyen, Bob Martinez and Chen Wei", 11, "helv", 1)
    _box(p, (M, 136, W - M, 166), "Department of Computer Science, University of Tehran\nalice@ut.ac.ir", 9, "helv", 1)
    _box(p, (M, 170, W - M, 186), "DOI: 10.1234/JAIR.2024.5678.", 9, "helv", 1)
    _box(p, (M, 195, W - M, 210), "Abstract", 11, "hebo", 1)
    _box(p, (M + 30, 212, W - M - 30, 280),
         "We present a hierarchical agent that plans literature searches. It improves recall by "
         "18% on three benchmarks. Our analysis shows planning reduces redundant queries.", 9.5)
    _box(p, (M + 30, 282, W - M - 30, 296), "Keywords: LLM agents, literature search, planning", 9)
    # two-column body
    _box(p, (LEFT, 310, LEFT + COL_W, 326), "1 Introduction", 12, "hebo")
    _box(p, (LEFT, 330, LEFT + COL_W, 520),
         "Large language model agents can search the literature [1]. Prior systems use flat "
         "retrieval [2, 3] and struggle with broad questions (Smith et al., 2023). " + LOREM, 10)
    _box(p, (LEFT, 525, LEFT + COL_W, 700), "LEFTCOLUMN-END. " + LOREM, 10)
    _box(p, (RIGHT, 310, RIGHT + COL_W, 520),
         "RIGHTCOLUMN-START. Garcia and Lee (2022) studied query planning. Missing work [9] "
         "is cited too. " + LOREM, 10)
    _box(p, (RIGHT, 525, RIGHT + COL_W, 560), "1.1 Contributions", 11, "hebo")
    _box(p, (RIGHT, 562, RIGHT + COL_W, 700), "We contribute a planner and an evaluation protocol. " + LOREM, 10)
    # ---------------------------------------------------------------- page 2
    p = doc.new_page(width=W, height=H)
    _header_footer(p, 2)
    _box(p, (M, 60, W - M, 76), "2 Methodology", 12, "hebo")
    _box(p, (M, 80, W - M, 140), "Our method has two stages: planning and retrieval. " + LOREM, 10)
    _box(p, (M, 145, W - M, 161), "2.1 Experimental Setup", 11, "hebo")
    _box(p, (M, 165, W - M, 205), "We run all experiments on a single GPU with 4 GB of memory.", 10)
    # table with ruling lines
    _box(p, (M, 212, W - M, 226), "Table 1: Recall on three benchmarks.", 9)
    cols = [M, M + 170, M + 300, M + 430]
    rows_y = [232, 252, 272, 292]
    data = [["Method", "Recall", "Queries"], ["Flat RAG", "0.61", "12"], ["Ours", "0.79", "7"]]
    for y in rows_y:
        p.draw_line((cols[0], y), (cols[-1], y))
    for x in cols:
        p.draw_line((x, rows_y[0]), (x, rows_y[-1]))
    for r, row in enumerate(data):
        for c, cell in enumerate(row):
            p.insert_text((cols[c] + 6, rows_y[r] + 14), cell, fontsize=9, fontname="hebo" if r == 0 else "helv")
    # raster figure
    p.insert_image(pymupdf.Rect(M + 100, 320, M + 340, 460), pixmap=_image_pixmap())
    _box(p, (M, 466, W - M, 482), "Figure 1: Architecture of the hierarchical planner.", 9)
    # vector chart with caption, no raster image
    for i, hgt in enumerate([40, 70, 55, 90]):
        x = M + 120 + i * 40
        p.draw_rect(pymupdf.Rect(x, 640 - hgt, x + 25, 640), color=(0, 0, 0), fill=(0.3, 0.5, 0.8))
    p.draw_line((M + 110, 640), (M + 300, 640))
    p.draw_line((M + 110, 540), (M + 110, 640))
    _box(p, (M, 648, W - M, 664), "Figure 2: Queries per question.", 9)
    # ---------------------------------------------------------------- page 3
    p = doc.new_page(width=W, height=H)
    _header_footer(p, 3)
    _box(p, (M, 60, W - M, 76), "3 Results", 12, "hebo")
    _box(p, (M, 80, W - M, 130), "Table 1 shows our planner improves recall [1].", 10)
    _box(p, (M, 136, W - M, 152), "4 Conclusion", 12, "hebo")
    _box(p, (M, 156, W - M, 196), "Hierarchical planning helps literature agents.", 10)
    _box(p, (M, 204, W - M, 220), "References", 12, "hebo")
    refs = [
        "[1] A. Smith, B. Jones, and C. Lee. Agents that read papers. In Proceedings of NeurIPS, 2023. doi:10.5555/neurips.2023.001",
        "[2] D. Kim and E. Park. \"Flat retrieval for QA,\" Journal of AI Research, vol. 12, pp. 1-20, 2021.",
        "[3] F. Brown. Query planning with transformers. arXiv:2101.01234, 2021.",
        "[4] J. Smith, K. Doe. Literature agents at scale. https://example.org/paper.pdf, 2023.",
    ]
    y = 226
    for ref in refs:
        y = _box(p, (M, y, W - M, y + 40), ref, 9) + 6
    if with_metadata:
        doc.set_metadata({"title": "Hierarchical Planning Agents for Scientific Literature Search",
                          "author": "Alice Nguyen; Bob Martinez; Chen Wei", "creationDate": "D:20240115000000"})
    else:
        doc.set_metadata({})
    doc.save(path)
    doc.close()
    return path


def make_text_page_pixmap(text: str, dpi: int = 200) -> pymupdf.Pixmap:
    tmp = pymupdf.open()
    pg = tmp.new_page(width=W, height=H)
    pg.insert_textbox(pymupdf.Rect(M, M, W - M, H - M), text, fontsize=14, fontname="helv")
    pix = pg.get_pixmap(dpi=dpi)
    tmp.close()
    return pix


def make_scanned(path: str, text: str = "Scanned Page\n\nThe quick brown fox jumps over the lazy dog.") -> str:
    doc = pymupdf.open()
    pg = doc.new_page(width=W, height=H)
    pg.insert_image(pg.rect, pixmap=make_text_page_pixmap(text))
    doc.save(path)
    return path


def make_mixed(path: str) -> str:
    doc = pymupdf.open()
    p1 = doc.new_page(width=W, height=H)
    p1.insert_textbox(pymupdf.Rect(M, M, W - M, 300), "1 Introduction\nThis native page has real text. " + LOREM, fontsize=11)
    p2 = doc.new_page(width=W, height=H)
    p2.insert_image(p2.rect, pixmap=make_text_page_pixmap("2 Results\n\nThe scanned results page reports recall of seventy nine percent."))
    p3 = doc.new_page(width=W, height=H)
    p3.insert_textbox(pymupdf.Rect(M, M, W - M, 300), "3 Conclusion\nNative text again on page three. " + LOREM, fontsize=11)
    doc.save(path)
    return path


def make_blank(path: str) -> str:
    doc = pymupdf.open()
    doc.new_page(width=W, height=H)
    doc.save(path)
    return path


def make_noise_image_pdf(path: str) -> str:
    """An image-only page with no readable text -> OCR yields nothing useful."""
    doc = pymupdf.open()
    pg = doc.new_page(width=W, height=H)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 400), False)
    pix.clear_with(255)
    for i in range(0, 400, 20):
        pix.set_rect(pymupdf.IRect(i, 0, i + 8, 400), (120, 120, 120))
    pg.insert_image(pymupdf.Rect(100, 100, 500, 500), pixmap=pix)
    doc.save(path)
    return path


def make_corrupted(path: str, source: str) -> str:
    data = open(source, "rb").read()
    open(path, "wb").write(data[: len(data) // 2])   # truncated file
    return path


def make_garbage(path: str) -> str:
    open(path, "wb").write(b"this is not a pdf at all")
    return path


def make_many_pages(path: str, n: int = 12) -> str:
    doc = pymupdf.open()
    for i in range(1, n + 1):
        pg = doc.new_page(width=W, height=H)
        _header_footer(pg, i)
        pg.insert_textbox(pymupdf.Rect(M, 60, W - M, 400), f"Body text of page {i}. " + LOREM, fontsize=10)
    doc.save(path)
    return path
