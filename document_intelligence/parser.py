"""Low-level PDF access (PyMuPDF). Opens documents defensively and yields
pages lazily so large files are processed page by page."""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)


class DocumentOpenError(Exception):
    """The file could not be opened as a PDF at all."""


def _pymupdf():
    try:
        import pymupdf  # PyMuPDF >= 1.24
        try:
            pymupdf.TOOLS.mupdf_display_errors(False)   # keep MuPDF noise out of stderr
            pymupdf.TOOLS.mupdf_display_warnings(False)
        except Exception:
            pass
        return pymupdf
    except ImportError:  # pragma: no cover - very old installs
        import fitz as pymupdf
        return pymupdf


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(chunk), b""):
            h.update(part)
    return h.hexdigest()


@dataclass
class RawLine:
    text: str
    bbox: List[float]
    font: Optional[str]
    size: Optional[float]
    bold: bool
    horizontal: bool


@dataclass
class RawBlock:
    bbox: List[float]
    lines: List[RawLine]


@dataclass
class RawImage:
    xref: int
    bbox: Optional[List[float]]
    width: int
    height: int


@dataclass
class RawPage:
    number: int                      # 1-based
    width: float
    height: float
    label: Optional[str]
    blocks: List[RawBlock] = field(default_factory=list)
    images: List[RawImage] = field(default_factory=list)
    drawing_count: int = 0
    error: Optional[str] = None


class PDFParser:
    def __init__(self, path: str):
        self.path = path
        self.pymupdf = _pymupdf()
        self.doc = None

    # ---------------------------------------------------------------- open
    def open(self):
        if not os.path.exists(self.path):
            raise DocumentOpenError(f"file not found: {self.path}")
        if os.path.getsize(self.path) == 0:
            raise DocumentOpenError("file is empty (0 bytes)")
        try:
            doc = self.pymupdf.open(self.path)
        except Exception as e:
            raise DocumentOpenError(f"cannot open as PDF: {type(e).__name__}: {e}") from e
        if not doc.is_pdf:
            doc.close()
            raise DocumentOpenError("file is not a PDF")
        if doc.needs_pass and not doc.authenticate(""):
            doc.close()
            raise DocumentOpenError("PDF is password protected")
        self.doc = doc
        return doc

    def close(self):
        if self.doc is not None:
            try:
                self.doc.close()
            except Exception:
                pass
            self.doc = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------- access
    @property
    def page_count(self) -> int:
        return self.doc.page_count if self.doc is not None else 0

    @property
    def is_repaired(self) -> bool:
        try:
            return bool(self.doc.is_repaired)
        except Exception:
            return False

    def metadata(self) -> Dict[str, str]:
        try:
            return {k: v for k, v in (self.doc.metadata or {}).items() if v}
        except Exception:
            return {}

    def page(self, index: int):
        return self.doc[index]

    def iter_pages(self, max_pages: Optional[int] = None) -> Iterator[RawPage]:
        n = self.page_count if max_pages is None else min(self.page_count, max_pages)
        for i in range(n):
            yield self.read_page(i)

    def read_page(self, index: int) -> RawPage:
        try:
            page = self.doc[index]
        except Exception as e:
            return RawPage(number=index + 1, width=0, height=0, label=None, error=f"{type(e).__name__}: {e}")
        try:
            rect = page.rect
            label = None
            try:
                label = page.get_label() or None
            except Exception:
                pass
            raw = RawPage(number=index + 1, width=float(rect.width), height=float(rect.height), label=label)
        except Exception as e:
            return RawPage(number=index + 1, width=0, height=0, label=None, error=f"{type(e).__name__}: {e}")
        try:
            data = page.get_text("dict", sort=False)
            for b in data.get("blocks", []):
                if b.get("type") != 0:
                    continue
                lines = []
                for ln in b.get("lines", []):
                    spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
                    if not spans:
                        continue
                    text = "".join(s["text"] for s in ln["spans"]).strip()
                    main = max(spans, key=lambda s: len(s["text"].strip()))
                    d = ln.get("dir", (1, 0))
                    lines.append(RawLine(
                        text=text, bbox=[round(v, 2) for v in ln["bbox"]], font=main.get("font"),
                        size=round(float(main.get("size", 0)), 2),
                        bold=bool(main.get("flags", 0) & 16) or "bold" in (main.get("font") or "").lower(),
                        horizontal=abs(d[0]) > 0.99,
                    ))
                if lines:
                    raw.blocks.append(RawBlock(bbox=[round(v, 2) for v in b["bbox"]], lines=lines))
        except Exception as e:
            raw.error = f"text extraction failed: {type(e).__name__}: {e}"
        try:
            for img in page.get_images(full=True):
                xref, w, h = img[0], img[2], img[3]
                rects = []
                try:
                    rects = page.get_image_rects(xref)
                except Exception:
                    pass
                if rects:
                    for r in rects:
                        raw.images.append(RawImage(xref=xref, bbox=[round(v, 2) for v in r], width=w, height=h))
                else:
                    raw.images.append(RawImage(xref=xref, bbox=None, width=w, height=h))
        except Exception as e:
            logger.debug("image listing failed on page %s: %s", index + 1, e)
        return raw

    def drawing_count(self, index: int) -> int:
        """Vector drawing count (costly on figure-heavy pages, so only on demand)."""
        try:
            return len(self.doc[index].get_drawings())
        except Exception:
            return 0
