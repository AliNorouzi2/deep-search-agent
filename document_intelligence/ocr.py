"""Optional page-level OCR.

Backend: the Tesseract command-line tool (no Python package required).
If it is not installed, OCR is reported as unavailable — pages that need OCR
are flagged `needs_ocr`, never treated as empty.
"""
from __future__ import annotations

import csv
import io
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional

from .schemas import TextBlock

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    blocks: List[TextBlock] = field(default_factory=list)
    text: str = ""
    mean_confidence: Optional[float] = None   # 0..100
    word_count: int = 0
    error: Optional[str] = None


class OCRBackend:
    name = "none"

    def available(self) -> bool:
        return False

    def ocr_page(self, page, page_number: int) -> OCRResult:  # pragma: no cover - interface
        return OCRResult(error="no OCR backend")


@lru_cache(maxsize=1)
def _tesseract_langs(binary: str) -> tuple:
    try:
        out = subprocess.run([binary, "--list-langs"], capture_output=True, text=True, timeout=20)
        return tuple(l.strip() for l in out.stdout.splitlines()[1:] if l.strip())
    except Exception:
        return ()


class TesseractBackend(OCRBackend):
    name = "tesseract-cli"

    def __init__(self, lang: str = "eng", dpi: int = 300, timeout_s: int = 120, binary: Optional[str] = None):
        self.lang, self.dpi, self.timeout_s = lang, dpi, timeout_s
        self.binary = binary or shutil.which("tesseract")

    def available(self) -> bool:
        if not self.binary:
            return False
        langs = _tesseract_langs(self.binary)
        return all(l in langs for l in self.lang.split("+")) if langs else True

    def ocr_page(self, page, page_number: int) -> OCRResult:
        if not self.binary:
            return OCRResult(error="tesseract not installed")
        tmp = tempfile.mkdtemp(prefix="di_ocr_")
        img = os.path.join(tmp, f"p{page_number}.png")
        try:
            pix = page.get_pixmap(dpi=self.dpi, alpha=False)
            pix.save(img)
            proc = subprocess.run([self.binary, img, "stdout", "-l", self.lang, "--psm", "3", "tsv"],
                                  capture_output=True, text=True, timeout=self.timeout_s)
            if proc.returncode != 0:
                return OCRResult(error=f"tesseract exited {proc.returncode}: {proc.stderr.strip()[:200]}")
            return self._parse_tsv(proc.stdout, page_number, 72.0 / self.dpi)
        except subprocess.TimeoutExpired:
            return OCRResult(error=f"tesseract timed out after {self.timeout_s}s")
        except Exception as e:
            return OCRResult(error=f"{type(e).__name__}: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _parse_tsv(tsv: str, page_number: int, scale: float) -> OCRResult:
        reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
        groups = {}
        confs = []
        for row in reader:
            text = (row.get("text") or "").strip()
            try:
                conf = float(row.get("conf", -1))
            except ValueError:
                conf = -1
            if not text or conf < 0:
                continue
            key = (int(row["block_num"]), int(row["par_num"]))
            line = int(row["line_num"])
            x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
            g = groups.setdefault(key, {"lines": {}, "box": [x, y, x + w, y + h], "confs": []})
            g["lines"].setdefault(line, []).append(text)
            b = g["box"]
            g["box"] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
            g["confs"].append(conf)
            confs.append(conf)
        blocks = []
        for i, (key, g) in enumerate(sorted(groups.items())):  # Tesseract layout order
            text = " ".join(" ".join(ws) for _, ws in sorted(g["lines"].items()))
            mean = sum(g["confs"]) / len(g["confs"])
            blocks.append(TextBlock(id=f"p{page_number}-ocr{i + 1}", page=page_number,
                                    bbox=[round(v * scale, 2) for v in g["box"]], text=text, role="body",
                                    reading_order=i, source="ocr", confidence=round(mean / 100, 3)))
        mean = round(sum(confs) / len(confs), 1) if confs else None
        return OCRResult(blocks=blocks, text="\n\n".join(b.text for b in blocks), mean_confidence=mean,
                         word_count=len(confs))


def make_backend(mode: str, lang: str, dpi: int, timeout_s: int) -> Optional[OCRBackend]:
    """None when OCR is off; a backend (possibly unavailable) otherwise."""
    if mode == "off":
        return None
    return TesseractBackend(lang=lang, dpi=dpi, timeout_s=timeout_s)
