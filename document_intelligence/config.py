"""Configuration for the document intelligence pipeline (env: DI_*)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


def _b(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None or v.strip() == "" else v.strip().lower() in ("1", "true", "yes", "on")


def _i(name: str, default: Optional[int]) -> Optional[int]:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class DIConfig:
    # Where structured JSON + extracted figures are written (one folder per document hash).
    cache_dir: str = "doc_intel_cache"
    use_cache: bool = True
    # OCR: "auto" = use Tesseract if installed, "on" = require it, "off" = never.
    ocr_mode: str = "auto"
    ocr_lang: str = "eng"
    ocr_dpi: int = 300
    ocr_timeout_s: int = 120
    ocr_min_confidence: float = 60.0   # mean word confidence below this -> low_quality
    # A page with fewer native characters than this is checked for OCR.
    min_text_chars: int = 25
    # Figures
    extract_figures: bool = True
    min_figure_px: int = 64             # ignore icons / logos smaller than this
    render_vector_figures: bool = True  # render captioned vector charts as PNG
    # Tables
    extract_tables: bool = True
    tables_all_pages: bool = False      # False: only pages with a "Table N" caption (much faster)
    # Optional local-LLM help for ambiguous headings (never required).
    llm_headings: bool = False
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2"
    # Optional multimodal figure description (never required).
    vision_model: Optional[str] = None
    # Resource limits
    max_pages: Optional[int] = None     # None = all pages
    batch_size: int = 4                 # documents processed per UI batch

    @classmethod
    def from_env(cls) -> "DIConfig":
        return cls(
            cache_dir=os.getenv("DI_CACHE_DIR", "doc_intel_cache"),
            use_cache=_b("DI_USE_CACHE", True),
            ocr_mode=os.getenv("DI_OCR", "auto").strip().lower(),
            ocr_lang=os.getenv("DI_OCR_LANG", "eng"),
            ocr_dpi=_i("DI_OCR_DPI", 300) or 300,
            ocr_timeout_s=_i("DI_OCR_TIMEOUT_S", 120) or 120,
            ocr_min_confidence=_f("DI_OCR_MIN_CONFIDENCE", 60.0),
            min_text_chars=_i("DI_MIN_TEXT_CHARS", 25) or 25,
            extract_figures=_b("DI_EXTRACT_FIGURES", True),
            min_figure_px=_i("DI_MIN_FIGURE_PX", 64) or 64,
            render_vector_figures=_b("DI_RENDER_VECTOR_FIGURES", True),
            extract_tables=_b("DI_EXTRACT_TABLES", True),
            tables_all_pages=_b("DI_TABLES_ALL_PAGES", False),
            llm_headings=_b("DI_LLM_HEADINGS", False),
            llm_base_url=os.getenv("DI_LLM_BASE_URL", "http://localhost:11434/v1"),
            llm_model=os.getenv("DI_LLM_MODEL", "llama3.2"),
            vision_model=os.getenv("DI_VISION_MODEL") or None,
            max_pages=_i("DI_MAX_PAGES", None),
            batch_size=_i("DI_BATCH_SIZE", 4) or 4,
        )

    def fingerprint(self) -> str:
        """Settings that change the extraction result (part of the cache key)."""
        return f"ocr={self.ocr_mode}:{self.ocr_lang}:{self.ocr_dpi}|fig={self.extract_figures}:{self.min_figure_px}:{self.render_vector_figures}|tab={self.extract_tables}:{self.tables_all_pages}|llm={self.llm_headings}|max={self.max_pages}"
