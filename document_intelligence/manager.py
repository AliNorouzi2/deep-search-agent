"""DocumentIntelligenceManager: the single entry point.

    from document_intelligence import DocumentIntelligenceManager
    doc = DocumentIntelligenceManager().process_document("paper.pdf")
    doc.metadata.title.value, doc.sections, doc.tables, doc.references ...

Works without any LLM, without OCR and without network. Every stage is
isolated: a failure in one stage is recorded and the others still run.
"""
from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from typing import Callable, Dict, List, Optional

from . import extractor as X
from .config import DIConfig
from .exporters import document_brief, llm_context, load_json, save_json
from .figure_extractor import FigureExtractor, ImageDescriber, OllamaVisionDescriber
from .metadata_extractor import MetadataExtractor
from .ocr import OCRBackend, make_backend
from .parser import DocumentOpenError, PDFParser, file_sha256
from .quality_analyzer import analyze_quality
from .reference_extractor import CitationExtractor, ReferenceExtractor
from .schemas import (PIPELINE_VERSION, Page, ProcessingInfo, QualityReport, StructuredDocument, TextBlock, utcnow)
from .structure_analyzer import (HeadingClassifier, OllamaHeadingClassifier, StructureAnalyzer, assign_paragraphs)
from .table_extractor import TABLE_CAPTION_RE, TableExtractor

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, float], None]   # (message, fraction 0..1)


def _obs_span(name: str, **attrs):
    """Optional observability span (the observability package may be absent)."""
    try:
        from observability import get_observability
        obs = get_observability()
        return obs.tool(name, attributes=attrs or None)
    except Exception:
        return contextlib.nullcontext()


class DocumentIntelligenceManager:
    def __init__(self, config: Optional[DIConfig] = None, ocr_backend: Optional[OCRBackend] = None,
                 heading_classifier: Optional[HeadingClassifier] = None,
                 image_describer: Optional[ImageDescriber] = None):
        self.config = config or DIConfig.from_env()
        c = self.config
        self.ocr = ocr_backend if ocr_backend is not None else make_backend(c.ocr_mode, c.ocr_lang, c.ocr_dpi, c.ocr_timeout_s)
        if heading_classifier is None and c.llm_headings:
            heading_classifier = OllamaHeadingClassifier(c.llm_base_url, c.llm_model)
        self.heading_classifier = heading_classifier
        if image_describer is None and c.vision_model:
            image_describer = OllamaVisionDescriber(c.vision_model, c.llm_base_url)
        self.image_describer = image_describer
        self._locks: Dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------- caching
    def doc_dir(self, document_id: str) -> str:
        return os.path.join(self.config.cache_dir, document_id)

    def json_path(self, document_id: str) -> str:
        return os.path.join(self.doc_dir(document_id), "document.json")

    def _lock_for(self, key: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    def _cached(self, document_id: str) -> Optional[StructuredDocument]:
        path = self.json_path(document_id)
        if not (self.config.use_cache and os.path.exists(path)):
            return None
        try:
            doc = load_json(path)
        except Exception as e:
            logger.info("ignoring unreadable cache %s: %s", path, e)
            return None
        if doc.processing.pipeline_version != PIPELINE_VERSION or doc.processing.config != self.config.fingerprint():
            return None
        doc.processing.from_cache = True
        return doc

    # --------------------------------------------------------------- public
    def process_many(self, paths: List[str], progress: Optional[ProgressFn] = None) -> List[StructuredDocument]:
        out = []
        for i, p in enumerate(paths):
            def sub(msg, frac, i=i):
                if progress:
                    progress(f"[{i + 1}/{len(paths)}] {os.path.basename(p)}: {msg}", (i + frac) / len(paths))
            out.append(self.process_document(p, progress=sub))
        return out

    def process_document(self, file_path: str, progress: Optional[ProgressFn] = None) -> StructuredDocument:
        """Never raises for bad input: unreadable files come back with
        quality.status == 'failed' and the reason in processing.errors."""
        report = progress or (lambda m, f: None)
        t0 = time.perf_counter()
        info = ProcessingInfo(config=self.config.fingerprint(),
                              ocr_backend=(self.ocr.name if self.ocr and self.ocr.available() else None))
        file_name = os.path.basename(file_path)
        try:
            sha = file_sha256(file_path)
            size = os.path.getsize(file_path)
        except Exception as e:
            info.errors.append(f"cannot read file: {type(e).__name__}: {e}")
            return self._failed(file_path, file_name, "", 0, info, t0)
        doc_id = sha[:16]
        with self._lock_for(doc_id):
            cached = self._cached(doc_id)
            if cached is not None:
                cached.source_file = os.path.abspath(file_path)
                report("loaded from cache", 1.0)
                return cached
            with _obs_span("document_intelligence.process", file_size=size):
                doc = self._process(file_path, file_name, sha, size, info, report, t0)
            try:
                save_json(doc, self.json_path(doc_id))
            except Exception as e:
                doc.processing.warnings.append(f"could not write cache: {e}")
            return doc

    # ------------------------------------------------------------- pipeline
    def _failed(self, file_path, file_name, sha, size, info, t0) -> StructuredDocument:
        info.finished_at, info.duration_ms = utcnow(), round((time.perf_counter() - t0) * 1000, 1)
        q = QualityReport(status="failed", warnings=list(info.errors))
        return StructuredDocument(document_id=(sha[:16] or "unreadable"), source_file=os.path.abspath(file_path),
                                  file_name=file_name, file_sha256=sha, file_size=size, quality=q, processing=info)

    @contextlib.contextmanager
    def _stage(self, info: ProcessingInfo, name: str, failures: List[str]):
        t = time.perf_counter()
        try:
            with _obs_span(f"document_intelligence.{name}"):
                yield
            info.stage_status[name] = "ok"
        except Exception as e:
            logger.warning("document intelligence stage %s failed: %s", name, e, exc_info=True)
            info.stage_status[name] = "failed"
            info.errors.append(f"{name}: {type(e).__name__}: {e}")
            failures.append(name)
        finally:
            info.stage_ms[name] = round((time.perf_counter() - t) * 1000, 1)

    def _process(self, file_path, file_name, sha, size, info, report, t0) -> StructuredDocument:
        c = self.config
        src = os.path.abspath(file_path)
        parser = PDFParser(file_path)
        try:
            parser.open()
        except DocumentOpenError as e:
            info.errors.append(str(e))
            return self._failed(file_path, file_name, sha, size, info, t0)
        doc = StructuredDocument(document_id=sha[:16], source_file=src, file_name=file_name, file_sha256=sha,
                                 file_size=size, page_count=parser.page_count, processing=info)
        failures: List[str] = []
        if parser.is_repaired:
            info.warnings.append("the PDF structure was damaged and had to be repaired; some content may be missing")
        n_pages = parser.page_count if c.max_pages is None else min(parser.page_count, c.max_pages)
        skipped = parser.page_count - n_pages
        ocr_ok = bool(self.ocr and self.ocr.available())
        if c.ocr_mode == "on" and not ocr_ok:
            info.warnings.append("OCR was requested (DI_OCR=on) but Tesseract is not available")

        blocks_by_page: Dict[int, List[TextBlock]] = {}
        line_info: X.LineInfo = {}
        images_by_page = {}
        drawings_by_page: Dict[int, int] = {}
        try:
            # ------------------------------------------------ 1. pages, text, OCR
            with self._stage(info, "text_extraction", failures):
                for i in range(n_pages):
                    report(f"reading page {i + 1}/{n_pages}", 0.6 * i / max(1, n_pages))
                    raw = parser.read_page(i)
                    page = Page(number=raw.number, label=raw.label, width=raw.width, height=raw.height,
                                image_count=len(raw.images))
                    images_by_page[raw.number] = raw.images
                    if raw.error and not raw.blocks:
                        page.status = "corrupted"; page.warnings.append(raw.error)
                        doc.pages.append(page); blocks_by_page[raw.number] = []
                        continue
                    if raw.error:
                        page.warnings.append(raw.error)
                    blocks = X.build_page_blocks(raw, line_info)
                    page.columns = max(1, max((b.column or 0 for b in blocks), default=0) and 2 or 1)
                    native_chars = sum(len(b.text) for b in blocks if b.role != "other")
                    page.native_char_count = native_chars
                    if native_chars >= c.min_text_chars:
                        page.text_source = "native"
                    elif raw.images or native_chars > 0 or parser.drawing_count(i) > 0:
                        # little or no text but something is drawn -> scanned/image page
                        if ocr_ok:
                            report(f"OCR page {i + 1}", 0.6 * i / max(1, n_pages))
                            with _obs_span("document_intelligence.ocr_page", page=raw.number):
                                res = self.ocr.ocr_page(parser.page(i), raw.number)
                            if res.error:
                                page.status, page.ocr_error = "ocr_failed", res.error
                                page.warnings.append(f"OCR failed: {res.error}")
                            elif res.word_count == 0 or (res.mean_confidence or 0) < c.ocr_min_confidence:
                                page.status, page.ocr_confidence = "ocr_low_quality", res.mean_confidence
                                page.warnings.append(f"OCR produced {res.word_count} words with mean confidence "
                                                     f"{res.mean_confidence}; text may be unreliable or missing")
                                if res.blocks:
                                    blocks, page.text_source = res.blocks, "ocr"
                            else:
                                blocks, page.text_source, page.ocr_confidence = res.blocks, "ocr", res.mean_confidence
                        else:
                            page.status = "needs_ocr"
                            page.warnings.append("page has no extractable text; OCR is " +
                                                 ("disabled" if c.ocr_mode == "off" else "not installed"))
                            if native_chars:
                                page.text_source = "native"
                    elif parser.is_repaired:
                        page.status = "corrupted"
                        page.warnings.append("page is empty after the damaged PDF was repaired; its content may be lost")
                    else:
                        page.status = "empty"
                    blocks_by_page[raw.number] = blocks
                    doc.pages.append(page)

            # -------------------------------------- 2. running headers / footers
            with self._stage(info, "layout", failures):
                X.mark_headers_footers(doc.pages, {k: [b for b in v if b.source == "native"] for k, v in blocks_by_page.items()})
                for page in doc.pages:
                    pb = blocks_by_page.get(page.number, [])
                    page.removed_header_footer = [b.text for b in pb if b.role in ("header", "footer", "page_number")]
            all_blocks = [b for p in doc.pages for b in blocks_by_page.get(p.number, [])]
            X.promote_loose_captions(all_blocks)

            # -------------------- 3. tables (before structure: table text is not prose)
            captions_by_page: Dict[int, List[TextBlock]] = {}
            for b in all_blocks:
                if b.role == "caption":
                    captions_by_page.setdefault(b.page, []).append(b)
            if c.extract_tables:
                report("extracting tables", 0.75)
                with self._stage(info, "tables", failures):
                    te = TableExtractor()
                    for p in doc.pages:
                        if p.status in ("corrupted", "empty") or p.text_source == "ocr":
                            continue
                        # find_tables() costs ~0.5-1 s per page: by default only pages that carry a
                        # "Table N" caption are scanned (DI_TABLES_ALL_PAGES=true scans every page)
                        has_caption = any(TABLE_CAPTION_RE.match(b.text) for b in captions_by_page.get(p.number, []))
                        if not (has_caption or c.tables_all_pages):
                            continue
                        found = te.extract_page(parser.page(p.number - 1), p.number,
                                                captions_by_page.get(p.number, []), src, len(doc.tables))
                        doc.tables.extend(found)
                        X.mark_table_blocks(blocks_by_page.get(p.number, []),
                                            [t.bbox for t in found if t.structure_preserved and t.bbox])
            else:
                info.stage_status["tables"] = "skipped"
            # --------------------- figures (before structure: labels inside figures are not prose)
            if c.extract_figures:
                report("extracting figures", 0.82)
                with self._stage(info, "figures", failures):
                    fe = FigureExtractor(os.path.join(self.doc_dir(doc.document_id), "figures"), c.min_figure_px,
                                         c.render_vector_figures, self.image_describer)
                    skip = fe.decorative_xrefs(images_by_page)
                    for p in doc.pages:
                        if p.status in ("corrupted",) or p.text_source == "ocr":
                            continue      # a scanned page is one big image, not a figure
                        avoid = [t.bbox for t in doc.tables if t.page == p.number and t.bbox]
                        found = fe.extract_page(parser.doc, parser.page(p.number - 1), p.number,
                                                images_by_page.get(p.number, []),
                                                captions_by_page.get(p.number, []), avoid, src, skip, len(doc.figures))
                        doc.figures.extend(found)
                        X.mark_figure_text(blocks_by_page.get(p.number, []), [f.bbox for f in found if f.bbox and f.kind != "caption_only"])
            else:
                info.stage_status["figures"] = "skipped"

            # ----------------------------------------------------- 4. structure
            report("detecting sections", 0.65)
            title_blocks = []
            with self._stage(info, "structure", failures):
                analyzer = StructureAnalyzer(self.heading_classifier)
                sections, title_blocks = analyzer.analyze(all_blocks, {p.number: p.height for p in doc.pages}, src)
                info.llm_used = analyzer.llm_used
                doc.sections = sections
            with self._stage(info, "paragraphs", failures):
                doc.paragraphs = X.build_paragraphs(all_blocks)
                assign_paragraphs(all_blocks, doc.paragraphs, doc.sections)
            for page in doc.pages:
                pb = blocks_by_page.get(page.number, [])
                page.text = X.page_text(pb)
                page.char_count = len(page.text)
            doc.blocks = all_blocks

            # -------------------------------------------------- 5. metadata
            report("extracting metadata", 0.9)
            with self._stage(info, "metadata", failures):
                sec_text = {s.id: doc.section_text(s, include_subsections=False) for s in doc.sections}
                doc.metadata = MetadataExtractor().extract(parser.metadata(), all_blocks, doc.sections, sec_text,
                                                           title_blocks, "\n".join(p.text for p in doc.pages), line_info)
            # ------------------------------------------ 6. references, citations
            with self._stage(info, "references", failures):
                refs, style = ReferenceExtractor().extract(doc.sections, doc.paragraphs, all_blocks, line_info)
                doc.references = refs
                if style:
                    info.warnings.append(f"reference list style detected: {style}")
            with self._stage(info, "citations", failures):
                doc.citations = CitationExtractor().extract(doc.paragraphs, doc.sections, doc.references, all_blocks)
        finally:
            parser.close()

        # ------------------------------------------------------- 7. quality
        with self._stage(info, "quality", failures):
            doc.quality = analyze_quality(doc, failures, skipped)
        info.finished_at = utcnow()
        info.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        report("done", 1.0)
        return doc


# ---------------------------------------------------------------- adapters
_default: Optional[DocumentIntelligenceManager] = None
_default_lock = threading.Lock()


def get_manager() -> DocumentIntelligenceManager:
    global _default
    if _default is None:
        with _default_lock:
            if _default is None:
                _default = DocumentIntelligenceManager()
    return _default


def set_manager(manager: Optional[DocumentIntelligenceManager]) -> None:
    global _default
    _default = manager


def analyze_for_agent(file_path: str, max_chars: int = 15000):
    """Backward-compatible adapter used by UserDocs: returns
    (llm_text, brief) or raises when the document gave no usable text, so
    the caller can fall back to its legacy extractor."""
    m = get_manager()
    doc = m.process_document(file_path)
    text = llm_context(doc, max_chars=max_chars)
    if doc.quality.status == "failed" or not text.strip():
        raise ValueError("; ".join(doc.processing.errors or doc.quality.warnings) or "no extractable text")
    return text, document_brief(doc, m.json_path(doc.document_id))
