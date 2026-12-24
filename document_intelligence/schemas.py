"""Validated, serialisable representation of a scientific document.

Every extracted object carries a stable id and provenance (source file,
page, bbox, extraction method, timestamp, confidence). Values that were
inferred rather than read verbatim are marked as such.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Generic, List, Literal, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"
PIPELINE_VERSION = "1.0.0"

T = TypeVar("T")

BBox = List[float]  # [x0, y0, x1, y1] in PDF points, origin top-left

TextSource = Literal["native", "ocr", "none"]
PageStatus = Literal["ok", "empty", "needs_ocr", "ocr_low_quality", "ocr_failed", "corrupted", "skipped"]
BlockRole = Literal["body", "heading", "header", "footer", "page_number", "caption", "title", "table", "figure", "other"]


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")   # ISO 8601, UTC


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=False)


class Provenance(_Model):
    source_file: str
    page: Optional[int] = None          # 1-based physical page number
    bbox: Optional[BBox] = None
    method: str
    extracted_at: str = Field(default_factory=utcnow)
    confidence: Optional[float] = None  # 0..1 when meaningful


class Field_(_Model, Generic[T]):
    """A metadata value with how it was obtained."""
    value: Optional[T] = None
    method: Optional[str] = None        # e.g. "regex:doi", "pdf_metadata", "layout:largest_font"
    confidence: Optional[float] = None  # 0..1
    inferred: bool = False              # True = derived/guessed, not read verbatim
    page: Optional[int] = None
    raw: Optional[str] = None


class TextBlock(_Model):
    id: str
    page: int
    bbox: BBox
    text: str
    role: BlockRole = "body"
    column: Optional[int] = None        # 0 = full width, 1 = left, 2 = right
    reading_order: int = 0              # order within the page
    font_size: Optional[float] = None
    font_name: Optional[str] = None
    bold: Optional[bool] = None
    source: TextSource = "native"
    confidence: Optional[float] = None  # OCR confidence 0..1


class Paragraph(_Model):
    id: str
    text: str
    pages: List[int]                    # a paragraph may continue on the next page/column
    block_ids: List[str]
    section_id: Optional[str] = None
    source: TextSource = "native"


class Page(_Model):
    number: int                         # 1-based physical page number
    label: Optional[str] = None         # printed page label when the PDF defines one
    width: float
    height: float
    text: str = ""                      # cleaned text in reading order (headers/footers removed)
    char_count: int = 0
    native_char_count: int = 0
    text_source: TextSource = "none"
    status: PageStatus = "ok"
    columns: int = 1
    image_count: int = 0
    ocr_confidence: Optional[float] = None   # mean word confidence 0..100 (Tesseract scale)
    ocr_error: Optional[str] = None
    removed_header_footer: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class Section(_Model):
    id: str
    title: str
    type: str                           # canonical type: introduction, methods, ..., other
    number: Optional[str] = None        # "2.3"
    level: int = 1
    parent_id: Optional[str] = None
    page_start: int
    page_end: int
    paragraph_ids: List[str] = Field(default_factory=list)
    detection: List[str] = Field(default_factory=list)   # signals that fired: numbered, known_name, font, bold, llm
    confidence: float = 0.0
    provenance: Provenance


class DocumentMetadata(_Model):
    title: Field_[str] = Field(default_factory=Field_)
    authors: Field_[List[str]] = Field(default_factory=Field_)
    affiliations: Field_[List[str]] = Field(default_factory=Field_)
    abstract: Field_[str] = Field(default_factory=Field_)
    keywords: Field_[List[str]] = Field(default_factory=Field_)
    year: Field_[int] = Field(default_factory=Field_)
    venue: Field_[str] = Field(default_factory=Field_)
    doi: Field_[str] = Field(default_factory=Field_)
    arxiv_id: Field_[str] = Field(default_factory=Field_)
    volume: Field_[str] = Field(default_factory=Field_)
    issue: Field_[str] = Field(default_factory=Field_)
    page_range: Field_[str] = Field(default_factory=Field_)
    publisher: Field_[str] = Field(default_factory=Field_)
    language: Field_[str] = Field(default_factory=Field_)
    pdf_metadata: Dict[str, str] = Field(default_factory=dict)   # raw /Info dictionary


class TableQuality(_Model):
    score: float                        # 0..1, see `basis`
    basis: str                          # how the score was computed
    issues: List[str] = Field(default_factory=list)


class Table(_Model):
    id: str
    page: int
    bbox: Optional[BBox] = None
    caption: Optional[str] = None
    number: Optional[str] = None
    header: List[str] = Field(default_factory=list)
    rows: List[List[Optional[str]]] = Field(default_factory=list)   # body rows (header excluded)
    n_rows: int = 0
    n_cols: int = 0
    merged_cells: List[List[int]] = Field(default_factory=list)     # [row, col] cells absorbed by a span
    structure_preserved: bool = True    # False when only the caption was found
    quality: TableQuality
    provenance: Provenance


class Figure(_Model):
    id: str
    page: int
    bbox: Optional[BBox] = None
    kind: Literal["raster", "vector_render", "caption_only"] = "raster"
    image_path: Optional[str] = None
    width_px: Optional[int] = None
    height_px: Optional[int] = None
    caption: Optional[str] = None
    number: Optional[str] = None
    caption_link: Optional[str] = None  # how the caption was linked (nearest_below, ...)
    description: Optional[str] = None   # ONLY from a multimodal model, else None
    description_model: Optional[str] = None
    provenance: Provenance


class Reference(_Model):
    id: str
    number: Optional[int] = None
    label: Optional[str] = None         # "[12]" / "12." / None for author-year lists
    raw_text: str
    page: Optional[int] = None
    authors: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    title: Optional[str] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    arxiv_id: Optional[str] = None
    parse_confidence: float = 0.0       # how many fields could be parsed, NOT verification
    verified: bool = False              # never set by this pipeline (no external lookup)


class Citation(_Model):
    id: str
    text: str                           # as it appears: "[2, 3]" / "(Smith et al., 2023)"
    style: Literal["numeric", "author_year"]
    page: int
    paragraph_id: Optional[str] = None
    targets: List[str] = Field(default_factory=list)          # "2", "3" or "Smith 2023"
    reference_ids: List[str] = Field(default_factory=list)    # resolved bibliography entries
    unresolved: List[str] = Field(default_factory=list)


class QualityReport(_Model):
    measured: Dict[str, Any] = Field(default_factory=dict)     # counted facts
    heuristic: Dict[str, Any] = Field(default_factory=dict)    # rule-based judgements
    components: Dict[str, Optional[float]] = Field(default_factory=dict)
    overall: Optional[float] = None
    overall_basis: str = ""
    status: Literal["complete", "partial", "failed"] = "complete"
    warnings: List[str] = Field(default_factory=list)


class ProcessingInfo(_Model):
    pipeline_version: str = PIPELINE_VERSION
    started_at: str = Field(default_factory=utcnow)
    finished_at: Optional[str] = None
    duration_ms: Optional[float] = None
    stage_ms: Dict[str, float] = Field(default_factory=dict)
    stage_status: Dict[str, str] = Field(default_factory=dict)   # ok | failed | skipped
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    ocr_backend: Optional[str] = None
    llm_used: bool = False
    from_cache: bool = False
    config: str = ""


class StructuredDocument(_Model):
    schema_version: str = SCHEMA_VERSION
    document_id: str                    # first 16 hex chars of the file's SHA-256
    source_file: str
    file_name: str
    file_sha256: str
    file_size: int
    page_count: int = 0
    is_encrypted: bool = False
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    pages: List[Page] = Field(default_factory=list)
    blocks: List[TextBlock] = Field(default_factory=list)
    paragraphs: List[Paragraph] = Field(default_factory=list)
    sections: List[Section] = Field(default_factory=list)
    tables: List[Table] = Field(default_factory=list)
    figures: List[Figure] = Field(default_factory=list)
    references: List[Reference] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    quality: QualityReport = Field(default_factory=QualityReport)
    processing: ProcessingInfo = Field(default_factory=ProcessingInfo)

    # ------------------------------------------------------------ helpers
    def to_json(self, indent: Optional[int] = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, data: str) -> "StructuredDocument":
        return cls.model_validate_json(data)

    def section_by_type(self, type_: str) -> List[Section]:
        return [s for s in self.sections if s.type == type_]

    def section_text(self, section: Section, include_subsections: bool = True) -> str:
        ids = {section.id}
        if include_subsections:
            changed = True
            while changed:
                changed = False
                for s in self.sections:
                    if s.parent_id in ids and s.id not in ids:
                        ids.add(s.id); changed = True
        paras = [p for p in self.paragraphs if p.section_id in ids]
        return "\n\n".join(p.text for p in paras)

    def full_text(self) -> str:
        """Clean text, page by page, with page markers (never one unstructured blob)."""
        return "\n\n".join(f"[page {p.number}]\n{p.text}" for p in self.pages if p.text)
