"""Document quality report.

`measured` holds counted facts. `heuristic` holds rule-based judgements and
says so. `overall` is the plain mean of the available components, and
`overall_basis` spells out exactly which ones were used.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from .extractor import duplicate_ratio
from .metadata_extractor import metadata_completeness
from .schemas import QualityReport, StructuredDocument
from .structure_analyzer import EXPECTED_ANY, EXPECTED_CORE, missing_sections

GARBLED_RE = re.compile(r"\(cid:\d+\)|[\ufffd\ue000-\uf8ff]")


def _ratio(a: int, b: int) -> Optional[float]:
    return round(a / b, 3) if b else None


def analyze_quality(doc: StructuredDocument, stage_failures: List[str], pages_skipped: int = 0) -> QualityReport:
    pages = doc.pages
    n = len(pages)
    st = lambda s: sum(1 for p in pages if p.status == s)
    native_pages = sum(1 for p in pages if p.text_source == "native" and p.status == "ok")
    ocr_pages = sum(1 for p in pages if p.text_source == "ocr")
    empty, corrupted = st("empty"), st("corrupted")
    needs_ocr, ocr_failed, ocr_low = st("needs_ocr"), st("ocr_failed"), st("ocr_low_quality")
    total_chars = sum(p.char_count for p in pages)
    ocr_confs = [p.ocr_confidence for p in pages if p.ocr_confidence is not None]
    dup_ratio, dups = duplicate_ratio(doc.paragraphs)
    hf = sum(1 for b in doc.blocks if b.role in ("header", "footer", "page_number"))
    md_ratio, md_present, md_missing = metadata_completeness(doc.metadata)
    real_tables = [t for t in doc.tables if t.structure_preserved]
    refs = doc.references
    cit_targets = sum(len(c.targets) for c in doc.citations)
    cit_resolved = sum(len(c.reference_ids) for c in doc.citations)
    all_text = "\n".join(p.text for p in pages)
    garbled = len(GARBLED_RE.findall(all_text))

    measured: Dict = {
        "pages_total": doc.page_count, "pages_processed": n, "pages_skipped": pages_skipped,
        "pages_native_text": native_pages, "pages_native_text_pct": _ratio(native_pages, n),
        "pages_ocr": ocr_pages, "pages_ocr_pct": _ratio(ocr_pages, n),
        "pages_needing_ocr_not_processed": needs_ocr, "pages_ocr_failed": ocr_failed,
        "pages_ocr_low_quality": ocr_low, "pages_empty": empty, "pages_corrupted": corrupted,
        "total_chars": total_chars, "mean_ocr_confidence": round(sum(ocr_confs) / len(ocr_confs), 1) if ocr_confs else None,
        "header_footer_blocks_removed": hf, "paragraphs": len(doc.paragraphs),
        "duplicate_paragraphs": dups, "duplicate_paragraph_ratio": round(dup_ratio, 3),
        "garbled_char_sequences": garbled,
        "sections_detected": len(doc.sections),
        "metadata_fields_present": md_present, "metadata_fields_missing": md_missing,
        "tables_with_structure": len(real_tables), "tables_caption_only": len(doc.tables) - len(real_tables),
        "mean_table_quality": round(sum(t.quality.score for t in real_tables) / len(real_tables), 2) if real_tables else None,
        "figures_raster": sum(1 for f in doc.figures if f.kind == "raster"),
        "figures_vector_rendered": sum(1 for f in doc.figures if f.kind == "vector_render"),
        "figures_caption_only": sum(1 for f in doc.figures if f.kind == "caption_only"),
        "figures_with_caption": sum(1 for f in doc.figures if f.caption),
        "references": len(refs),
        "references_with_title": sum(1 for r in refs if r.title), "references_with_year": sum(1 for r in refs if r.year),
        "references_with_doi": sum(1 for r in refs if r.doi),
        "mean_reference_parse_confidence": round(sum(r.parse_confidence for r in refs) / len(refs), 2) if refs else None,
        "citations": len(doc.citations), "citation_targets": cit_targets, "citation_targets_resolved": cit_resolved,
        "unresolved_citation_targets": sorted({u for c in doc.citations for u in c.unresolved}),
    }

    found = {s.type for s in doc.sections}
    core_found = [t for t in EXPECTED_CORE if t in found]
    groups_found = sum(1 for g in EXPECTED_ANY if found.intersection(g))
    expected_n = len(EXPECTED_CORE) + len(EXPECTED_ANY)
    multi_col = [p.number for p in pages if p.columns > 1]
    overlap_pages = []
    for p in pages:
        bs = [b for b in doc.blocks if b.page == p.number and b.role == "body"]
        hits = 0
        for i, a in enumerate(bs):
            for b in bs[i + 1:]:
                if not (a.bbox[2] <= b.bbox[0] or b.bbox[2] <= a.bbox[0] or a.bbox[3] <= b.bbox[1] or b.bbox[3] <= a.bbox[1]):
                    hits += 1
        if hits:
            overlap_pages.append(p.number)
    non_empty = n - empty
    usable = sum(1 for p in pages if p.char_count >= 1 and p.status in ("ok", "ocr_low_quality"))
    heuristic: Dict = {
        "text_extraction_completeness": {"value": _ratio(usable, non_empty),
                                         "how": "pages with usable text / pages that are not blank"},
        "section_detection": {"value": round((len(core_found) + groups_found) / expected_n, 2),
                              "core_found": core_found, "missing": missing_sections(doc.sections),
                              "unusual": [s.title for s in doc.sections if s.type == "other" and s.level == 1],
                              "how": f"expected = {EXPECTED_CORE} + one of methods-like + one of results-like"},
        "reading_order_risk": {"multi_column_pages": multi_col, "pages_with_overlapping_blocks": overlap_pages,
                               "value": "elevated" if overlap_pages else ("reordered_columns" if multi_col else "low"),
                               "how": "two-column pages are reordered left-then-right; overlapping text boxes suggest complex layouts"},
        "text_cleanliness": {"value": round(max(0.0, 1 - garbled / max(1, total_chars / 100)), 3),
                             "how": "1 - garbled sequences per 100 chars ((cid:N), U+FFFD, private-use glyphs)"},
    }

    components = {
        "text_coverage": heuristic["text_extraction_completeness"]["value"],
        "metadata_completeness": round(md_ratio, 2),
        "section_coverage": heuristic["section_detection"]["value"],
        "table_quality": measured["mean_table_quality"],
        "reference_parsing": measured["mean_reference_parse_confidence"],
        "citation_resolution": _ratio(cit_resolved, cit_targets),
        "text_cleanliness": heuristic["text_cleanliness"]["value"],
    }
    used = {k: v for k, v in components.items() if v is not None}
    overall = round(sum(used.values()) / len(used), 3) if used else None
    basis = ("unweighted mean of: " + ", ".join(sorted(used)) +
             ("; not applicable: " + ", ".join(sorted(k for k, v in components.items() if v is None))
              if len(used) < len(components) else ""))

    warnings = []
    if needs_ocr:
        warnings.append(f"{needs_ocr} page(s) have no extractable text and OCR is unavailable or disabled — their content is missing")
    if ocr_failed:
        warnings.append(f"OCR failed on {ocr_failed} page(s)")
    if ocr_low:
        warnings.append(f"OCR quality is low on {ocr_low} page(s) — text may contain errors")
    if corrupted:
        warnings.append(f"{corrupted} page(s) could not be read (corrupted)")
    if pages_skipped:
        warnings.append(f"{pages_skipped} page(s) were not processed because of the page limit")
    if measured["tables_caption_only"]:
        warnings.append(f"{measured['tables_caption_only']} table caption(s) found without extractable table structure")
    if measured["unresolved_citation_targets"]:
        warnings.append(f"unresolved citations: {', '.join(measured['unresolved_citation_targets'][:10])}")
    if overlap_pages:
        warnings.append(f"possible reading-order problems on page(s) {overlap_pages[:10]}")
    for s in stage_failures:
        warnings.append(f"stage failed: {s}")

    if n == 0:
        status = "failed"
    elif total_chars == 0:
        if empty == n:
            status = "complete"          # a genuinely blank document, read completely
            warnings.append("document contains no text (all pages are blank)")
        else:
            status = "failed"            # nothing readable: needs OCR / OCR failed / corrupted
    elif needs_ocr or ocr_failed or corrupted or stage_failures or pages_skipped:
        status = "partial"
    else:
        status = "complete"
    return QualityReport(measured=measured, heuristic=heuristic, components=components, overall=overall,
                         overall_basis=basis, status=status, warnings=warnings)
