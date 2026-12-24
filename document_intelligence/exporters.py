"""Outputs for people and for other agents."""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from .schemas import StructuredDocument
from .table_extractor import table_to_csv, table_to_markdown  # re-exported

SKIP_FOR_LLM = {"references", "acknowledgements", "keywords"}


def save_json(doc: StructuredDocument, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(doc.to_json())
    os.replace(tmp, path)        # atomic: readers never see half a file
    return path


def load_json(path: str) -> StructuredDocument:
    with open(path, encoding="utf-8") as f:
        return StructuredDocument.from_json(f.read())


def top_level_sections(doc: StructuredDocument):
    return [s for s in doc.sections if s.parent_id is None]


def llm_context(doc: StructuredDocument, max_chars: int = 15000) -> str:
    """Section-aware text for an LLM prompt: bibliographic header, abstract,
    then the body section by section (references/acknowledgements dropped,
    running headers/footers already removed). When the budget is too small,
    every section keeps a share instead of the tail being cut off."""
    md = doc.metadata
    head = []
    if md.title.value:
        head.append(f"Title: {md.title.value}")
    if md.authors.value:
        head.append(f"Authors: {', '.join(md.authors.value[:12])}")
    if md.year.value:
        head.append(f"Year: {md.year.value}")
    if md.venue.value:
        head.append(f"Venue: {md.venue.value}")
    header = "\n".join(head)

    parts: List[tuple] = []          # (label, text, priority)
    secs = top_level_sections(doc)
    if md.abstract.value:
        parts.append(("Abstract", md.abstract.value, 0))
    for s in secs:
        if s.type in SKIP_FOR_LLM or s.type == "abstract":
            continue
        text = doc.section_text(s)
        if not text:
            continue
        label = f"{s.number + ' ' if s.number else ''}{s.title}"
        prio = 1 if s.type in ("introduction", "conclusion", "results", "discussion") else 2
        parts.append((label, text, prio))
    tables = []
    for t in doc.tables:
        if t.structure_preserved and t.quality.score >= 0.6:
            md_t = table_to_markdown(t)
            if len(md_t) <= 1500:                   # real numbers from small, well-extracted tables
                tables.append(md_t)
                continue
        if t.caption:
            tables.append(t.caption)
    if tables:
        parts.append(("Tables", "\n\n".join(tables), 1))
    fig_caps = [f.caption for f in doc.figures if f.caption]
    if fig_caps:
        parts.append(("Figure captions", "\n".join(fig_caps), 2))

    if len(parts) <= (1 if md.abstract.value else 0):
        # no usable structure -> clean page text with page markers
        body = doc.full_text()
        out = (header + "\n\n" + body).strip() if header else body
        return out[:max_chars]

    budget = max_chars - len(header) - 20 * len(parts)
    total = sum(len(t) for _, t, _ in parts)
    if total > budget > 0:
        floor = min(400, budget // max(1, len(parts)))
        rest = budget - floor * len(parts)
        weights = {0: 1.5, 1: 1.2, 2: 1.0}
        wsum = sum(len(t) * weights[p] for _, t, p in parts) or 1
        trimmed = []
        for label, text, p in parts:
            share = floor + int(rest * len(text) * weights[p] / wsum)
            trimmed.append((label, text if len(text) <= share else text[:share].rsplit(" ", 1)[0] + " […]", p))
        parts = trimmed
    body = "\n\n".join(f"## {label}\n{text}" for label, text, _ in parts)
    return ((header + "\n\n") if header else "") + body


def document_brief(doc: StructuredDocument, json_path: Optional[str] = None) -> Dict:
    """Small, stable summary other agents can consume without the full schema."""
    md = doc.metadata
    return {
        "document_id": doc.document_id,
        "title": md.title.value, "authors": md.authors.value or [], "year": md.year.value,
        "venue": md.venue.value, "doi": md.doi.value, "arxiv_id": md.arxiv_id.value,
        "abstract": md.abstract.value,
        "sections": [{"title": s.title, "type": s.type, "number": s.number, "level": s.level,
                      "pages": [s.page_start, s.page_end]} for s in doc.sections],
        "page_count": doc.page_count,
        "tables": len([t for t in doc.tables if t.structure_preserved]),
        "figures": len(doc.figures), "references": len(doc.references),
        "quality_status": doc.quality.status, "quality_overall": doc.quality.overall,
        "warnings": doc.quality.warnings[:5], "json_path": json_path,
    }


def format_citation(brief: Dict) -> Optional[str]:
    """Human citation line built ONLY from extracted fields (None if no title)."""
    if not brief or not brief.get("title"):
        return None
    authors = brief.get("authors") or []
    a = (authors[0] + (" et al." if len(authors) > 2 else (" and " + authors[1] if len(authors) == 2 else ""))) if authors else None
    bits = [x.strip().rstrip(".") for x in (a, brief["title"], brief.get("venue"),
                                            str(brief["year"]) if brief.get("year") else None) if x]
    line = ". ".join(b for b in bits if b)
    if brief.get("doi"):
        line += f". https://doi.org/{brief['doi']}"
    elif brief.get("arxiv_id"):
        line += f". arXiv:{brief['arxiv_id']}"
    return line


def document_markdown(doc: StructuredDocument) -> str:
    md = doc.metadata
    out = [f"# {md.title.value or doc.file_name}"]
    if md.authors.value:
        out.append("*" + ", ".join(md.authors.value) + "*")
    if md.abstract.value:
        out.append("## Abstract\n" + md.abstract.value)
    for s in doc.sections:
        if s.type == "abstract":
            continue
        text = "\n\n".join(p.text for p in doc.paragraphs if p.section_id == s.id)
        out.append(f"{'#' * min(6, s.level + 1)} {(s.number + ' ') if s.number else ''}{s.title}\n{text}")
    for t in doc.tables:
        out.append(table_to_markdown(t))
    return "\n\n".join(out)
