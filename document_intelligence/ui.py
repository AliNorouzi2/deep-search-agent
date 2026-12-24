"""Streamlit page: upload scientific PDFs, process them in the background and
inspect the structured result. Background threads never touch
st.session_state; they write to a thread-safe job store that the page polls."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import streamlit as st

from .exporters import document_markdown, load_json
from .manager import get_manager
from .schemas import StructuredDocument
from .table_extractor import table_to_csv, table_to_markdown

UPLOAD_DIR = "doc_intel_uploads"
STATUS_BADGE = {"complete": "🟢 complete", "partial": "🟠 partial", "failed": "🔴 failed"}
PAGE_BADGE = {"ok": "🟢", "empty": "⚪", "needs_ocr": "🟠", "ocr_low_quality": "🟠", "ocr_failed": "🔴",
              "corrupted": "🔴", "skipped": "⚪"}


# --------------------------------------------------------------- job store
@dataclass
class Job:
    id: str
    files: List[str]
    names: List[str]
    status: str = "queued"            # queued | running | done | error
    progress: float = 0.0
    message: str = ""
    results: List[str] = field(default_factory=list)   # json paths
    errors: List[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None


class JobStore:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, files: List[str], names: List[str]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], files=files, names=names)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            j = self._jobs.get(job_id)
            return None if j is None else Job(**{**j.__dict__, "results": list(j.results), "errors": list(j.errors)})

    def update(self, job_id: str, **kw) -> None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return
            for k, v in kw.items():
                if k in ("results", "errors") and not isinstance(v, list):
                    getattr(j, k).append(v)
                else:
                    setattr(j, k, v)


JOBS = JobStore()


def _run_job(job_id: str, files: List[str]) -> None:
    manager = get_manager()
    JOBS.update(job_id, status="running")
    for i, path in enumerate(files):
        def progress(msg, frac, i=i):
            JOBS.update(job_id, message=f"{os.path.basename(path)} — {msg}", progress=(i + frac) / len(files))
        try:
            doc = manager.process_document(path, progress=progress)
            JOBS.update(job_id, results=manager.json_path(doc.document_id))
            if doc.quality.status == "failed":
                JOBS.update(job_id, errors=f"{os.path.basename(path)}: " + "; ".join(doc.processing.errors or doc.quality.warnings))
        except Exception as e:  # never let the worker die silently
            JOBS.update(job_id, errors=f"{os.path.basename(path)}: {type(e).__name__}: {e}")
    JOBS.update(job_id, status="done", progress=1.0, finished=time.time(), message="finished")


def start_job(files: List[str], names: List[str]) -> str:
    job = JOBS.create(files, names)
    target = _run_job
    try:  # give the background run its own monitoring trace when observability is present
        from observability import get_observability
        target = get_observability().wrap_workflow(_run_job, "document_intelligence_job", {"files": len(files)})
    except Exception:
        pass
    threading.Thread(target=target, args=(job.id, files), daemon=True, name=f"di-job-{job.id}").start()
    return job.id


def save_upload(uploaded) -> str:
    data = uploaded.getvalue()
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()[:16]
    safe = "".join(c for c in uploaded.name if c.isalnum() or c in "._- ")[:80] or "document.pdf"
    path = os.path.join(UPLOAD_DIR, f"{digest}_{safe}")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data)
    return path


@st.cache_resource(show_spinner=False, max_entries=32)  # read-only object, not copied
def _load(path: str, mtime: float) -> StructuredDocument:
    return load_json(path)


def load_doc(path: str) -> Optional[StructuredDocument]:
    try:
        return _load(path, os.path.getmtime(path))
    except Exception:
        return None


# ------------------------------------------------------------------ views
def _field(label: str, f) -> Optional[str]:
    if f.value in (None, [], ""):
        return None
    v = ", ".join(f.value) if isinstance(f.value, list) else str(f.value)
    tag = " · inferred" if f.inferred else ""
    conf = f" · {f.confidence:.0%}" if f.confidence is not None else ""
    return f"**{label}:** {v}  \n<sub>{f.method}{conf}{tag}</sub>"


def _overview(doc: StructuredDocument) -> None:
    md = doc.metadata
    st.markdown(f"### {md.title.value or doc.file_name}")
    q = doc.quality
    c = st.columns(5)
    c[0].metric("Status", STATUS_BADGE.get(q.status, q.status))
    c[1].metric("Pages", doc.page_count)
    c[2].metric("Sections", len(doc.sections))
    c[3].metric("Tables", len([t for t in doc.tables if t.structure_preserved]))
    c[4].metric("References", len(doc.references))
    for w in q.warnings:
        st.warning(w, icon=":material/warning:")
    for e in doc.processing.errors:
        st.error(e, icon=":material/error:")
    rows = [_field(l, getattr(md, k)) for l, k in (
        ("Authors", "authors"), ("Affiliations", "affiliations"), ("Year", "year"), ("Venue", "venue"),
        ("DOI", "doi"), ("arXiv", "arxiv_id"), ("Volume", "volume"), ("Issue", "issue"), ("Pages", "page_range"),
        ("Publisher", "publisher"), ("Keywords", "keywords"), ("Language", "language"))]
    rows = [r for r in rows if r]
    if rows:
        st.markdown("\n\n".join(rows), unsafe_allow_html=True)
    missing = [k for k in ("authors", "year", "doi", "abstract") if getattr(md, k).value in (None, [])]
    if missing:
        st.caption("Not found in the document (left empty, not guessed): " + ", ".join(missing))
    if md.abstract.value:
        with st.expander("Abstract", expanded=True):
            st.write(md.abstract.value)
    st.caption(f"Processed in {doc.processing.duration_ms or 0:,.0f} ms"
               + (" · from cache" if doc.processing.from_cache else "")
               + (f" · OCR: {doc.processing.ocr_backend}" if doc.processing.ocr_backend else " · OCR: unavailable")
               + (" · LLM used for headings" if doc.processing.llm_used else " · no LLM used"))


def _sections(doc: StructuredDocument) -> None:
    if not doc.sections:
        st.info("No section headings were detected.")
        return
    labels = [f"{'  ' * (s.level - 1)}{(s.number + ' ') if s.number else ''}{s.title}  ·  p.{s.page_start}"
              + (f"–{s.page_end}" if s.page_end != s.page_start else "") for s in doc.sections]
    idx = st.radio("Sections", range(len(labels)), format_func=lambda i: labels[i], key=f"di_sec_{doc.document_id}",
                   label_visibility="collapsed")
    s = doc.sections[idx]
    st.markdown(f"#### {(s.number + ' ') if s.number else ''}{s.title}")
    st.caption(f"type: {s.type} · level {s.level} · pages {s.page_start}–{s.page_end} · detected by: "
               f"{', '.join(s.detection)} · confidence {s.confidence:.2f}")
    text = doc.section_text(s, include_subsections=False)
    st.write(text if text else "_(no body text directly under this heading)_")


def _pages(doc: StructuredDocument) -> None:
    if not doc.pages:
        st.info("No pages could be read.")
        return
    n = st.number_input("Page", 1, len(doc.pages), 1, key=f"di_page_{doc.document_id}")
    p = doc.pages[n - 1]
    st.caption(f"{PAGE_BADGE.get(p.status, '')} {p.status} · text source: {p.text_source}"
               + (f" · OCR confidence {p.ocr_confidence:.0f}/100" if p.ocr_confidence is not None else "")
               + f" · {p.columns} column(s) · {p.char_count} characters"
               + (f" · printed label {p.label}" if p.label and p.label != str(p.number) else ""))
    for w in p.warnings:
        st.warning(w)
    if p.removed_header_footer:
        st.caption("Removed header/footer: " + " | ".join(p.removed_header_footer[:4]))
    st.text_area("Text", p.text or "", height=380, key=f"di_ptext_{doc.document_id}_{n}", disabled=True)


def _tables(doc: StructuredDocument) -> None:
    if not doc.tables:
        st.info("No tables detected.")
        return
    for t in doc.tables:
        with st.container(border=True):
            st.markdown(f"**{t.caption or 'Table (no caption found)'}** · page {t.page}")
            if not t.structure_preserved:
                st.warning("; ".join(t.quality.issues))
                continue
            st.caption(f"quality {t.quality.score:.2f} — {t.quality.basis}"
                       + ("" if not t.quality.issues else " · issues: " + "; ".join(t.quality.issues)))
            header = t.header or [f"col{i + 1}" for i in range(t.n_cols)]
            # unique column names for the dataframe
            seen, cols = {}, []
            for h in header:
                h = h or "—"
                seen[h] = seen.get(h, 0) + 1
                cols.append(h if seen[h] == 1 else f"{h} ({seen[h]})")
            import pandas as pd
            st.dataframe(pd.DataFrame([r[:len(cols)] + [None] * (len(cols) - len(r)) for r in t.rows], columns=cols),
                         hide_index=True, use_container_width=True)
            c = st.columns(2)
            c[0].download_button("CSV", table_to_csv(t), file_name=f"{t.id}.csv", mime="text/csv", key=f"csv_{doc.document_id}_{t.id}")
            c[1].download_button("Markdown", table_to_markdown(t), file_name=f"{t.id}.md", mime="text/markdown",
                                 key=f"md_{doc.document_id}_{t.id}")


def _figures(doc: StructuredDocument) -> None:
    if not doc.figures:
        st.info("No figures detected.")
        return
    cols = st.columns(2)
    for i, f in enumerate(doc.figures):
        with cols[i % 2].container(border=True):
            if f.image_path and os.path.exists(f.image_path):
                st.image(f.image_path)
            elif f.kind == "caption_only":
                st.caption("Caption found, but the graphic could not be located on the page.")
            st.markdown(f"**{f.caption or 'No caption linked'}**")
            st.caption(f"page {f.page} · {f.kind}" + (f" · {f.width_px}×{f.height_px}px" if f.width_px else "")
                       + (f" · caption: {f.caption_link}" if f.caption_link else ""))
            if f.description:
                st.write(f.description)
                st.caption(f"description by {f.description_model}")


def _references(doc: StructuredDocument) -> None:
    if not doc.references:
        st.info("No bibliography detected.")
    else:
        st.caption("Fields are parsed heuristically from the reference text and are not verified against any database.")
        st.dataframe([{"#": r.label or "", "Authors": ", ".join(r.authors[:4]) + (" et al." if len(r.authors) > 4 else ""),
                       "Year": r.year, "Title": r.title, "Venue": r.venue, "DOI": r.doi, "arXiv": r.arxiv_id,
                       "Parsed": f"{r.parse_confidence:.0%}", "Page": r.page} for r in doc.references],
                     hide_index=True, use_container_width=True)
    if doc.citations:
        unresolved = sorted({u for c in doc.citations for u in c.unresolved})
        res = sum(len(c.reference_ids) for c in doc.citations)
        tot = sum(len(c.targets) for c in doc.citations)
        st.markdown(f"**In-text citations:** {len(doc.citations)} · {res}/{tot} targets linked to the bibliography")
        if unresolved:
            st.warning("Unresolved: " + ", ".join(unresolved[:30]))
        with st.expander("All citations"):
            st.dataframe([{"Citation": c.text, "Page": c.page, "Linked": ", ".join(c.reference_ids),
                           "Unresolved": ", ".join(c.unresolved)} for c in doc.citations],
                         hide_index=True, use_container_width=True)


def _quality(doc: StructuredDocument) -> None:
    q = doc.quality
    st.metric("Overall (see basis)", "—" if q.overall is None else f"{q.overall:.2f}")
    st.caption(q.overall_basis)
    st.markdown("**Components**")
    st.dataframe([{"Component": k, "Value": "n/a" if v is None else round(v, 3)} for k, v in q.components.items()],
                 hide_index=True)
    c = st.columns(2)
    with c[0]:
        st.markdown("**Measured**")
        st.json(q.measured, expanded=False)
    with c[1]:
        st.markdown("**Heuristic assessments**")
        st.json(q.heuristic, expanded=False)


def _document_view(doc: StructuredDocument, json_path: str) -> None:
    tabs = st.tabs(["Overview", "Sections", "Pages", "Tables", "Figures", "References", "Quality", "Export"])
    with tabs[0]: _overview(doc)
    with tabs[1]: _sections(doc)
    with tabs[2]: _pages(doc)
    with tabs[3]: _tables(doc)
    with tabs[4]: _figures(doc)
    with tabs[5]: _references(doc)
    with tabs[6]: _quality(doc)
    with tabs[7]:
        st.download_button("Structured JSON", doc.to_json(), file_name=f"{os.path.splitext(doc.file_name)[0]}.json",
                           mime="application/json", key=f"json_{doc.document_id}")
        st.download_button("Markdown", document_markdown(doc), file_name=f"{os.path.splitext(doc.file_name)[0]}.md",
                           mime="text/markdown", key=f"mdx_{doc.document_id}")
        st.caption(f"Saved at `{json_path}`")


def render_document_intelligence_page() -> None:
    st.subheader("Document Intelligence")
    st.caption("Structure, metadata, tables, figures and references from scientific PDFs — no LLM required.")
    files = st.file_uploader("Scientific PDFs", type=["pdf"], accept_multiple_files=True, key="di_uploader")
    if st.button("Process", icon=":material/play_arrow:", disabled=not files, key="di_process"):
        paths = [save_upload(f) for f in files]
        job_id = start_job(paths, [f.name for f in files])
        st.session_state.setdefault("di_jobs", []).append(job_id)

    job_ids = st.session_state.get("di_jobs", [])
    if job_ids:
        _jobs_panel(job_ids)

    docs: List[tuple] = []
    for jid in job_ids:
        job = JOBS.get(jid)
        if job:
            for p in job.results:
                d = load_doc(p)
                if d is not None and all(d.document_id != x.document_id for x, _ in docs):
                    docs.append((d, p))
    if not docs:
        if not job_ids:
            st.info("Upload one or more PDFs and press Process.")
        return
    names = [f"{STATUS_BADGE.get(d.quality.status, '')} · {d.metadata.title.value or d.file_name}" for d, _ in docs]
    i = st.selectbox("Document", range(len(docs)), format_func=lambda k: names[k], key="di_doc_pick")
    _document_view(*docs[i])


@st.fragment(run_every=1.0)
def _jobs_panel(job_ids: List[str]) -> None:
    running = False
    for jid in job_ids[-5:]:
        job = JOBS.get(jid)
        if job is None:
            continue
        if job.status in ("queued", "running"):
            running = True
            st.progress(job.progress, text=job.message or "starting…")
        for e in job.errors:
            st.error(e)
    if not running and st.session_state.get("di_was_running"):
        st.session_state["di_was_running"] = False
        st.rerun()                       # show the finished documents
    if running:
        st.session_state["di_was_running"] = True
