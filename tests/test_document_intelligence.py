"""Document Intelligence tests on small generated PDFs (no network, no LLM)."""
import json
import os
import shutil
import threading

import pytest

from document_intelligence import DIConfig, DocumentIntelligenceManager, StructuredDocument, llm_context
from document_intelligence.metadata_extractor import find_dois, normalize_doi
from document_intelligence.ocr import OCRBackend, OCRResult, TesseractBackend
from document_intelligence.reference_extractor import parse_reference
from document_intelligence.table_extractor import table_to_csv, table_to_markdown

from . import pdf_fixtures as F

HAS_TESSERACT = TesseractBackend().available()
needs_tesseract = pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract not installed")


@pytest.fixture(scope="module")
def pdfs(tmp_path_factory):
    d = tmp_path_factory.mktemp("pdfs")
    paper = F.make_paper(str(d / "paper.pdf"))
    return {
        "paper": paper,
        "paper_nometa": F.make_paper(str(d / "paper_nometa.pdf"), with_metadata=False),
        "scanned": F.make_scanned(str(d / "scanned.pdf")),
        "mixed": F.make_mixed(str(d / "mixed.pdf")),
        "blank": F.make_blank(str(d / "blank.pdf")),
        "noise": F.make_noise_image_pdf(str(d / "noise.pdf")),
        "corrupted": F.make_corrupted(str(d / "corrupted.pdf"), paper),
        "garbage": F.make_garbage(str(d / "garbage.pdf")),
        "many": F.make_many_pages(str(d / "many.pdf"), 12),
        "zero": str(d / "zero.pdf"),
    }


@pytest.fixture(scope="module", autouse=True)
def _zero(pdfs):
    open(pdfs["zero"], "wb").close()


def mgr(tmp_path, **kw):
    kw.setdefault("use_cache", False)
    return DocumentIntelligenceManager(DIConfig(cache_dir=str(tmp_path / "cache"), **kw))


@pytest.fixture(scope="module")
def paper_doc(pdfs, tmp_path_factory):
    m = DocumentIntelligenceManager(DIConfig(cache_dir=str(tmp_path_factory.mktemp("c") / "cache"), use_cache=False))
    return m.process_document(pdfs["paper"])


# ------------------------------------------------------------ text & layout
def test_normal_pdf_pages_and_provenance(paper_doc):
    d = paper_doc
    assert d.quality.status == "complete" and d.page_count == 3
    assert [p.number for p in d.pages] == [1, 2, 3]
    assert all(p.text_source == "native" and p.status == "ok" for p in d.pages)
    for b in d.blocks:                       # every block keeps page + bbox
        page = d.pages[b.page - 1]
        assert 0 <= b.bbox[0] <= b.bbox[2] <= page.width + 1 and 0 <= b.bbox[1] <= b.bbox[3] <= page.height + 1
    for s in d.sections:
        assert s.provenance.page == s.page_start and s.provenance.bbox and s.provenance.method.startswith("heading:")
    assert "[page 2]" in d.full_text()      # text is never one unstructured blob
    assert len(d.paragraphs) > 5


def test_headers_and_footers_are_removed(paper_doc):
    for p in paper_doc.pages:
        assert "Preprint. Under review" not in p.text
        assert any("Preprint" in t for t in p.removed_header_footer)
        assert str(p.number) in p.removed_header_footer     # page number


def test_two_column_reading_order(paper_doc):
    p1 = paper_doc.pages[0]
    assert p1.columns == 2
    assert p1.text.index("LEFTCOLUMN-END") < p1.text.index("RIGHTCOLUMN-START")
    # title (full width) comes before both columns
    assert p1.text.index("Hierarchical Planning") < p1.text.index("LEFTCOLUMN-END")


def test_paragraph_has_page_provenance(paper_doc):
    p = next(x for x in paper_doc.paragraphs if "RIGHTCOLUMN-START" in x.text)
    assert p.pages == [1] and p.section_id is not None


# ---------------------------------------------------------------- structure
def test_section_hierarchy(paper_doc):
    secs = {s.title: s for s in paper_doc.sections}
    assert secs["Introduction"].type == "introduction" and secs["Introduction"].number == "1"
    assert secs["Contributions"].level == 2 and secs["Contributions"].parent_id == secs["Introduction"].id
    assert secs["Experimental Setup"].number == "2.1" and secs["Experimental Setup"].type == "experimental_setup"
    assert secs["Experimental Setup"].parent_id == secs["Methodology"].id
    assert secs["Methodology"].page_start == 2 and secs["Conclusion"].page_start == 3
    assert secs["References"].type == "references" and secs["References"].level == 1
    assert secs["Abstract"].type == "abstract"
    # sentences are not headings
    assert not any(s.title.startswith("Table 1 shows") for s in paper_doc.sections)
    assert paper_doc.quality.heuristic["section_detection"]["missing"] == []


def test_section_text_and_page_ranges(paper_doc):
    intro = next(s for s in paper_doc.sections if s.type == "introduction")
    text = paper_doc.section_text(intro)
    assert "LEFTCOLUMN-END" in text and "We contribute a planner" in text   # includes subsection
    assert "We contribute a planner" not in paper_doc.section_text(intro, include_subsections=False)
    meth = next(s for s in paper_doc.sections if s.title == "Methodology")
    assert (meth.page_start, meth.page_end) == (2, 2)


# ----------------------------------------------------------------- metadata
def test_metadata_with_provenance(paper_doc):
    md = paper_doc.metadata
    assert md.title.value == "Hierarchical Planning Agents for Scientific Literature Search"
    assert md.title.confidence >= 0.9 and "largest_font" in md.title.method
    assert md.authors.value == ["Alice Nguyen", "Bob Martinez", "Chen Wei"]
    assert any("University of Tehran" in a for a in md.affiliations.value)
    assert md.doi.value == "10.1234/jair.2024.5678"            # normalised: lower case, no trailing dot
    assert md.keywords.value == ["LLM agents", "literature search", "planning"]
    assert md.abstract.value.startswith("We present a hierarchical agent")
    assert md.language.value == "en" and md.language.inferred
    assert md.arxiv_id.value is None                            # not invented


def test_missing_pdf_metadata_is_not_invented(pdfs, tmp_path):
    d = mgr(tmp_path).process_document(pdfs["paper_nometa"])
    md = d.metadata
    assert md.pdf_metadata.get("title") in (None, "")
    assert md.title.value.startswith("Hierarchical Planning")    # from layout
    assert md.authors.method == "layout:between_title_and_abstract" and md.authors.inferred
    assert md.volume.value is None and md.issue.value is None and md.publisher.value is None


def test_doi_extraction_and_normalisation():
    assert normalize_doi("https://doi.org/10.1145/3292500.3330701.") == "10.1145/3292500.3330701"
    assert normalize_doi("doi:10.1000/XYZ123)") == "10.1000/xyz123"
    assert normalize_doi("10.12/x") is None
    text = "see doi:10.5555/abc.2023.001, and https://dx.doi.org/10.1038/nature14539)."
    assert find_dois(text) == ["10.5555/abc.2023.001", "10.1038/nature14539"]


# ------------------------------------------------------------------- tables
def test_table_with_header(paper_doc):
    t = next(t for t in paper_doc.tables if t.structure_preserved)
    assert t.page == 2 and t.caption.startswith("Table 1") and t.number == "1"
    assert t.header == ["Method", "Recall", "Queries"]
    assert t.rows == [["Flat RAG", "0.61", "12"], ["Ours", "0.79", "7"]]
    assert t.n_rows == 2 and t.n_cols == 3 and t.bbox and t.quality.score > 0.9
    assert "Method,Recall,Queries" in table_to_csv(t)
    assert table_to_markdown(t).splitlines()[2] == "| Method | Recall | Queries |"
    # table cells are not prose
    assert not any("Flat RAG 0.61" in p.text for p in paper_doc.paragraphs)


def test_caption_without_structure_is_reported(tmp_path):
    import pymupdf
    path = str(tmp_path / "borderless.pdf")
    doc = pymupdf.open(); pg = doc.new_page()
    pg.insert_text((72, 100), "Table 2: Borderless results.", fontsize=9)
    pg.insert_text((72, 120), "A    1    2", fontsize=9); pg.insert_text((72, 135), "B    3    4", fontsize=9)
    doc.save(path)
    d = mgr(tmp_path).process_document(path)
    [t] = d.tables
    assert t.structure_preserved is False and t.rows == [] and t.quality.score == 0
    assert "NOT extracted" in t.quality.issues[0]
    assert any("without extractable table structure" in w for w in d.quality.warnings)


# ------------------------------------------------------------------ figures
def test_figures_and_captions(paper_doc):
    figs = {f.number: f for f in paper_doc.figures}
    raster, vector = figs["1"], figs["2"]
    assert raster.kind == "raster" and raster.page == 2 and raster.caption_link == "nearest_above"
    assert raster.width_px == 240 and raster.height_px == 140 and os.path.exists(raster.image_path)
    assert raster.bbox == [154.0, 320.0, 394.0, 460.0]
    assert vector.kind == "vector_render" and os.path.exists(vector.image_path)
    assert raster.description is None and vector.description is None   # nothing invented
    assert os.path.basename(os.path.dirname(raster.image_path)) == "figures"
    assert paper_doc.document_id in raster.image_path                    # document-specific folder


def test_figure_ids_are_stable(pdfs, tmp_path):
    a = mgr(tmp_path).process_document(pdfs["paper"])
    b = mgr(tmp_path / "other").process_document(pdfs["paper"])
    assert [f.id for f in a.figures] == [f.id for f in b.figures]
    assert [s.id for s in a.sections] == [s.id for s in b.sections]
    assert a.document_id == b.document_id


# -------------------------------------------------------------- references
def test_reference_extraction(paper_doc):
    refs = {r.number: r for r in paper_doc.references}
    assert sorted(refs) == [1, 2, 3, 4]
    assert refs[1].authors == ["A. Smith", "B. Jones", "C. Lee"] and refs[1].year == 2023
    assert refs[1].title == "Agents that read papers" and refs[1].doi == "10.5555/neurips.2023.001"
    assert refs[2].title == "Flat retrieval for QA" and refs[2].venue == "Journal of AI Research"
    assert refs[3].arxiv_id == "2101.01234"
    assert refs[4].url == "https://example.org/paper.pdf"
    assert all(r.page == 3 and r.verified is False and r.raw_text for r in refs.values())


def test_citation_linking(paper_doc):
    cits = {c.text: c for c in paper_doc.citations}
    assert cits["[2, 3]"].reference_ids == ["ref-2", "ref-3"]
    assert cits["(Smith et al., 2023)"].reference_ids == ["ref-1"]
    assert cits["[9]"].unresolved == ["9"]                       # reported, not dropped
    assert cits["Garcia and Lee (2022)"].unresolved == ["Garcia 2022"]
    assert sorted(c.page for c in paper_doc.citations if c.text == "[1]") == [1, 3]   # page of each occurrence
    assert "9" in paper_doc.quality.measured["unresolved_citation_targets"]


@pytest.mark.parametrize("raw,expect", [
    ("Smith, J., & Doe, A. (2020). Deep agents for search. Journal of AI, 3(2), 1-10.",
     {"year": 2020, "title": "Deep agents for search", "authors": ["J. Smith", "A. Doe"]}),
    ("Alan Akbik, Duncan Blythe, and Roland Vollgraf. 2018. Contextual string embeddings. In Proceedings of COLING, pages 1638-1649.",
     {"year": 2018, "title": "Contextual string embeddings", "venue": "Proceedings of COLING"}),
    ('D. Kim and E. Park, "Flat retrieval for QA," Journal of AI Research, vol. 12, 2021.',
     {"year": 2021, "title": "Flat retrieval for QA", "authors": ["D. Kim", "E. Park"]}),
])
def test_reference_formats(raw, expect):
    p = parse_reference(raw)
    for k, v in expect.items():
        assert p[k] == v, (k, p)


# ---------------------------------------------------------------------- OCR
@needs_tesseract
def test_scanned_pdf_uses_ocr(pdfs, tmp_path):
    d = mgr(tmp_path).process_document(pdfs["scanned"])
    [p] = d.pages
    assert p.text_source == "ocr" and p.status == "ok" and p.ocr_confidence > 60
    assert "quick brown fox" in p.text.lower()
    assert all(b.source == "ocr" and b.confidence is not None for b in d.blocks)
    assert d.figures == []                     # the scan itself is not a figure


@needs_tesseract
def test_mixed_native_and_scanned_pages(pdfs, tmp_path):
    d = mgr(tmp_path).process_document(pdfs["mixed"])
    assert [p.text_source for p in d.pages] == ["native", "ocr", "native"]
    assert "seventy nine percent" in d.pages[1].text.lower()
    assert "Native text again" in d.pages[2].text
    assert d.quality.measured["pages_ocr"] == 1 and d.quality.status == "complete"


def test_ocr_disabled_reports_missing_text(pdfs, tmp_path):
    d = mgr(tmp_path, ocr_mode="off").process_document(pdfs["mixed"])
    assert [p.status for p in d.pages] == ["ok", "needs_ocr", "ok"]
    assert d.quality.status == "partial"
    assert any("OCR" in w for w in d.quality.warnings)
    s = mgr(tmp_path, ocr_mode="off").process_document(pdfs["scanned"])
    assert s.quality.status == "failed" and s.pages[0].status == "needs_ocr"   # not "empty"


class BrokenOCR(OCRBackend):
    name = "broken"

    def available(self):
        return True

    def ocr_page(self, page, n):
        return OCRResult(error="engine crashed")


def test_ocr_failure_is_reported(pdfs, tmp_path):
    m = DocumentIntelligenceManager(DIConfig(cache_dir=str(tmp_path), use_cache=False), ocr_backend=BrokenOCR())
    d = m.process_document(pdfs["scanned"])
    assert d.pages[0].status == "ocr_failed" and d.pages[0].ocr_error == "engine crashed"
    assert d.quality.status == "failed" and any("OCR failed" in w for w in d.quality.warnings)


def test_tesseract_missing_binary(tmp_path, pdfs):
    be = TesseractBackend(binary=None)
    be.binary = None
    assert be.available() is False
    m = DocumentIntelligenceManager(DIConfig(cache_dir=str(tmp_path), use_cache=False), ocr_backend=be)
    d = m.process_document(pdfs["scanned"])
    assert d.pages[0].status == "needs_ocr"


@needs_tesseract
def test_low_quality_ocr_is_flagged(pdfs, tmp_path):
    d = mgr(tmp_path).process_document(pdfs["noise"])
    assert d.pages[0].status in ("ocr_low_quality", "ocr_failed")
    assert d.quality.status in ("failed", "partial")


# ----------------------------------------------------------- broken inputs
def test_corrupted_pdf_partial(pdfs, tmp_path):
    d = mgr(tmp_path).process_document(pdfs["corrupted"])
    assert d.quality.status == "partial"
    assert any("repaired" in w for w in d.processing.warnings)
    assert any(p.status == "corrupted" for p in d.pages)
    assert d.pages[0].status == "ok"                                # what was readable is kept


@pytest.mark.parametrize("key", ["garbage", "zero"])
def test_unreadable_files_fail_gracefully(pdfs, tmp_path, key):
    d = mgr(tmp_path).process_document(pdfs[key])
    assert d.quality.status == "failed" and d.processing.errors and d.pages == []


def test_missing_file(tmp_path):
    d = mgr(tmp_path).process_document(str(tmp_path / "nope.pdf"))
    assert d.quality.status == "failed"


def test_blank_pdf(pdfs, tmp_path):
    d = mgr(tmp_path).process_document(pdfs["blank"])
    assert d.pages[0].status == "empty" and d.quality.status == "complete"
    assert any("blank" in w for w in d.quality.warnings)


def test_multi_page_and_page_limit(pdfs, tmp_path):
    d = mgr(tmp_path).process_document(pdfs["many"])
    assert d.page_count == 12 and len(d.pages) == 12
    assert all(f"page {p.number}." in p.text for p in d.pages)
    assert all("Preprint" not in p.text for p in d.pages)            # repeated header detected
    lim = mgr(tmp_path, max_pages=5).process_document(pdfs["many"])
    assert len(lim.pages) == 5 and lim.quality.status == "partial"
    assert lim.quality.measured["pages_skipped"] == 7


def test_stage_failure_is_isolated(pdfs, tmp_path, monkeypatch):
    from document_intelligence import reference_extractor
    monkeypatch.setattr(reference_extractor.ReferenceExtractor, "extract",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    d = mgr(tmp_path).process_document(pdfs["paper"])
    assert d.processing.stage_status["references"] == "failed"
    assert d.quality.status == "partial" and d.sections and d.tables        # other stages still ran
    assert any("references" in e for e in d.processing.errors)


# ------------------------------------------------------ JSON & caching
def test_json_round_trip(paper_doc, tmp_path):
    raw = paper_doc.to_json()
    data = json.loads(raw)
    assert data["schema_version"] == "1.0" and data["metadata"]["doi"]["method"] == "regex:doi_first_pages"
    back = StructuredDocument.from_json(raw)
    assert back == paper_doc


def test_cache_reuse_and_invalidation(pdfs, tmp_path):
    m = mgr(tmp_path, use_cache=True)
    first = m.process_document(pdfs["paper"])
    assert not first.processing.from_cache and os.path.exists(m.json_path(first.document_id))
    second = m.process_document(pdfs["paper"])
    assert second.processing.from_cache and second.sections == first.sections
    other = mgr(tmp_path, use_cache=True, extract_tables=False).process_document(pdfs["paper"])
    assert not other.processing.from_cache                 # config change -> re-processed


def test_concurrent_processing_same_file(pdfs, tmp_path):
    m = mgr(tmp_path, use_cache=True)
    out, errs = [], []

    def run():
        try:
            out.append(m.process_document(pdfs["paper"]))
        except Exception as e:
            errs.append(e)
    ts = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and len(out) == 4
    assert sum(1 for d in out if not d.processing.from_cache) == 1   # processed once, then cached


def test_llm_context_is_structured_and_budgeted(paper_doc):
    text = llm_context(paper_doc, max_chars=100000)
    assert text.startswith("Title: Hierarchical Planning Agents")
    assert "## Abstract" in text and "## 1 Introduction" in text and "## 4 Conclusion" in text
    assert "[1] A. Smith" not in text                       # bibliography not fed to the LLM
    assert "Preprint. Under review" not in text
    small = llm_context(paper_doc, max_chars=1200)
    assert len(small) <= 1400 and "## 4 Conclusion" in small   # every section keeps a share


def test_works_without_llm_or_network(pdfs, tmp_path, monkeypatch):
    import socket
    def no_net(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "create_connection", no_net)
    d = mgr(tmp_path).process_document(pdfs["paper"])
    assert d.quality.status == "complete" and d.processing.llm_used is False


def test_optional_llm_heading_classifier_only_for_ambiguous(pdfs, tmp_path):
    from document_intelligence.structure_analyzer import HeadingClassifier

    class Spy(HeadingClassifier):
        name = "spy"
        def __init__(self):
            self.seen = []
        def is_heading(self, text, context):
            self.seen.append(text)
            return False
    spy = Spy()
    m = DocumentIntelligenceManager(DIConfig(cache_dir=str(tmp_path), use_cache=False), heading_classifier=spy)
    d = m.process_document(pdfs["paper"])
    assert "Introduction" not in spy.seen and "2 Methodology" not in spy.seen   # clear cases never asked
    assert all("llm" not in s.detection for s in d.sections)                    # the spy said "no"
