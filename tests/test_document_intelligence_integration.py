"""Backward compatibility with the existing agents + the Streamlit page."""
import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import document_intelligence as di
from document_intelligence import DIConfig, DocumentIntelligenceManager, set_manager

from . import pdf_fixtures as F


@pytest.fixture
def di_env(tmp_path):
    m = DocumentIntelligenceManager(DIConfig(cache_dir=str(tmp_path / "cache")))
    set_manager(m)
    yield m
    set_manager(None)


@pytest.fixture
def paper(tmp_path):
    return F.make_paper(str(tmp_path / "paper_2024_Hierarchical Planning Agents.pdf"))


def test_userdocs_uses_structured_text(di_env, paper, fake_ollama, obs):
    from agents.User_docs import UserDocs
    [res] = UserDocs().analyze_pdfs([paper], max_tokens=50, max_input_chars=4000)
    assert res["analysis"] == "ok" and res["file_path"] == paper           # legacy keys unchanged
    doc = res["document"]
    assert doc["title"].startswith("Hierarchical Planning") and doc["doi"] == "10.1234/jair.2024.5678"
    assert [s["type"] for s in doc["sections"]][:3] == ["abstract", "keywords", "introduction"]
    prompt = fake_ollama.requests[-1]["messages"][1]["content"]
    assert "Title: Hierarchical Planning" in prompt and "## 1 Introduction" in prompt
    assert "Preprint. Under review" not in prompt and "[1] A. Smith" not in prompt


def test_userdocs_falls_back_to_legacy_extraction(paper, fake_ollama, obs, monkeypatch):
    import document_intelligence.manager as dm
    monkeypatch.setattr(dm, "analyze_for_agent", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(di, "analyze_for_agent", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    from agents.User_docs import UserDocs
    [res] = UserDocs().analyze_pdfs([paper], max_tokens=50, max_input_chars=4000)
    assert res["analysis"] == "ok" and "document" not in res
    assert "Preprint. Under review" in fake_ollama.requests[-1]["messages"][1]["content"]  # raw pypdf text


def test_failed_document_falls_back(tmp_path, di_env, fake_ollama, obs):
    from agents.User_docs import UserDocs
    bad = F.make_garbage(str(tmp_path / "bad.pdf"))
    [res] = UserDocs().analyze_pdfs([bad], max_tokens=50, max_input_chars=4000)
    assert "error" in res                                   # same behaviour as before: per-file error


def test_output_designer_references_use_metadata(di_env, paper):
    from agents.Output_design import OutputDesigner
    brief = di.document_brief(di_env.process_document(paper))
    refs = OutputDesigner().build_references([
        {"file_path": paper, "source": "external_agent", "pdf_url": "https://arxiv.org/pdf/x", "document": brief},
        {"file_path": "uploads/notes.pdf", "source": "user_upload"},
    ])
    assert refs[0].startswith("[1] Alice Nguyen et al. Hierarchical Planning Agents")
    assert "https://doi.org/10.1234/jair.2024.5678" in refs[0] and refs[0].endswith("https://arxiv.org/pdf/x")
    assert refs[1] == "[2] uploads/notes.pdf (user-uploaded document)"   # unchanged without metadata


def test_document_collector_hands_off_pdfs(di_env, paper):
    from agents.Document_collector import DocumentCollector
    [brief] = DocumentCollector().process_documents([paper])
    assert brief["file_path"] == paper and brief["title"].startswith("Hierarchical")
    assert os.path.exists(brief["json_path"]) and brief["quality_status"] == "complete"


def test_attach_pdf_urls_matches_by_title():
    import importlib, sys, types
    src = open(os.path.join(os.path.dirname(__file__), "..", "app.py")).read()
    start = src.index("def _attach_pdf_urls")
    end = src.index("def _traced_workflow")
    ns = {"os": os}
    exec(src[start:end], ns)
    papers = [{"title": "First Paper", "pdf_url": "u1"}, {"title": "Second Paper", "pdf_url": "u2"},
              {"title": "Third Paper", "pdf_url": "u3"}]
    # the first download failed -> only 2 files; zip() would have mislabelled them
    analyses = [{"file_path": "uploads/paper_1_Second Paper.pdf"}, {"file_path": "uploads/paper_2_Third Paper.pdf"}]
    ns["_attach_pdf_urls"](analyses, papers)
    assert [a["pdf_url"] for a in analyses] == ["u2", "u3"]


def _page_app():
    def script():
        from document_intelligence.ui import render_document_intelligence_page
        render_document_intelligence_page()
    return AppTest.from_function(script, default_timeout=60)


def test_documents_page_empty():
    at = _page_app()
    at.run()
    assert not at.exception
    assert any("Upload one or more PDFs" in i.value for i in at.info)


def test_documents_page_background_job_and_views(di_env, paper, tmp_path):
    from document_intelligence import ui
    jid = ui.start_job([paper, str(F.make_garbage(str(tmp_path / "bad.pdf")))], ["paper.pdf", "bad.pdf"])
    for _ in range(200):
        if ui.JOBS.get(jid).status == "done":
            break
        time.sleep(0.05)
    job = ui.JOBS.get(jid)
    assert job.status == "done" and len(job.results) == 2 and len(job.errors) == 1   # failure reported, not raised
    at = _page_app()
    at.session_state["di_jobs"] = [jid]
    at.run()
    assert not at.exception, at.exception
    assert any("bad.pdf" in e.value for e in at.error)
    labels = {m.label: m.value for m in at.metric}
    assert labels["Sections"] == "9" and labels["Tables"] == "1" and labels["References"] == "4"
    md = "\n".join(m.value for m in at.markdown)
    assert "Hierarchical Planning Agents" in md and "10.1234/jair.2024.5678" in md
    assert len(at.tabs) >= 8
    assert any("Hierarchical" in o for o in at.selectbox(key="di_doc_pick").options)
