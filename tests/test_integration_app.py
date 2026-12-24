"""End-to-end: run the REAL Streamlit app (app.py) with Streamlit's AppTest,
the real agents and the real OpenAI SDK, against the deterministic fake
Ollama server. arXiv and PDF downloads are mocked at `requests.get`, so the
test needs no network, no model and no API key."""
import json
import os
import sys
import types

import pytest
import requests

from .conftest import ROOT

pytest.importorskip("streamlit_local_storage")
pytest.importorskip("gtts")
from streamlit.testing.v1 import AppTest  # noqa: E402


def _pdf_bytes(text: str) -> bytes:
    """Minimal valid one-page PDF containing `text` (extractable by pypdf)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    return out


ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
{entries}
</feed>"""
ENTRY = """<entry><title>Paper {i} on LLM agents</title><summary>Abstract {i}</summary>
<link title="pdf" href="https://arxiv.org/pdf/000{i}" rel="related" type="application/pdf"/></entry>"""


class _Resp:
    def __init__(self, content: bytes, ctype: str, status=200):
        self.content, self.headers, self.status_code = content, {"Content-Type": ctype}, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self):
        return json.loads(self.content)


def fake_get(url, params=None, **kwargs):
    if "export.arxiv.org" in url:
        xml = ARXIV_XML.format(entries="\n".join(ENTRY.format(i=i) for i in range(1, 4)))
        return _Resp(xml.encode(), "application/atom+xml")
    if "arxiv.org/pdf/0002" in url:  # one broken download -> handled per-file failure
        return _Resp(b"<html>not a pdf</html>", "text/html")
    if "arxiv.org/pdf/" in url:
        return _Resp(_pdf_bytes("Large language model agents plan and use tools."), "application/pdf")
    raise AssertionError(f"unexpected network call: {url}")


def responder(body):
    system = body["messages"][0]["content"]
    if "best academic search" in system:
        return "arxiv"
    if "extract concise search keywords" in system:
        return "LLM agents, tool use"
    if "judge whether an academic paper" in system:
        return "yes"
    if "formal research article" in system:
        return "## Introduction\nIntro text\n\n## Body\nBody text\n\n## Conclusion\nConclusion text"
    if "one-line title" in system:
        return "LLM Agent Research"
    return "Detailed analysis of the document."


class FakeLocalStorage:
    """In-memory stand-in for the browser localStorage component (AppTest has
    no browser, and the real component blocks until a browser answers)."""
    _data = {}

    def __init__(self, key="storage_init"):
        pass

    def getAll(self):
        return dict(self._data)

    def setItem(self, itemKey=None, itemValue=None, key="set"):
        self._data[itemKey] = itemValue


@pytest.fixture
def app_env(obs, fake_ollama, monkeypatch, tmp_path):
    fake_ollama.responder = responder
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.chdir(tmp_path)
    import agents.history_store as hs
    FakeLocalStorage._data = {}
    monkeypatch.setattr(hs, "LocalStorage", FakeLocalStorage)
    if "argostranslate" not in sys.modules:  # heavy optional dependency; not exercised here
        pkg = types.ModuleType("argostranslate")
        pkg.package = types.ModuleType("argostranslate.package")
        pkg.translate = types.ModuleType("argostranslate.translate")
        monkeypatch.setitem(sys.modules, "argostranslate", pkg)
        monkeypatch.setitem(sys.modules, "argostranslate.package", pkg.package)
        monkeypatch.setitem(sys.modules, "argostranslate.translate", pkg.translate)
    return obs


def _run_research(query="LLM agents"):
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=60)
    at.run()
    at.text_input(key="chat_input").input(query)
    at.button(key="analyze_button").click()
    at.run()
    return at


def test_research_workflow_is_fully_traced(app_env):
    obs = app_env
    at = _run_research()
    assert not at.exception, at.exception
    page = "\n".join(m.value for m in at.markdown)
    assert "Intro text" in page and "Conclusion text" in page  # app behaviour preserved

    obs.flush()
    [trace] = obs.storage.query("SELECT * FROM traces WHERE name='research_workflow'")
    assert trace["status"] == "completed"
    spans = obs.storage.get_spans(trace["trace_id"])
    by_name = {}
    for s in spans:
        by_name.setdefault(s["name"], []).append(s)
    for expected in ("Planner.select_source", "KeywordExtractor.extract_keywords",
                     "DocumentCollector.search_papers", "search_by_source", "arxiv.search",
                     "RelevanceFilter.filter_relevant_papers", "DocumentCollector.download_pdfs",
                     "PaperAnalyzer.analyze_pdfs", "analyze_pdf", "document_intelligence.extract",
                     "document_intelligence.process", "document_intelligence.structure",
                     "FileAnalyser.summarize_documents", "summarize_document",
                     "OutputDesigner.generate_article", "TitleGenerator.generate_title"):
        assert expected in by_name, f"missing span {expected}"
    ids = {s["span_id"]: s for s in spans}
    root = ids[trace["root_span_id"]]
    # hierarchy: research_workflow -> DocumentCollector.search_papers -> search_by_source -> arxiv.search
    search = by_name["DocumentCollector.search_papers"][0]
    assert search["parent_span_id"] == root["span_id"]
    dispatch = by_name["search_by_source"][0]
    assert dispatch["parent_span_id"] == search["span_id"]
    assert by_name["arxiv.search"][0]["parent_span_id"] == dispatch["span_id"]
    # LLM spans hang under the agent that made them
    llm_spans = [s for s in spans if s["kind"] == "llm"]
    assert llm_spans and all(ids[s["parent_span_id"]]["agent_name"] == s["agent_name"] for s in llm_spans)

    calls = obs.storage.get_llm_calls_for_trace(trace["trace_id"])
    # planner 1 + keywords 1 + relevance 3 + 2 docs analysed + 2 summaries + article 1 + title 1
    assert len(calls) == 11
    assert all(c["token_source"] == "actual" and c["total_tokens"] for c in calls)
    attrs = json.loads(trace["attributes"])
    assert attrs["llm_calls"] == 11 and attrs["total_tokens"] == sum(c["total_tokens"] for c in calls)

    planner = obs.storage.query("SELECT * FROM agent_executions WHERE trace_id=? AND agent_name='Planner'",
                                (trace["trace_id"],))[0]
    assert planner["llm_calls"] == 1 and planner["status"] == "completed"
    dl = by_name["DocumentCollector.download_pdfs"][0]
    assert json.loads(dl["attributes"])["result_count"] == 2  # one fake download was not a PDF
    # nothing private stored: no prompt payloads, no query text
    assert all(c["prompt_payload"] is None for c in calls)
    assert "LLM agents" not in json.dumps([s["attributes"] for s in spans])

    # intent classification of a follow-up runs on the UI thread -> its own trace
    at.text_input(key="chat_input").input("explain more")
    at.button(key="analyze_button").click()
    at.run()
    assert not at.exception
    obs.flush()
    names = [t["name"] for t in obs.storage.query("SELECT name FROM traces ORDER BY start_time")]
    assert names[0] == "research_workflow"
    assert "IntentClassifier.classify_intent" in names
    assert "files.archive" in names  # archiving runs on the UI thread after the workflow


def test_failed_workflow_is_marked_failed(app_env, fake_ollama):
    fake_ollama.fail_next = 100  # Ollama is broken for the whole run
    at = _run_research()
    assert not at.exception
    # existing behaviour preserved: the failed run adds no turn to the conversation
    assert at.session_state["conversation"] == []
    obs = app_env
    obs.flush()
    [trace] = obs.storage.query("SELECT * FROM traces WHERE name='research_workflow'")
    assert trace["status"] == "failed"
    calls = obs.storage.get_llm_calls_for_trace(trace["trace_id"])
    assert calls[0]["status"] == "failed" and calls[0]["retry_count"] == 2  # SDK default max_retries=2
    groups = obs.storage.query("SELECT * FROM error_groups")
    assert groups and groups[0]["exc_type"] == "openai.InternalServerError"


def test_monitoring_page_shows_recorded_data(app_env):
    at = _run_research()
    obs = app_env
    obs.flush()
    at.sidebar.radio(key="app_page").set_value("Monitoring").run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    n_exec = obs.storage.query("SELECT COUNT(*) c FROM agent_executions WHERE status!='running'")[0]["c"]
    assert metrics["Agent executions"] == f"{n_exec:,}"
    assert metrics["LLM calls"] == "11"
    for section in ("Executions", "Trace Explorer", "LLM Analytics", "Errors", "History"):
        at.radio(key="obs_section").set_value(section).run()
        assert not at.exception, (section, at.exception)
