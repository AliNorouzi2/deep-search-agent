import pytest

from observability.errors import classify_exception, fingerprint, normalize_message
from observability.redaction import Redactor


def _raise_download(url):
    raise ConnectionError(f"Failed to download {url} after 3 attempts")


def test_error_grouping_merges_repeated_errors(obs):
    for url in ("https://a.org/1.pdf", "https://b.org/22.pdf", "https://c.org/333.pdf"):
        with pytest.raises(ConnectionError):
            with obs.trace("wf"):
                with obs.tool("pdf.download"):
                    _raise_download(url)
    with pytest.raises(KeyError):
        with obs.trace("wf"):
            with obs.tool("pdf.download"):
                raise KeyError("title")
    obs.flush()
    groups = obs.storage.query("SELECT * FROM error_groups ORDER BY count DESC")
    assert [g["count"] for g in groups] == [3, 1]
    assert groups[0]["exc_type"] == "ConnectionError"
    errors = obs.storage.query("SELECT DISTINCT trace_id FROM errors WHERE fingerprint=?", (groups[0]["fingerprint"],))
    assert len(errors) == 3, "each occurrence keeps its own trace id"


def test_normalization():
    assert normalize_message("timeout after 15s on 'x.pdf'") == normalize_message("timeout after 30s on 'y.pdf'")
    assert normalize_message("C:\\uploads\\a.pdf missing") == normalize_message("/tmp/b.pdf missing")


def test_fingerprint_depends_on_agent_and_type():
    e1, e2 = ValueError("x"), TypeError("x")
    assert fingerprint(e1, "A", "op") != fingerprint(e2, "A", "op")
    assert fingerprint(e1, "A", "op") != fingerprint(e1, "B", "op")


def test_classification():
    class APITimeoutError(Exception):
        pass
    assert classify_exception(APITimeoutError()) == "timed_out"
    assert classify_exception(TimeoutError()) == "timed_out"
    assert classify_exception(KeyboardInterrupt()) == "cancelled"
    assert classify_exception(ValueError()) == "failed"


def test_redaction_patterns():
    r = Redactor(extra_patterns=[r"PATIENT-\d+"])
    text = ("GET https://api.semanticscholar.org/x?api_key=abc123SECRET&q=1 "
            "Authorization: Bearer eyJhbGciOi.eyJzdWIi.sig "
            "sk-proj-ABCDEFGHIJKLMNOPQRSTUV password=hunter2 PATIENT-12345")
    out = r.text(text)
    for secret in ("abc123SECRET", "eyJhbGciOi", "sk-proj-ABCDEFGHIJ", "hunter2", "PATIENT-12345"):
        assert secret not in out
    assert "q=1" in out
    m = r.mapping({"x-api-key": "k", "nested": {"password": "p", "n": 3}, "ok": "fine"})
    assert m == {"x-api-key": "[REDACTED]", "nested": {"password": "[REDACTED]", "n": 3}, "ok": "fine"}


def test_secrets_never_reach_the_database(obs):
    with pytest.raises(RuntimeError):
        with obs.trace("wf", attributes={"api_key": "SUPERSECRET"}):
            raise RuntimeError("403 for url https://x/?api_key=SUPERSECRET2&x-api-key=SUPERSECRET3")
    obs.flush()
    import sqlite3
    conn = sqlite3.connect(obs.config.db_path)
    dump = "\n".join(conn.iterdump())
    assert "SUPERSECRET" not in dump


def test_invalid_user_pattern_is_ignored():
    r = Redactor(extra_patterns=["(unclosed"])
    assert r.text("hello") == "hello"
