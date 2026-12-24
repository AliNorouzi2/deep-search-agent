"""Shared fixtures: an isolated monitoring DB per test and a deterministic
fake Ollama (OpenAI-compatible) server on localhost:11434 - no real model,
no external API."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# Never send localhost traffic through a corporate/sandbox proxy.
os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY"), "localhost", "127.0.0.1"]))
os.environ["no_proxy"] = os.environ["NO_PROXY"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import observability  # noqa: E402
from observability.config import ObservabilityConfig, set_config  # noqa: E402
from observability.manager import ObservabilityManager, set_observability  # noqa: E402


# ------------------------------------------------------------- fake Ollama
class FakeOllama:
    """Scriptable OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.requests = []
        self.fail_next = 0          # number of upcoming requests answered with HTTP 500
        self.include_usage = True
        self.delay_s = 0.0
        self.responder = lambda body: "ok"

    def handle(self, body: dict):
        self.requests.append(body)
        if self.fail_next > 0:
            self.fail_next -= 1
            return 500, {"error": {"message": "model runner crashed"}}
        if self.delay_s:
            time.sleep(self.delay_s)
        content = self.responder(body)
        resp = {
            "id": "chatcmpl-1", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
        }
        if self.include_usage:
            prompt = sum(len(m.get("content", "")) for m in body.get("messages", []))
            resp["usage"] = {"prompt_tokens": 10 + prompt // 100, "completion_tokens": 5,
                             "total_tokens": 15 + prompt // 100}
        return 200, resp


FAKE = FakeOllama()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i, piece in enumerate(["Hel", "lo"]):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body.get("model"),
                         "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.02)
            last = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body.get("model"),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
            return
        status, payload = FAKE.handle(body)
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="session")
def fake_ollama_server():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 11434), _Handler)
    except OSError:
        pytest.skip("port 11434 is busy (a real Ollama is running?)")
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield server
    server.shutdown()


@pytest.fixture
def fake_ollama(fake_ollama_server):
    FAKE.reset()
    yield FAKE
    FAKE.reset()


# ----------------------------------------------------------- monitoring DB
def make_manager(db_path: str, **overrides) -> ObservabilityManager:
    cfg = ObservabilityConfig(db_path=db_path, flush_interval_s=0.05, cleanup_interval_s=10**9, **overrides)
    set_config(cfg)
    mgr = ObservabilityManager(cfg)
    set_observability(mgr)
    return mgr


@pytest.fixture
def obs(tmp_path):
    mgr = make_manager(str(tmp_path / "obs.db"))
    observability.instrument_openai()
    observability.instrument_agents()
    yield mgr
    mgr.flush()
    mgr.shutdown()
    mgr.storage.close()
    set_observability(None)


@pytest.fixture
def obs_factory(tmp_path):
    made = []

    def factory(**overrides):
        mgr = make_manager(str(tmp_path / "obs.db"), **overrides)
        observability.instrument_openai()
        observability.instrument_agents()
        made.append(mgr)
        return mgr
    yield factory
    for m in made:
        m.shutdown()
        m.storage.close()
    set_observability(None)
