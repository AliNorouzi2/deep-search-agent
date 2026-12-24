"""LLM call monitoring.

Two layers:

1. `LLMCall` - a provider-agnostic context manager any integration can use::

       with obs_llm_call(provider="my-provider", model="m") as call:
           resp = client.generate(...)
           call.set_usage(input_tokens=..., output_tokens=..., source="actual")
           call.set_response_text(resp.text)

2. `instrument_openai()` - patches the OpenAI SDK (which this project uses to
   talk to Ollama's OpenAI-compatible endpoint) so EVERY
   `client.chat.completions.create(...)` call is recorded automatically,
   without touching agent code.

Token counts: taken from the response `usage` block when the server returns
it (Ollama does for non-streaming calls) -> token_source="actual". If usage is
missing, counts are stored as NULL, unless OBS_ESTIMATE_TOKENS=true, in which
case a chars/token heuristic is stored with token_source="estimated".

Retries: the OpenAI SDK retries internally (max_retries=2 by default). We count
real HTTP attempts with an httpx request hook, so retry_count = attempts - 1
is measured, not guessed.
"""
from __future__ import annotations

import contextvars
import functools
import logging
import time
from typing import Any, Callable, Dict, Iterable, List, Optional
from urllib.parse import urlparse

from .config import get_config
from .errors import classify_exception, qualified_type
from .schemas import EventType, LLMCallRecord, SpanKind, Status, new_id

logger = logging.getLogger("observability.llm")

# attempts counter for the LLM call currently executing in this context
_attempts: "contextvars.ContextVar[Optional[LLMCall]]" = contextvars.ContextVar("obs_llm_attempts", default=None)

LOCAL_PROVIDERS = {"ollama"}


def estimate_tokens(text: Optional[str], chars_per_token: float = 4.0) -> Optional[int]:
    """Rough heuristic (~4 chars/token for English). ALWAYS flagged as estimated."""
    if text is None:
        return None
    if not text:
        return 0
    return max(1, int(round(len(text) / max(chars_per_token, 0.1))))


def _messages_text(messages: Any) -> str:
    parts: List[str] = []
    try:
        for m in messages or []:
            content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):  # multi-part content
                for p in content:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        parts.append(p["text"])
    except Exception:
        pass
    return "\n".join(parts)


class LLMCall:
    """Provider-agnostic recorder for one LLM request."""

    def __init__(self, manager, provider: str, model: Optional[str], streaming: bool = False,
                 max_tokens: Optional[int] = None, prompt_text: Optional[str] = None):
        self.manager = manager
        self.config = manager.config if manager else get_config()
        self.record = LLMCallRecord(
            call_id=new_id(), trace_id="", span_id="", agent_name=None, provider=provider,
            model=model, request_time=time.time(), streaming=streaming, max_tokens=max_tokens,
        )
        self._prompt_text = prompt_text
        self._response_text: Optional[str] = None
        self._t0 = time.perf_counter()
        self._usage_set = False
        self.attempts = 0
        self.span = None
        self._token = None
        self._finished = False

    # -------------------------------------------------------------- lifecycle
    def start(self) -> "LLMCall":
        self._t0 = time.perf_counter()
        self.record.request_time = time.time()
        if self._prompt_text is not None:
            self.record.prompt_chars = len(self._prompt_text)
        m = self.manager
        if m is not None and m.enabled:
            # LLM spans are leaves -> detached (never become the current span)
            self.span = m.start_detached_span(
                f"llm.{self.record.provider}", SpanKind.LLM, operation="chat.completions",
                attributes={"model": self.record.model, "provider": self.record.provider,
                            "streaming": self.record.streaming},
            )
            if self.span is not None:
                self.record.trace_id = self.span.trace_id
                self.record.span_id = self.span.span_id
                self.record.agent_name = self.span.agent_name
                m.event(EventType.LLM_REQUEST_STARTED, span=self.span, model=self.record.model,
                        provider=self.record.provider)
        self._token = _attempts.set(self)
        return self

    def on_http_attempt(self) -> None:
        self.attempts += 1
        if self.attempts > 1 and self.manager is not None and self.span is not None:
            self.manager.event(EventType.RETRY_INITIATED, span=self.span, attempt=self.attempts,
                               model=self.record.model)

    def mark_first_token(self) -> None:
        if self.record.ttft_ms is None:
            self.record.ttft_ms = round((time.perf_counter() - self._t0) * 1000.0, 3)

    def set_usage(self, input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
                  total_tokens: Optional[int] = None, source: str = "actual") -> None:
        if input_tokens is None and output_tokens is None and total_tokens is None:
            return
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        self.record.input_tokens, self.record.output_tokens, self.record.total_tokens = (
            input_tokens, output_tokens, total_tokens)
        self.record.token_source = source
        self._usage_set = True

    def set_response_text(self, text: Optional[str]) -> None:
        self._response_text = text
        self.record.response_chars = len(text) if text is not None else None

    def set_finish_reason(self, reason: Optional[str]) -> None:
        self.record.finish_reason = reason

    def finish(self, exc: Optional[BaseException] = None) -> None:
        if self._finished:
            return
        self._finished = True
        if self._token is not None:
            try:
                _attempts.reset(self._token)
            except ValueError:
                _attempts.set(None)
            self._token = None
        rec = self.record
        rec.response_time = time.time()
        rec.latency_ms = round((time.perf_counter() - self._t0) * 1000.0, 3)
        rec.retry_count = max(0, self.attempts - 1)
        if exc is None:
            rec.status = Status.COMPLETED
        else:
            rec.status = classify_exception(exc)
            rec.error_type = qualified_type(exc)
        if not self._usage_set and self.config.estimate_tokens and exc is None:
            cpt = self.config.chars_per_token
            self.set_usage(estimate_tokens(self._prompt_text, cpt),
                           estimate_tokens(self._response_text, cpt), None, source="estimated")
        rec.cost_estimate = self._cost()
        if self.config.store_payloads and self.manager is not None:
            red = self.manager.redactor
            rec.prompt_payload = red.text(self._prompt_text, self.config.payload_max_chars)
            rec.response_payload = red.text(self._response_text, self.config.payload_max_chars)
        m = self.manager
        if m is None or not m.enabled:
            return
        try:
            if self.span is not None:
                self.span.set_attribute("retry_count", rec.retry_count)
                self.span.set_attribute("input_tokens", rec.input_tokens)
                self.span.set_attribute("output_tokens", rec.output_tokens)
                self.span.set_attribute("token_source", rec.token_source)
                if rec.ttft_ms is not None:
                    self.span.set_attribute("ttft_ms", rec.ttft_ms)
            m.record_llm_call(rec, llm_span=self.span)
            if exc is None:
                m.event(EventType.LLM_RESPONSE_RECEIVED, span=self.span, latency_ms=rec.latency_ms,
                        output_tokens=rec.output_tokens, token_source=rec.token_source)
            else:
                m.event(EventType.LLM_REQUEST_FAILED, span=self.span, error_type=rec.error_type,
                        retries=rec.retry_count)
            if exc is not None:
                m.record_error(exc, self.span, retry_count=rec.retry_count)
            m.end_detached_span(self.span, exc)
        except Exception as e:
            m._internal_error("llm finish", e)

    def _cost(self) -> Optional[float]:
        rec = self.record
        if rec.provider in LOCAL_PROVIDERS:
            return 0.0
        prices = self.config.prices_per_1k.get(f"{rec.provider}/{rec.model}") or self.config.prices_per_1k.get(rec.provider)
        if not prices or rec.input_tokens is None or rec.output_tokens is None:
            return None
        return round(rec.input_tokens / 1000 * prices[0] + rec.output_tokens / 1000 * prices[1], 6)

    # context-manager sugar
    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        try:
            self.finish(exc)
        except Exception:
            pass
        return False


def obs_llm_call(provider: str, model: Optional[str] = None, streaming: bool = False,
                 max_tokens: Optional[int] = None, prompt_text: Optional[str] = None) -> LLMCall:
    from .manager import get_observability
    return LLMCall(get_observability(), provider, model, streaming, max_tokens, prompt_text)


# ======================================================== provider detection
_provider_detectors: List[Callable[[str], Optional[str]]] = []


def register_provider_detector(fn: Callable[[str], Optional[str]]) -> None:
    """Add a function base_url -> provider name (or None) for new backends."""
    _provider_detectors.insert(0, fn)


def detect_provider(base_url: Any) -> str:
    url = str(base_url or "")
    for fn in _provider_detectors:
        try:
            name = fn(url)
            if name:
                return name
        except Exception:
            continue
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.port == 11434 or "ollama" in host:
        return "ollama"
    if host.endswith("openai.com"):
        return "openai"
    if host.endswith("openrouter.ai"):
        return "openrouter"
    return host or "unknown"


# ====================================================== OpenAI SDK patching
_PATCHED_ATTR = "__obs_patched__"


def _ensure_attempt_hook(openai_client: Any) -> None:
    """Install (once per client) an httpx request hook counting real attempts."""
    http = getattr(openai_client, "_client", None)
    hooks = getattr(http, "event_hooks", None)
    if hooks is None or getattr(http, "__obs_hooked__", False):
        return

    def _on_request(request):
        call = _attempts.get()
        if call is not None:
            call.on_http_attempt()

    async def _on_request_async(request):
        _on_request(request)

    try:
        is_async = "Async" in type(http).__name__
        req_hooks = list(hooks.get("request", []))
        req_hooks.append(_on_request_async if is_async else _on_request)
        hooks["request"] = req_hooks
        http.event_hooks = hooks
        setattr(http, "__obs_hooked__", True)
    except Exception:
        pass


def _usage_from(obj: Any):
    usage = getattr(obj, "usage", None)
    if usage is None:
        return None
    return (getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None),
            getattr(usage, "total_tokens", None))


def _record_response(call: LLMCall, resp: Any) -> None:
    try:
        u = _usage_from(resp)
        if u:
            call.set_usage(*u, source="actual")
        choices = getattr(resp, "choices", None) or []
        if choices:
            msg = getattr(choices[0], "message", None)
            call.set_response_text(getattr(msg, "content", None))
            call.set_finish_reason(getattr(choices[0], "finish_reason", None))
    except Exception:
        pass


class _MonitoredStream:
    """Transparent proxy over an OpenAI Stream that records TTFT/usage on completion."""

    def __init__(self, stream: Any, call: LLMCall):
        self._stream = stream
        self._call = call
        self._chunks: List[str] = []

    def __iter__(self):
        try:
            for chunk in self._stream:
                self._observe(chunk)
                yield chunk
        except BaseException as e:
            self._call.finish(e)
            raise
        self._finalize()

    def _observe(self, chunk: Any) -> None:
        try:
            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None)
                if text:
                    self._call.mark_first_token()
                    self._chunks.append(text)
                if getattr(choices[0], "finish_reason", None):
                    self._call.set_finish_reason(choices[0].finish_reason)
            u = _usage_from(chunk)
            if u and any(v is not None for v in u):
                self._call.set_usage(*u, source="actual")
        except Exception:
            pass

    def _finalize(self):
        self._call.set_response_text("".join(self._chunks))
        self._call.finish(None)

    def close(self):
        try:
            if hasattr(self._stream, "close"):
                self._stream.close()
        finally:
            if not self._call._finished:
                self._finalize()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __getattr__(self, item):
        return getattr(self._stream, item)


def _wrap_create(original: Callable) -> Callable:
    @functools.wraps(original)
    def create(self, *args, **kwargs):
        from .manager import get_observability
        obs = get_observability()
        if not obs.enabled:
            return original(self, *args, **kwargs)
        call = None
        try:
            openai_client = getattr(self, "_client", None)
            _ensure_attempt_hook(openai_client)
            max_tokens = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
            call = LLMCall(
                obs, provider=detect_provider(getattr(openai_client, "base_url", "")),
                model=kwargs.get("model"), streaming=bool(kwargs.get("stream")),
                max_tokens=max_tokens if isinstance(max_tokens, int) else None,
                prompt_text=_messages_text(kwargs.get("messages")),
            ).start()
        except Exception as e:
            obs._internal_error("llm start", e)
            call = None
        try:
            resp = original(self, *args, **kwargs)
        except BaseException as e:
            if call is not None:
                call.finish(e)
            raise
        if call is None:
            return resp
        if kwargs.get("stream"):
            # detach the attempt counter from the caller's context now; the stream
            # is consumed later.
            if call._token is not None:
                try:
                    _attempts.reset(call._token)
                except ValueError:
                    pass
                call._token = None
            return _MonitoredStream(resp, call)
        _record_response(call, resp)
        call.finish(None)
        return resp

    setattr(create, _PATCHED_ATTR, True)
    return create


def _wrap_create_async(original: Callable) -> Callable:
    @functools.wraps(original)
    async def create(self, *args, **kwargs):
        from .manager import get_observability
        obs = get_observability()
        if not obs.enabled or kwargs.get("stream"):
            # async streaming is not used by this project; pass through untouched
            return await original(self, *args, **kwargs)
        call = None
        try:
            openai_client = getattr(self, "_client", None)
            _ensure_attempt_hook(openai_client)
            call = LLMCall(obs, detect_provider(getattr(openai_client, "base_url", "")), kwargs.get("model"),
                           False, kwargs.get("max_tokens"), _messages_text(kwargs.get("messages"))).start()
        except Exception as e:
            obs._internal_error("llm start", e)
        try:
            resp = await original(self, *args, **kwargs)
        except BaseException as e:
            if call is not None:
                call.finish(e)
            raise
        if call is not None:
            _record_response(call, resp)
            call.finish(None)
        return resp

    setattr(create, _PATCHED_ATTR, True)
    return create


def instrument_openai() -> bool:
    """Patch `openai` chat completions (sync + async). Idempotent.
    Returns False when the SDK is not installed or has an unexpected layout."""
    try:
        from openai.resources.chat import completions as mod
    except Exception:
        return False
    ok = False
    for cls_name, wrapper in (("Completions", _wrap_create), ("AsyncCompletions", _wrap_create_async)):
        cls = getattr(mod, cls_name, None)
        if cls is None or not hasattr(cls, "create"):
            continue
        current = cls.create
        if getattr(current, _PATCHED_ATTR, False):
            ok = True
            continue
        cls.create = wrapper(current)
        ok = True
    return ok


def uninstrument_openai() -> None:
    try:
        from openai.resources.chat import completions as mod
    except Exception:
        return
    for cls_name in ("Completions", "AsyncCompletions"):
        cls = getattr(mod, cls_name, None)
        if cls is not None and getattr(cls.create, _PATCHED_ATTR, False):
            cls.create = cls.create.__wrapped__
