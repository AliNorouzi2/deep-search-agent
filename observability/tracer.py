"""Hierarchical, thread-safe trace context.

The *current span* lives in a `contextvars.ContextVar`, so:
* every thread / asyncio task has its own isolated context (no global
  mutable "current trace"),
* nested `with` blocks automatically form parent -> child relationships,
* a new `threading.Thread` starts with an EMPTY context. Use
  `propagate(fn)` (or `ObservabilityManager.wrap_workflow`) to carry or
  create a trace inside a background thread.
"""
from __future__ import annotations

import contextvars
import threading
import time
from typing import Any, Callable, Dict, Optional

from .schemas import AgentExecutionRecord, SpanKind, SpanRecord, Status, TraceRecord, new_id

_current_span: "contextvars.ContextVar[Optional[ActiveSpan]]" = contextvars.ContextVar(
    "obs_current_span", default=None
)


class ActiveSpan:
    """In-memory handle of a running span. Children keep a reference to their
    parent so LLM usage can be rolled up to the owning agent / trace."""

    __slots__ = ("record", "parent", "trace", "execution", "_token", "_t0", "_lock",
                 "llm_calls", "input_tokens", "output_tokens", "total_tokens",
                 "tokens_estimated", "retries", "failed_operations", "errors", "handled_exc")

    def __init__(self, record: SpanRecord, parent: Optional["ActiveSpan"], trace: Optional[TraceRecord]):
        self.record = record
        self.parent = parent
        self.trace = trace  # only set on the root span
        self.execution: Optional[AgentExecutionRecord] = None
        self._token = None
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.llm_calls = 0
        self.input_tokens: Optional[int] = None
        self.output_tokens: Optional[int] = None
        self.total_tokens: Optional[int] = None
        self.tokens_estimated = False
        self.retries = 0
        self.failed_operations = 0
        self.errors = 0
        # exception the code caught itself but which means this span failed
        self.handled_exc: Optional[BaseException] = None

    # convenience accessors
    @property
    def span_id(self) -> str:
        return self.record.span_id

    @property
    def trace_id(self) -> str:
        return self.record.trace_id

    @property
    def agent_name(self) -> Optional[str]:
        return self.record.agent_name

    def set_attribute(self, key: str, value: Any) -> None:
        self.record.attributes[key] = value

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def root(self) -> "ActiveSpan":
        node = self
        while node.parent is not None:
            node = node.parent
        return node

    def nearest(self, kind: str) -> Optional["ActiveSpan"]:
        node: Optional[ActiveSpan] = self
        while node is not None:
            if node.record.kind == kind:
                return node
            node = node.parent
        return None

    def add_usage(self, input_tokens: Optional[int], output_tokens: Optional[int],
                  total_tokens: Optional[int], estimated: bool, retries: int) -> None:
        with self._lock:
            self.llm_calls += 1
            self.retries += retries
            for attr, val in (("input_tokens", input_tokens), ("output_tokens", output_tokens),
                              ("total_tokens", total_tokens)):
                if val is not None:
                    setattr(self, attr, (getattr(self, attr) or 0) + int(val))
            if estimated and (input_tokens is not None or output_tokens is not None):
                self.tokens_estimated = True

    def add_failure(self) -> None:
        with self._lock:
            self.failed_operations += 1


def current_span() -> Optional[ActiveSpan]:
    return _current_span.get()


def current_trace_id() -> Optional[str]:
    span = _current_span.get()
    return span.trace_id if span else None


def create_span(name: str, kind: str, agent_name: Optional[str], operation: Optional[str],
                attributes: Optional[Dict[str, Any]] = None, new_trace: bool = False) -> ActiveSpan:
    parent = None if new_trace else _current_span.get()
    now = time.time()
    span_id = new_id()
    if parent is None:
        trace_id = new_id()
        trace = TraceRecord(trace_id=trace_id, name=name, root_span_id=span_id, start_time=now,
                            attributes=dict(attributes or {}))
    else:
        trace_id = parent.trace_id
        trace = None
    if agent_name is None and parent is not None:
        agent_name = parent.agent_name
    record = SpanRecord(
        span_id=span_id, trace_id=trace_id, parent_span_id=parent.span_id if parent else None,
        name=name, kind=kind, agent_name=agent_name, operation=operation or name,
        start_time=now, thread_name=threading.current_thread().name,
        attributes=dict(attributes or {}),
    )
    span = ActiveSpan(record, parent, trace)
    if kind == SpanKind.AGENT:
        span.execution = AgentExecutionRecord(
            execution_id=span_id, trace_id=trace_id, agent_name=agent_name or name,
            operation=operation or name, start_time=now,
        )
    return span


def activate(span: ActiveSpan) -> None:
    span._token = _current_span.set(span)


def deactivate(span: ActiveSpan) -> None:
    if span._token is not None:
        try:
            _current_span.reset(span._token)
        except ValueError:
            # Token created in another context (e.g. span closed in a different
            # thread). Fall back to restoring the parent explicitly.
            _current_span.set(span.parent)
        span._token = None


def finish(span: ActiveSpan, status: str, error_type: Optional[str] = None,
           error_message: Optional[str] = None) -> None:
    rec = span.record
    rec.end_time = time.time()
    rec.duration_ms = round(span.elapsed_ms(), 3)
    rec.status = status
    rec.error_type = error_type
    rec.error_message = error_message
    if span.execution is not None:
        ex = span.execution
        ex.end_time, ex.duration_ms, ex.status = rec.end_time, rec.duration_ms, status
        ex.llm_calls, ex.retries, ex.failed_operations = span.llm_calls, span.retries, span.failed_operations
        ex.input_tokens, ex.output_tokens, ex.total_tokens = span.input_tokens, span.output_tokens, span.total_tokens
        ex.tokens_estimated = span.tokens_estimated
    if span.trace is not None:
        tr = span.trace
        tr.end_time, tr.duration_ms, tr.status, tr.error_type = rec.end_time, rec.duration_ms, status, error_type
        tr.attributes.update({
            "llm_calls": span.llm_calls, "input_tokens": span.input_tokens,
            "output_tokens": span.output_tokens, "total_tokens": span.total_tokens,
            "tokens_estimated": span.tokens_estimated, "retries": span.retries,
            "failed_operations": span.failed_operations,
        })


def propagate(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Return a callable that runs `fn` inside a copy of the *caller's* context,
    so spans created inside a new thread become children of the current span."""
    ctx = contextvars.copy_context()

    def runner(*args, **kwargs):
        return ctx.run(fn, *args, **kwargs)

    runner.__name__ = getattr(fn, "__name__", "propagated")
    return runner
