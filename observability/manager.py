"""ObservabilityManager - the single entry point used by the app and agents.

Usage::

    from observability import get_observability
    obs = get_observability()

    with obs.trace("research_workflow", attributes={"effort": "Low"}):
        with obs.agent("Planner", "select_source"):
            ...                      # LLM calls inside are recorded automatically
        with obs.tool("arxiv_search"):
            ...

All monitoring internals are wrapped so a failure inside the observability
layer is logged and swallowed, while exceptions raised by *your* code are
re-raised unchanged.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from . import tracer as T
from .collector import Collector
from .config import ObservabilityConfig, get_config
from .errors import classify_exception, fingerprint, qualified_type, safe_message, safe_stack
from .redaction import Redactor
from .schemas import (ErrorRecord, EventRecord, EventType, LLMCallRecord, SpanKind, Status, new_id)
from .storage import Storage

logger = logging.getLogger("observability")

_START_EVENTS = {
    SpanKind.WORKFLOW: EventType.WORKFLOW_STARTED,
    SpanKind.AGENT: EventType.AGENT_STARTED,
    SpanKind.TOOL: EventType.TOOL_INVOKED,
}
_END_EVENTS = {
    SpanKind.WORKFLOW: (EventType.WORKFLOW_COMPLETED, EventType.WORKFLOW_FAILED),
    SpanKind.AGENT: (EventType.AGENT_COMPLETED, EventType.AGENT_FAILED),
    SpanKind.TOOL: (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED),
}


class _NoopSpan:
    span_id = trace_id = agent_name = None

    def set_attribute(self, *_a, **_k):
        pass


class SpanContext:
    """Context manager AND decorator for one span."""

    def __init__(self, manager: "ObservabilityManager", name: str, kind: str,
                 agent_name: Optional[str] = None, operation: Optional[str] = None,
                 attributes: Optional[Dict[str, Any]] = None, new_trace: bool = False):
        self.manager = manager
        self.args = (name, kind, agent_name, operation, attributes, new_trace)
        self.span: Optional[T.ActiveSpan] = None

    def __enter__(self):
        if not self.manager.enabled:
            return _NoopSpan()
        try:
            self.span = self.manager._start(*self.args)
            return self.span
        except Exception as e:  # monitoring must never break the caller
            self.manager._internal_error("span start", e)
            self.span = None
            return _NoopSpan()

    def __exit__(self, exc_type, exc, tb):
        if self.span is not None:
            try:
                self.manager._end(self.span, exc)
            except Exception as e:
                self.manager._internal_error("span end", e)
        return False  # never suppress the caller's exception

    def __call__(self, fn: Callable) -> Callable:
        name, kind, agent_name, operation, attributes, new_trace = self.args

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with SpanContext(self.manager, name, kind, agent_name, operation, attributes, new_trace):
                return fn(*args, **kwargs)
        return wrapper


class ObservabilityManager:
    def __init__(self, config: Optional[ObservabilityConfig] = None, storage: Optional[Storage] = None):
        self.config = config or get_config()
        self.enabled = self.config.enabled
        self.redactor = Redactor(self.config.extra_redact_patterns)
        self.storage = storage or Storage(self.config.db_path)
        self.collector = Collector(
            self.storage,
            flush_interval_s=self.config.flush_interval_s,
            batch_size=self.config.batch_size,
            queue_max_size=self.config.queue_max_size,
            maintenance=self.run_retention,
            maintenance_interval_s=self.config.cleanup_interval_s,
        )
        self.internal_errors = 0
        if self.enabled:
            try:
                self.storage.initialize()
                self.collector.start()
            except Exception as e:
                self._internal_error("initialization", e)

    # =============================================================== span API
    def trace(self, name: str, attributes: Optional[Dict[str, Any]] = None, new_trace: bool = False) -> SpanContext:
        """Workflow-level span. Becomes a trace root when no span is active."""
        return SpanContext(self, name, SpanKind.WORKFLOW, None, name, attributes, new_trace)

    def agent(self, agent_name: str, operation: str, attributes: Optional[Dict[str, Any]] = None) -> SpanContext:
        """One agent execution (gets its own row in agent_executions)."""
        return SpanContext(self, f"{agent_name}.{operation}", SpanKind.AGENT, agent_name, operation, attributes)

    def tool(self, name: str, attributes: Optional[Dict[str, Any]] = None, agent_name: Optional[str] = None) -> SpanContext:
        """External tool call (HTTP search, download, PDF parsing, TTS ...)."""
        return SpanContext(self, name, SpanKind.TOOL, agent_name, name, attributes)

    def span(self, name: str, kind: str = SpanKind.OPERATION, attributes: Optional[Dict[str, Any]] = None) -> SpanContext:
        return SpanContext(self, name, kind, None, name, attributes)

    def wrap_workflow(self, fn: Callable, name: str, attributes: Optional[Dict[str, Any]] = None) -> Callable:
        """Wrap a thread target so it runs inside its own, isolated trace."""
        @functools.wraps(fn)
        def runner(*args, **kwargs):
            with self.trace(name, attributes=attributes, new_trace=True):
                return fn(*args, **kwargs)
        return runner

    @staticmethod
    def propagate(fn: Callable) -> Callable:
        return T.propagate(fn)

    @staticmethod
    def current_span():
        return T.current_span()

    @staticmethod
    def current_trace_id() -> Optional[str]:
        return T.current_trace_id()

    # ============================================================= events API
    def event(self, event_type: str, message: Optional[str] = None, span: Optional[T.ActiveSpan] = None,
              **attributes: Any) -> None:
        if not self.enabled:
            return
        try:
            span = span or T.current_span()
            rec = EventRecord(
                trace_id=span.trace_id if span else None, span_id=span.span_id if span else None,
                ts=time.time(), event_type=event_type, agent_name=span.agent_name if span else None,
                message=self.redactor.text(message, max_chars=500) if message else None,
                attributes=self.redactor.mapping(attributes) if attributes else {},
            )
            self.collector.submit("events", rec.row())
        except Exception as e:
            self._internal_error("event", e)

    def record_error(self, exc: BaseException, span: Optional[T.ActiveSpan] = None,
                     retry_count: int = 0, handled: Optional[bool] = None) -> None:
        """Record an exception once (even if it propagates through many spans)."""
        if not self.enabled or getattr(exc, "__obs_recorded__", False):
            return
        try:
            try:
                setattr(exc, "__obs_recorded__", True)
            except Exception:
                pass
            span = span or T.current_span()
            agent = span.agent_name if span else None
            op = span.record.operation if span else None
            fp = fingerprint(exc, agent, op)
            msg = safe_message(exc, self.redactor)
            rec = ErrorRecord(
                error_id=new_id(), fingerprint=fp, trace_id=span.trace_id if span else None,
                span_id=span.span_id if span else None, agent_name=agent, operation=op, ts=time.time(),
                exc_type=qualified_type(exc), message=msg,
                stack=safe_stack(exc, self.redactor, self.config.max_stack_chars),
                retry_count=retry_count, handled=handled,
            )
            self.collector.submit("errors", rec.row())
            self.collector.submit("error_groups", {
                "fingerprint": fp, "exc_type": rec.exc_type, "sample_message": msg[:300],
                "agent_name": agent, "operation": op, "ts": rec.ts, "trace_id": rec.trace_id,
            })
        except Exception as e:
            self._internal_error("record_error", e)

    # ================================================================ LLM API
    def record_llm_call(self, call: LLMCallRecord, llm_span: Optional[T.ActiveSpan] = None) -> None:
        """Persist one LLM call and roll its usage up to the owning agent + trace."""
        if not self.enabled:
            return
        try:
            self.collector.submit("llm_calls", call.row())
            span = llm_span or T.current_span()
            if span is None:
                return
            estimated = call.token_source == "estimated"
            targets = []
            agent_span = span.nearest(SpanKind.AGENT)
            if agent_span is not None:
                targets.append(agent_span)
            root = span.root()
            if root not in targets:
                targets.append(root)
            for t in targets:
                t.add_usage(call.input_tokens, call.output_tokens, call.total_tokens, estimated, call.retry_count)
        except Exception as e:
            self._internal_error("record_llm_call", e)

    # ======================================================= detached spans
    def start_detached_span(self, name: str, kind: str, agent_name: Optional[str] = None,
                            operation: Optional[str] = None, attributes: Optional[Dict[str, Any]] = None):
        """Start a child span WITHOUT making it the current span. Used for
        leaf work whose end is not lexically scoped (e.g. streamed LLM
        responses consumed later by the caller). Returns None when disabled."""
        if not self.enabled:
            return None
        try:
            return self._start(name, kind, agent_name, operation, attributes, False, activate=False)
        except Exception as e:
            self._internal_error("detached span start", e)
            return None

    def end_detached_span(self, span, exc: Optional[BaseException] = None) -> None:
        if span is None:
            return
        try:
            self._end(span, exc)
        except Exception as e:
            self._internal_error("detached span end", e)

    # ============================================================== retention
    def run_retention(self) -> Dict[str, int]:
        return self.storage.rollup_and_cleanup(self.config.retention_days, self.config.rollup_retention_days)

    def flush(self, timeout: float = 5.0) -> bool:
        return self.collector.flush(timeout)

    def shutdown(self) -> None:
        self.collector.stop()

    # ============================================================== internals
    def _start(self, name, kind, agent_name, operation, attributes, new_trace, activate: bool = True) -> T.ActiveSpan:
        attrs = self.redactor.mapping(attributes) if attributes else None
        span = T.create_span(name, kind, agent_name, operation, attrs, new_trace=new_trace)
        if activate:
            T.activate(span)
        # Persist "running" rows for long-lived spans so in-flight work is visible.
        if span.trace is not None:
            self.collector.submit("traces", span.trace.row())
        if kind in (SpanKind.WORKFLOW, SpanKind.AGENT):
            self.collector.submit("spans", span.record.row())
        if span.execution is not None:
            self.collector.submit("agent_executions", span.execution.row())
        if kind in _START_EVENTS:
            self.event(_START_EVENTS[kind], span=span, name=name)
        return span

    def mark_failed(self, exc: BaseException, span: Optional[T.ActiveSpan] = None) -> None:
        """Mark a span as failed for an exception the application caught and
        handled itself (e.g. stored in a result box instead of raised).
        Existing error handling is untouched; only the recorded status changes."""
        if not self.enabled:
            return
        try:
            span = span or T.current_span()
            if span is None:
                return
            span.handled_exc = exc
            self.record_error(exc, span, handled=True)
        except Exception as e:
            self._internal_error("mark_failed", e)

    def _end(self, span: T.ActiveSpan, exc: Optional[BaseException]) -> None:
        try:
            if exc is None and span.handled_exc is not None:
                exc = span.handled_exc
            if exc is None:
                status, etype, emsg = Status.COMPLETED, None, None
            else:
                status = classify_exception(exc)
                etype, emsg = qualified_type(exc), safe_message(exc, self.redactor, 500)
                self.record_error(exc, span)
                # count the failure on the owning agent (and the trace root)
                parent_agent = span.parent.nearest(SpanKind.AGENT) if span.parent else None
                for target in {id(x): x for x in (parent_agent, span.root()) if x is not None and x is not span}.values():
                    target.add_failure()
                if status == Status.TIMED_OUT:
                    self.event(EventType.TIMEOUT_OCCURRED, span=span, error_type=etype)
                elif status == Status.CANCELLED:
                    self.event(EventType.CANCELLED, span=span, error_type=etype)
            T.finish(span, status, etype, emsg)
            self.collector.submit("spans", span.record.row())
            if span.execution is not None:
                self.collector.submit("agent_executions", span.execution.row())
            if span.trace is not None:
                self.collector.submit("traces", span.trace.row())
            if span.record.kind in _END_EVENTS:
                ok_evt, fail_evt = _END_EVENTS[span.record.kind]
                self.event(ok_evt if status == Status.COMPLETED else fail_evt, span=span,
                           duration_ms=span.record.duration_ms, status=status)
        finally:
            T.deactivate(span)

    def _internal_error(self, where: str, exc: BaseException) -> None:
        self.internal_errors += 1
        if self.internal_errors <= 5 or self.internal_errors % 100 == 0:
            logger.warning("observability internal error in %s: %s: %s", where, type(exc).__name__, exc)


# ---------------------------------------------------------------- singleton
_manager: Optional[ObservabilityManager] = None
_manager_lock = threading.Lock()


def get_observability() -> ObservabilityManager:
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = ObservabilityManager()
    return _manager


def set_observability(manager: Optional[ObservabilityManager]) -> None:
    """Replace the process-wide manager (used by tests)."""
    global _manager
    with _manager_lock:
        if _manager is not None and _manager is not manager:
            try:
                _manager.shutdown()
            except Exception:
                pass
        _manager = manager
