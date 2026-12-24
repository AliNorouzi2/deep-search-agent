"""Plain data records written by the observability layer.

These are deliberately framework-free dataclasses so other providers /
orchestrators can produce the same records later.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


class Status:
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"

    ALL = (RUNNING, COMPLETED, FAILED, CANCELLED, TIMED_OUT)
    TERMINAL_FAILURES = (FAILED, CANCELLED, TIMED_OUT)


class SpanKind:
    WORKFLOW = "workflow"   # a whole research / follow-up run (trace root)
    AGENT = "agent"         # one agent execution
    OPERATION = "operation" # internal step of an agent
    TOOL = "tool"           # external call: HTTP search, PDF download, PDF parse, TTS...
    LLM = "llm"             # one model request


class EventType:
    AGENT_STARTED = "agent_started"
    AGENT_COMPLETED = "agent_completed"
    AGENT_FAILED = "agent_failed"
    TOOL_INVOKED = "tool_invoked"
    TOOL_COMPLETED = "tool_completed"
    TOOL_FAILED = "tool_failed"
    LLM_REQUEST_STARTED = "llm_request_started"
    LLM_RESPONSE_RECEIVED = "llm_response_received"
    LLM_REQUEST_FAILED = "llm_request_failed"
    RETRY_INITIATED = "retry_initiated"
    TIMEOUT_OCCURRED = "timeout_occurred"
    CANCELLED = "cancelled"
    WORKFLOW_STARTED = "workflow_started"
    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"


def new_id() -> str:
    return uuid.uuid4().hex


def to_json(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except Exception:
        return json.dumps(str(value))


@dataclass
class SpanRecord:
    span_id: str
    trace_id: str
    parent_span_id: Optional[str]
    name: str
    kind: str
    agent_name: Optional[str]
    operation: Optional[str]
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    status: str = Status.RUNNING
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    thread_name: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["attributes"] = to_json(self.attributes)
        return d


@dataclass
class TraceRecord:
    trace_id: str
    name: str
    root_span_id: str
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    status: str = Status.RUNNING
    error_type: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["attributes"] = to_json(self.attributes)
        return d


@dataclass
class AgentExecutionRecord:
    execution_id: str          # == span_id of the agent span
    trace_id: str
    agent_name: str
    operation: str
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    status: str = Status.RUNNING
    llm_calls: int = 0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    tokens_estimated: bool = False  # True if ANY contributing count was estimated
    retries: int = 0
    failed_operations: int = 0

    def row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tokens_estimated"] = int(self.tokens_estimated)
        return d


@dataclass
class LLMCallRecord:
    call_id: str
    trace_id: str
    span_id: str
    agent_name: Optional[str]
    provider: str
    model: Optional[str]
    request_time: float
    response_time: Optional[float] = None
    latency_ms: Optional[float] = None
    ttft_ms: Optional[float] = None          # only for streaming calls
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    token_source: Optional[str] = None       # "actual" | "estimated" | None (unknown)
    status: str = Status.RUNNING
    error_type: Optional[str] = None
    retry_count: int = 0
    streaming: bool = False
    max_tokens: Optional[int] = None
    prompt_chars: Optional[int] = None
    response_chars: Optional[int] = None
    finish_reason: Optional[str] = None
    prompt_payload: Optional[str] = None     # only when OBS_STORE_PAYLOADS=true
    response_payload: Optional[str] = None
    cost_estimate: Optional[float] = None

    def row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["streaming"] = int(self.streaming)
        return d


@dataclass
class EventRecord:
    trace_id: Optional[str]
    span_id: Optional[str]
    ts: float
    event_type: str
    agent_name: Optional[str] = None
    message: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["attributes"] = to_json(self.attributes)
        return d


@dataclass
class ErrorRecord:
    error_id: str
    fingerprint: str
    trace_id: Optional[str]
    span_id: Optional[str]
    agent_name: Optional[str]
    operation: Optional[str]
    ts: float
    exc_type: str
    message: str
    stack: Optional[str]
    retry_count: int = 0
    handled: Optional[bool] = None  # filled when known (e.g. agent caught it itself)

    def row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["handled"] = None if self.handled is None else int(self.handled)
        return d
