"""Exporters: JSON trace dump, CSV metrics, OpenTelemetry (OTLP/JSON) trace."""
from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional

from .storage import Storage

_OTEL_STATUS = {"completed": 1, "failed": 2, "timed_out": 2, "cancelled": 2, "running": 0}
_OTEL_KIND = {"llm": 3, "tool": 3, "workflow": 1, "agent": 1, "operation": 1}  # CLIENT=3, INTERNAL=1


def _loads(v: Optional[str]) -> Any:
    if not v:
        return {}
    try:
        return json.loads(v)
    except Exception:
        return {"raw": v}


def export_trace(storage: Storage, trace_id: str) -> Optional[Dict[str, Any]]:
    trace = storage.get_trace(trace_id)
    if trace is None:
        return None
    spans = storage.get_spans(trace_id)
    for s in spans:
        s["attributes"] = _loads(s.get("attributes"))
    trace = dict(trace, attributes=_loads(trace.get("attributes")))
    return {
        "trace": trace,
        "spans": spans,
        "llm_calls": storage.get_llm_calls_for_trace(trace_id),
        "events": [dict(e, attributes=_loads(e.get("attributes"))) for e in storage.get_events_for_trace(trace_id)],
        "errors": storage.get_errors_for_trace(trace_id),
    }


def export_trace_json(storage: Storage, trace_id: str) -> Optional[str]:
    data = export_trace(storage, trace_id)
    return None if data is None else json.dumps(data, indent=2, default=str, ensure_ascii=False)


def rows_to_csv(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue()


def _attr(key: str, value: Any) -> Dict[str, Any]:
    if isinstance(value, bool):
        v = {"boolValue": value}
    elif isinstance(value, int):
        v = {"intValue": str(value)}
    elif isinstance(value, float):
        v = {"doubleValue": value}
    else:
        v = {"stringValue": "" if value is None else str(value)}
    return {"key": key, "value": v}


def export_trace_otlp(storage: Storage, trace_id: str, service_name: str = "deep-search-agent") -> Optional[Dict[str, Any]]:
    """OTLP/JSON (ExportTraceServiceRequest) - POST it to any collector's /v1/traces."""
    data = export_trace(storage, trace_id)
    if data is None:
        return None
    sid = lambda s: (s or "")[:16]  # OTel span ids are 8 bytes / 16 hex chars
    llm_by_span = {c["span_id"]: c for c in data["llm_calls"]}
    otel_spans = []
    for s in data["spans"]:
        attrs = [_attr("agent.name", s.get("agent_name")), _attr("span.kind", s["kind"]),
                 _attr("operation", s.get("operation")), _attr("thread", s.get("thread_name"))]
        attrs += [_attr(f"app.{k}", v) for k, v in (s.get("attributes") or {}).items()]
        llm = llm_by_span.get(s["span_id"])
        if llm:
            attrs += [_attr("gen_ai.system", llm["provider"]), _attr("gen_ai.request.model", llm["model"]),
                      _attr("gen_ai.usage.input_tokens", llm["input_tokens"]),
                      _attr("gen_ai.usage.output_tokens", llm["output_tokens"]),
                      _attr("gen_ai.usage.token_source", llm["token_source"])]
        end = s.get("end_time") or s["start_time"]
        otel_spans.append({
            "traceId": trace_id, "spanId": sid(s["span_id"]),
            "parentSpanId": sid(s.get("parent_span_id")) if s.get("parent_span_id") else "",
            "name": s["name"], "kind": _OTEL_KIND.get(s["kind"], 1),
            "startTimeUnixNano": str(int(s["start_time"] * 1e9)), "endTimeUnixNano": str(int(end * 1e9)),
            "attributes": attrs,
            "status": {"code": _OTEL_STATUS.get(s["status"], 0), "message": s.get("error_message") or ""},
        })
    return {"resourceSpans": [{
        "resource": {"attributes": [_attr("service.name", service_name)]},
        "scopeSpans": [{"scope": {"name": "deep-search-agent.observability", "version": "1"}, "spans": otel_spans}],
    }]}
