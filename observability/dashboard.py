"""Streamlit monitoring dashboard. Reads ONLY persisted, recorded data.

Every query is indexed, time-bounded, LIMITed and cached for a few seconds,
so the dashboard stays cheap on the Streamlit UI thread.
"""
from __future__ import annotations

import html
import json
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st

from .config import get_config
from .exporters import export_trace_json, export_trace_otlp, rows_to_csv
from .metrics import MetricsService, bottleneck, build_span_tree
from .storage import EphemeralStorage

SECTIONS = ["Overview", "Executions", "Trace Explorer", "LLM Analytics", "Errors", "History"]
RANGES = {"Last hour": 3600, "Last 24 hours": 86400, "Last 7 days": 7 * 86400,
          "Last 30 days": 30 * 86400, "All time": None}
STATUS_ICON = {"completed": "✅", "failed": "❌", "timed_out": "⏱️", "cancelled": "🚫", "running": "⏳"}
KIND_COLOR = {"workflow": "#5b6cff", "agent": "#2e7d32", "operation": "#8d8d8d", "tool": "#ef6c00", "llm": "#c62828"}
CACHE_TTL = 5


# ------------------------------------------------------------------ helpers
def _store(db_path: str) -> EphemeralStorage:
    return EphemeralStorage(db_path)


def _fmt_ts(ts: Optional[float]) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "—"


def _fmt_ms(ms: Optional[float]) -> str:
    if ms is None:
        return "—"
    return f"{ms:,.0f} ms" if ms < 10_000 else f"{ms / 1000:,.1f} s"


def _fmt_pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _fmt_int(v: Optional[int]) -> str:
    return "—" if v is None else f"{v:,}"


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _q(db_path: str, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    return _store(db_path).query(sql, params)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _metrics(db_path: str, kind: str, since: Optional[float]) -> Any:
    svc = MetricsService(_store(db_path))
    if kind == "exec":
        return svc.execution_metrics(since)
    if kind == "workflow":
        return svc.workflow_metrics(since)
    if kind == "llm":
        return svc.llm_metrics(since)
    if kind == "rel":
        return svc.reliability_metrics(since)
    if kind == "agents":
        return svc.per_agent(since)
    if kind == "anomalies":
        return svc.slow_span_anomalies(since)
    raise ValueError(kind)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _timeseries(db_path: str, since: float, bucket_s: int) -> List[Dict[str, Any]]:
    return MetricsService(_store(db_path)).timeseries(since, bucket_s=bucket_s)


def _since(label: str) -> Optional[float]:
    span = RANGES[label]
    return None if span is None else time.time() - span


def _empty(msg: str = "No monitoring data recorded yet. Run a research query and come back.") -> None:
    st.info(msg)


def _open_trace(trace_id: str) -> None:
    st.session_state["obs_trace_input"] = trace_id
    st.session_state["obs_trace_pick"] = ""
    st.session_state["obs_section"] = "Trace Explorer"


# ----------------------------------------------------------------- sections
def _overview(db: str, since: Optional[float]) -> None:
    ex = _metrics(db, "exec", since)
    llm = _metrics(db, "llm", since)
    wf = _metrics(db, "workflow", since)
    if ex["total_executions"] == 0 and llm["total_requests"] == 0 and wf["total_traces"] == 0:
        _empty()
        return
    c = st.columns(4)
    c[0].metric("Agent executions", _fmt_int(ex["total_executions"]),
                help=f"{ex['running']} still running" if ex["running"] else None)
    c[1].metric("Success rate", _fmt_pct(ex["success_rate"]))
    c[2].metric("Failure rate", _fmt_pct(ex["failure_rate"]))
    c[3].metric("Avg execution time", _fmt_ms(ex["avg_duration_ms"]))
    c = st.columns(4)
    c[0].metric("LLM calls", _fmt_int(llm["total_requests"]))
    ta = llm["tokens_actual"]
    c[1].metric("Tokens (reported by model)", _fmt_int(ta["total"]),
                help=f"Measured on {ta['requests']} of {llm['total_requests']} calls")
    c[2].metric("Avg LLM latency", _fmt_ms(llm["avg_latency_ms"]))
    c[3].metric("Workflows", _fmt_int(wf["total_traces"]), help=f"success {_fmt_pct(wf['success_rate'])}")
    te = llm["tokens_estimated"]
    if te["requests"]:
        st.caption(f"⚠️ {te['requests']} call(s) have **estimated** token counts "
                   f"(≈{_fmt_int(te['total'])} tokens) — shown separately, not added to the measured total.")
    if llm["requests_without_token_data"]:
        st.caption(f"{llm['requests_without_token_data']} call(s) returned no token usage (stored as unknown).")

    st.markdown("##### Execution latency")
    c = st.columns(3)
    c[0].metric("Median", _fmt_ms(ex["median_duration_ms"]))
    c[1].metric("P95", _fmt_ms(ex["p95_duration_ms"]))
    c[2].metric("Samples", _fmt_int(ex["sample_size"]))
    if ex["sample_size"] and not ex["p95_reliable"]:
        st.caption("P95 is based on fewer than 20 samples — treat it as indicative only.")

    agents = _metrics(db, "agents", since)
    if agents:
        st.markdown("##### Per-agent performance")
        st.dataframe([{
            "Agent": a["agent"], "Runs": a["executions"], "Success": _fmt_pct(a["success_rate"]),
            "Avg": _fmt_ms(a["avg_ms"]), "Median": _fmt_ms(a["median_ms"]), "P95": _fmt_ms(a["p95_ms"]),
            "LLM calls": a["llm_calls"],
            "Tokens": (_fmt_int(a["total_tokens"]) + (" (est.)" if a["tokens_estimated"] else "")),
            "Retries": a["retries"], "Failed ops": a["failed_operations"],
        } for a in agents], use_container_width=True, hide_index=True)

    rel = _metrics(db, "rel", since)
    st.markdown("##### Reliability")
    c = st.columns(4)
    c[0].metric("Errors", _fmt_int(rel["total_errors"]))
    c[1].metric("Retries", _fmt_int(rel["retry_count"]))
    c[2].metric("Timeouts", _fmt_int(rel["timeout_count"]))
    c[3].metric("Cancelled", _fmt_int(rel["cancelled_count"]))
    cols = st.columns(2)
    if rel["agent_failure_distribution"]:
        cols[0].caption("Agent failures"); cols[0].bar_chart(rel["agent_failure_distribution"])
    if rel["tool_failure_distribution"]:
        cols[1].caption("Tool failures"); cols[1].bar_chart(rel["tool_failure_distribution"])

    anomalies = _metrics(db, "anomalies", since)
    if anomalies:
        st.markdown("##### Unusually slow spans (> mean + 3σ of their own history)")
        for a in anomalies[:10]:
            cols = st.columns([4, 2, 2, 1])
            cols[0].write(f"`{a['name']}` · {_fmt_ts(a['start_time'])}")
            cols[1].write(_fmt_ms(a["duration_ms"]))
            cols[2].write(f"baseline {_fmt_ms(a['baseline_mean_ms'])}")
            cols[3].button("Trace", key=f"anom_{a['span_id']}", on_click=_open_trace, args=(a["trace_id"],))


def _executions(db: str, since: Optional[float]) -> None:
    agents = [r["agent_name"] for r in _q(db, "SELECT DISTINCT agent_name FROM agent_executions ORDER BY 1")]
    if not agents:
        _empty()
        return
    c = st.columns([2, 2, 2, 3])
    agent = c[0].selectbox("Agent", ["All"] + agents, key="obs_exec_agent")
    status = c[1].selectbox("Status", ["All", "completed", "failed", "timed_out", "cancelled", "running"], key="obs_exec_status")
    day = c[2].date_input("Date", value=None, key="obs_exec_date")
    trace_q = c[3].text_input("Trace ID", key="obs_exec_trace", placeholder="full or partial trace id")
    clauses, params = ["1=1"], []
    if since is not None:
        clauses.append("start_time >= ?"); params.append(since)
    if agent != "All":
        clauses.append("agent_name = ?"); params.append(agent)
    if status != "All":
        clauses.append("status = ?"); params.append(status)
    if day:
        start = datetime(day.year, day.month, day.day).timestamp()
        clauses.append("start_time >= ? AND start_time < ?"); params += [start, start + 86400]
    if trace_q.strip():
        clauses.append("trace_id LIKE ?"); params.append(trace_q.strip() + "%")
    rows = _q(db, f"SELECT * FROM agent_executions WHERE {' AND '.join(clauses)} ORDER BY start_time DESC LIMIT 300", tuple(params))
    if not rows:
        st.info("No executions match these filters.")
        return
    st.caption(f"{len(rows)} execution(s) (max 300 shown)")
    st.dataframe([{
        "Started": _fmt_ts(r["start_time"]), "Agent": r["agent_name"], "Operation": r["operation"],
        "Status": f"{STATUS_ICON.get(r['status'], '')} {r['status']}", "Duration": _fmt_ms(r["duration_ms"]),
        "LLM calls": r["llm_calls"],
        "Tokens": _fmt_int(r["total_tokens"]) + (" (est.)" if r["tokens_estimated"] else ""),
        "Retries": r["retries"], "Failed ops": r["failed_operations"], "Trace": r["trace_id"],
    } for r in rows], use_container_width=True, hide_index=True)
    pick = st.selectbox("Inspect execution", [""] + [f"{r['agent_name']}.{r['operation']} · {_fmt_ts(r['start_time'])} · {r['execution_id']}" for r in rows],
                        key="obs_exec_pick")
    if pick:
        exec_id = pick.rsplit(" · ", 1)[-1]
        row = next(r for r in rows if r["execution_id"] == exec_id)
        st.json(row)
        st.button("Open trace", key="obs_exec_open", on_click=_open_trace, args=(row["trace_id"],))


def _trace_explorer(db: str, since: Optional[float]) -> None:
    recent = _q(db, "SELECT trace_id, name, status, start_time, duration_ms FROM traces "
                    "WHERE (? IS NULL OR start_time >= ?) ORDER BY start_time DESC LIMIT 100", (since, since))
    typed = st.text_input("Trace ID", key="obs_trace_input", placeholder="paste a trace id (prefix is enough)")
    if not recent and not typed:
        _empty()
        return
    options = [""] + [f"{STATUS_ICON.get(t['status'], '')} {t['name']} · {_fmt_ts(t['start_time'])} · {_fmt_ms(t['duration_ms'])} · {t['trace_id']}" for t in recent]
    choice = st.selectbox("…or pick a recent trace", options, key="obs_trace_pick")
    trace_id = typed.strip() or (choice.rsplit(" · ", 1)[-1] if choice else "")
    if not trace_id:
        return
    matches = _q(db, "SELECT * FROM traces WHERE trace_id LIKE ? LIMIT 2", (trace_id + "%",))
    if not matches:
        st.warning("Trace not found (it may have been removed by the retention policy).")
        return
    trace = matches[0]
    trace_id = trace["trace_id"]
    spans = _q(db, "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time", (trace_id,))
    llm = {c["span_id"]: c for c in _q(db, "SELECT * FROM llm_calls WHERE trace_id = ?", (trace_id,))}
    tree = build_span_tree(spans)
    attrs = json.loads(trace["attributes"] or "{}")
    c = st.columns(5)
    c[0].metric("Status", trace["status"])
    c[1].metric("Duration", _fmt_ms(trace["duration_ms"]))
    c[2].metric("Spans", len(spans))
    c[3].metric("LLM calls", attrs.get("llm_calls", len(llm)))
    tok = attrs.get("total_tokens")
    c[4].metric("Tokens", _fmt_int(tok) + (" (est.)" if attrs.get("tokens_estimated") else ""))
    st.caption(f"Trace `{trace_id}` · started {_fmt_ts(trace['start_time'])}")

    if not tree:
        st.info("This trace has no spans yet.")
        return
    total = max((s["offset_ms"] + (s["duration_ms"] or 0)) for s in tree) or 1.0
    neck = bottleneck(tree)
    if neck and neck["self_ms"]:
        st.markdown(f"**Bottleneck:** `{html.escape(neck['name'])}` spent {_fmt_ms(neck['self_ms'])} "
                    f"in its own work ({neck['self_ms'] / total * 100:.0f}% of the trace).")
    rows_html = []
    for s in tree:
        left = s["offset_ms"] / total * 100
        width = max(0.4, (s["duration_ms"] or 0) / total * 100)
        color = "#d32f2f" if s["status"] in ("failed", "timed_out", "cancelled") else KIND_COLOR.get(s["kind"], "#888")
        call = llm.get(s["span_id"])
        extra = ""
        if call:
            tok = call["total_tokens"]
            extra = f" · {call['model']} · {tok if tok is not None else '?'} tok" + (" est." if call["token_source"] == "estimated" else "")
            if call["retry_count"]:
                extra += f" · {call['retry_count']} retr."
        label = html.escape(f"{STATUS_ICON.get(s['status'], '')} {s['name']}{extra}")
        rows_html.append(
            f"<div style='display:flex;align-items:center;font-size:12px;margin:1px 0'>"
            f"<div style='width:42%;padding-left:{s['depth'] * 14}px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis' title='{label}'>{label}</div>"
            f"<div style='width:46%;position:relative;height:14px;background:#f3f3f3;border-radius:3px'>"
            f"<div style='position:absolute;left:{left:.2f}%;width:{width:.2f}%;height:100%;background:{color};border-radius:3px'></div></div>"
            f"<div style='width:12%;text-align:right;padding-left:6px'>{html.escape(_fmt_ms(s['duration_ms']))}</div></div>")
    st.markdown("".join(rows_html), unsafe_allow_html=True)
    st.caption("Colours: workflow 🟦 agent 🟩 tool 🟧 LLM 🟥 (failed spans are red) — bar = position & length on the trace timeline.")

    with st.expander("Span details"):
        st.dataframe([{
            "Span": ("  " * s["depth"]) + s["name"], "Kind": s["kind"], "Agent": s["agent_name"],
            "Status": s["status"], "Start +": _fmt_ms(s["offset_ms"]), "Duration": _fmt_ms(s["duration_ms"]),
            "Self time": _fmt_ms(s["self_ms"]), "Error": s["error_type"] or "",
            "Attributes": s["attributes"] or "",
        } for s in tree], use_container_width=True, hide_index=True)
    failed = [s for s in tree if s["status"] in ("failed", "timed_out", "cancelled")]
    if failed:
        with st.expander(f"Failed spans ({len(failed)})", expanded=True):
            for s in failed:
                st.write(f"**{s['name']}** — `{s['error_type']}`: {s['error_message'] or ''}")
    errs = _q(db, "SELECT * FROM errors WHERE trace_id = ? ORDER BY ts", (trace_id,))
    if errs:
        with st.expander(f"Errors with stack traces ({len(errs)})"):
            for e in errs:
                st.write(f"**{e['exc_type']}** in {e['agent_name'] or '?'} / {e['operation'] or '?'}")
                st.code(e["stack"] or "", language="text")
    events = _q(db, "SELECT ts, event_type, agent_name, message, attributes FROM events WHERE trace_id = ? ORDER BY ts, event_id LIMIT 500", (trace_id,))
    if events:
        with st.expander(f"Events ({len(events)})"):
            st.dataframe([{"Time": _fmt_ts(e["ts"]), "Event": e["event_type"], "Agent": e["agent_name"],
                           "Details": e["attributes"]} for e in events], use_container_width=True, hide_index=True)
    store = _store(db)
    c = st.columns(2)
    c[0].download_button("Export trace (JSON)", export_trace_json(store, trace_id) or "{}",
                         file_name=f"trace_{trace_id}.json", mime="application/json")
    c[1].download_button("Export trace (OpenTelemetry OTLP/JSON)",
                         json.dumps(export_trace_otlp(store, trace_id) or {}, indent=2),
                         file_name=f"trace_{trace_id}.otlp.json", mime="application/json")


def _llm_analytics(db: str, since: Optional[float]) -> None:
    m = _metrics(db, "llm", since)
    if not m["total_requests"]:
        _empty("No LLM calls recorded in this period.")
        return
    c = st.columns(4)
    c[0].metric("Requests", _fmt_int(m["total_requests"]))
    c[1].metric("Failed", _fmt_int(m["failed"]))
    c[2].metric("Avg latency", _fmt_ms(m["avg_latency_ms"]))
    c[3].metric("P95 latency", _fmt_ms(m["p95_latency_ms"]) + ("" if m["p95_reliable"] else " *"))
    c = st.columns(4)
    ta = m["tokens_actual"]
    c[0].metric("Input tokens", _fmt_int(ta["input"]))
    c[1].metric("Output tokens", _fmt_int(ta["output"]))
    c[2].metric("Avg tokens / request", "—" if ta["avg_per_request"] is None else f"{ta['avg_per_request']:,.0f}")
    c[3].metric("Avg time to first token", _fmt_ms(m["avg_ttft_ms"]),
                help="Only measurable for streaming calls; this app's agents use non-streaming calls.")
    st.caption(f"Token figures are model-reported counts from {ta['requests']} call(s). "
               + (f"{m['tokens_estimated']['requests']} call(s) only have estimates (≈{_fmt_int(m['tokens_estimated']['total'])}). " if m["tokens_estimated"]["requests"] else "")
               + (f"{m['requests_without_token_data']} call(s) have no token data. " if m["requests_without_token_data"] else "")
               + ("" if m["p95_reliable"] else "* fewer than 20 samples."))
    st.markdown("##### Model usage")
    st.bar_chart(m["model_distribution"])
    rows = _q(db, "SELECT request_time, latency_ms, total_tokens, token_source, status, model, agent_name, error_type, retry_count, trace_id "
                  "FROM llm_calls WHERE (? IS NULL OR request_time >= ?) AND status != 'running' ORDER BY request_time DESC LIMIT 2000",
              (since, since))
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None and r["status"] == "completed"]
    if lat:
        st.markdown("##### Latency distribution")
        import pandas as pd
        bins = pd.cut(pd.Series(lat) / 1000.0, bins=min(20, max(1, len(set(lat)))))
        hist = bins.value_counts(sort=False)
        st.bar_chart(pd.DataFrame({"calls": hist.values}, index=[f"{i.left:.1f}-{i.right:.1f}s" for i in hist.index]))
    by_agent: Dict[str, int] = {}
    for r in rows:
        if r["token_source"] == "actual" and r["total_tokens"] is not None:
            by_agent[r["agent_name"] or "?"] = by_agent.get(r["agent_name"] or "?", 0) + r["total_tokens"]
    if by_agent:
        st.markdown("##### Measured token consumption by agent")
        st.bar_chart(by_agent)
    failed = [r for r in rows if r["status"] != "completed"]
    st.markdown(f"##### Failed requests ({len(failed)})")
    if failed:
        st.dataframe([{"Time": _fmt_ts(r["request_time"]), "Model": r["model"], "Agent": r["agent_name"],
                       "Status": r["status"], "Error": r["error_type"], "Retries": r["retry_count"],
                       "Trace": r["trace_id"]} for r in failed[:200]], use_container_width=True, hide_index=True)
    else:
        st.caption("None in this period.")
    ts = _timeseries(db, since or 0.0, 3600 if (since and time.time() - since <= 2 * 86400) else 86400)
    if ts:
        import pandas as pd
        df = pd.DataFrame(ts)
        df.index = pd.to_datetime(df["bucket_start"], unit="s")
        st.markdown("##### Requests over time")
        st.bar_chart(df["llm_calls"])


def _errors(db: str, since: Optional[float]) -> None:
    groups = _q(db, "SELECT * FROM error_groups WHERE (? IS NULL OR last_seen >= ?) ORDER BY count DESC, last_seen DESC LIMIT 100",
                (since, since))
    recent = _q(db, "SELECT * FROM errors WHERE (? IS NULL OR ts >= ?) ORDER BY ts DESC LIMIT 100", (since, since))
    if not groups and not recent:
        st.success("No errors recorded in this period.")
        return
    st.markdown("##### Error groups")
    st.caption("Repeated occurrences of the same error (type + agent + operation + normalised message + failing frame) are grouped.")
    st.dataframe([{"Count": g["count"], "Type": g["exc_type"], "Agent": g["agent_name"], "Operation": g["operation"],
                   "Message": g["sample_message"], "First seen": _fmt_ts(g["first_seen"]),
                   "Last seen": _fmt_ts(g["last_seen"]), "Group": g["fingerprint"]} for g in groups],
                 use_container_width=True, hide_index=True)
    freq: Dict[str, int] = {}
    affected: Dict[str, int] = {}
    for e in recent:
        freq[e["exc_type"]] = freq.get(e["exc_type"], 0) + 1
        affected[e["agent_name"] or "?"] = affected.get(e["agent_name"] or "?", 0) + 1
    cols = st.columns(2)
    if freq:
        cols[0].caption("Error frequency by type"); cols[0].bar_chart(freq)
    if affected:
        cols[1].caption("Affected agents"); cols[1].bar_chart(affected)
    st.markdown("##### Recent errors")
    group_filter = st.selectbox("Filter by group", ["All"] + [g["fingerprint"] for g in groups], key="obs_err_group")
    for e in recent:
        if group_filter != "All" and e["fingerprint"] != group_filter:
            continue
        handled = "" if e["handled"] is None else (" (handled by the agent)" if e["handled"] else "")
        with st.expander(f"{_fmt_ts(e['ts'])} · {e['exc_type']} · {e['agent_name'] or '?'} / {e['operation'] or '?'}{handled}"):
            st.write(e["message"])
            if e["retry_count"]:
                st.caption(f"Retries before failing: {e['retry_count']}")
            st.code(e["stack"] or "", language="text")
            if e["trace_id"]:
                st.button("Open trace", key=f"err_{e['error_id']}", on_click=_open_trace, args=(e["trace_id"],))


def _history(db: str, since: Optional[float]) -> None:
    span = (time.time() - since) if since else None
    bucket = 3600 if span and span <= 2 * 86400 else 86400
    ts = _timeseries(db, since or 0.0, bucket)
    if not ts:
        _empty()
        return
    import pandas as pd
    df = pd.DataFrame(ts)
    df.index = pd.to_datetime(df["bucket_start"], unit="s")
    st.caption(f"Bucket size: {'1 hour' if bucket == 3600 else '1 day'}. Older periods come from hourly roll-ups kept after raw-data retention.")
    st.markdown("##### Execution volume"); st.bar_chart(df["executions"])
    st.markdown("##### Success rate"); st.line_chart(df["success_rate"])
    st.markdown("##### Average agent execution time (ms)"); st.line_chart(df["avg_execution_ms"])
    st.markdown("##### Average LLM latency (ms)"); st.line_chart(df["avg_llm_latency_ms"])
    st.markdown("##### Measured token consumption"); st.bar_chart(df["tokens_actual"])
    st.markdown("##### Errors"); st.bar_chart(df["errors"])
    st.download_button("Export metrics (CSV)", rows_to_csv(ts), file_name="metrics.csv", mime="text/csv")


# --------------------------------------------------------------------- main
def render_dashboard(db_path: Optional[str] = None) -> None:
    db = db_path or get_config().db_path
    st.subheader("Monitoring")
    if not get_config().enabled:
        st.warning("Monitoring is disabled (OBS_ENABLED=false). Showing previously recorded data only.")
    c = st.columns([5, 2, 1])
    with c[0]:
        section = st.radio("Section", SECTIONS, horizontal=True, key="obs_section", label_visibility="collapsed")
    with c[1]:
        rng = st.selectbox("Range", list(RANGES), index=1, key="obs_range", label_visibility="collapsed")
    with c[2]:
        if st.button("Refresh", key="obs_refresh", icon=":material/refresh:"):
            st.cache_data.clear()
    since = _since(rng)
    try:
        {"Overview": _overview, "Executions": _executions, "Trace Explorer": _trace_explorer,
         "LLM Analytics": _llm_analytics, "Errors": _errors, "History": _history}[section](db, since)
    except Exception as e:  # the dashboard must never take the app down
        st.error(f"Could not load monitoring data: {type(e).__name__}: {e}")
