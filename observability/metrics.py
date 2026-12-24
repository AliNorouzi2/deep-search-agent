"""Metric computation over persisted monitoring data.

Rules:
* Only measured values are aggregated. NULLs (unknown) are excluded from
  averages and their sample size is reported next to every average.
* Actual and estimated token counts are always reported separately.
* Percentiles use the nearest-rank method; `p95_reliable` is False for
  fewer than 20 samples so the UI can warn about small samples.
"""
from __future__ import annotations

import math
import statistics
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

from .schemas import Status
from .storage import Storage

TERMINAL = ("completed", "failed", "timed_out", "cancelled")
SMALL_SAMPLE = 20


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    rank = max(1, math.ceil(pct / 100.0 * len(vals)))
    return vals[rank - 1]


def _avg(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _rate(num: int, den: int) -> Optional[float]:
    return (num / den) if den else None


def _where_time(col: str, since: Optional[float], until: Optional[float]):
    clauses, params = [], []
    if since is not None:
        clauses.append(f"{col} >= ?"); params.append(since)
    if until is not None:
        clauses.append(f"{col} < ?"); params.append(until)
    return (" AND ".join(clauses) or "1=1"), params


class MetricsService:
    def __init__(self, storage: Storage):
        self.storage = storage

    # ------------------------------------------------------------ execution
    def execution_metrics(self, since: Optional[float] = None, until: Optional[float] = None,
                          agent: Optional[str] = None) -> Dict[str, Any]:
        where, params = _where_time("start_time", since, until)
        if agent:
            where += " AND agent_name = ?"; params.append(agent)
        rows = self.storage.query(f"SELECT status, duration_ms FROM agent_executions WHERE {where}", params)
        done = [r for r in rows if r["status"] in TERMINAL]
        ok = sum(1 for r in done if r["status"] == Status.COMPLETED)
        failed = len(done) - ok
        durations = [r["duration_ms"] for r in done if r["duration_ms"] is not None]
        return {
            "total_executions": len(done),
            "running": sum(1 for r in rows if r["status"] == Status.RUNNING),
            "successful": ok,
            "failed": failed,
            "timed_out": sum(1 for r in done if r["status"] == Status.TIMED_OUT),
            "cancelled": sum(1 for r in done if r["status"] == Status.CANCELLED),
            "success_rate": _rate(ok, len(done)),
            "failure_rate": _rate(failed, len(done)),
            "avg_duration_ms": _avg(durations),
            "median_duration_ms": statistics.median(durations) if durations else None,
            "p95_duration_ms": percentile(durations, 95),
            "p95_reliable": len(durations) >= SMALL_SAMPLE,
            "sample_size": len(durations),
        }

    def workflow_metrics(self, since: Optional[float] = None, until: Optional[float] = None) -> Dict[str, Any]:
        where, params = _where_time("start_time", since, until)
        rows = self.storage.query(f"SELECT name, status, duration_ms FROM traces WHERE {where}", params)
        done = [r for r in rows if r["status"] in TERMINAL]
        ok = sum(1 for r in done if r["status"] == Status.COMPLETED)
        durations = [r["duration_ms"] for r in done if r["duration_ms"] is not None]
        return {
            "total_traces": len(done), "successful": ok, "failed": len(done) - ok,
            "success_rate": _rate(ok, len(done)), "avg_duration_ms": _avg(durations),
            "median_duration_ms": statistics.median(durations) if durations else None,
            "p95_duration_ms": percentile(durations, 95), "p95_reliable": len(durations) >= SMALL_SAMPLE,
            "by_name": dict(Counter(r["name"] for r in done)),
        }

    # ------------------------------------------------------------------ LLM
    def llm_metrics(self, since: Optional[float] = None, until: Optional[float] = None) -> Dict[str, Any]:
        where, params = _where_time("request_time", since, until)
        rows = self.storage.query(
            f"""SELECT provider, model, status, latency_ms, ttft_ms, input_tokens, output_tokens,
                       total_tokens, token_source, retry_count, cost_estimate
                FROM llm_calls WHERE {where} AND status != 'running'""", params)
        ok_rows = [r for r in rows if r["status"] == Status.COMPLETED]
        actual = [r for r in rows if r["token_source"] == "actual"]
        estimated = [r for r in rows if r["token_source"] == "estimated"]

        def tok_sum(rs, key):
            vals = [r[key] for r in rs if r[key] is not None]
            return sum(vals) if vals else None

        actual_totals = [r["total_tokens"] for r in actual if r["total_tokens"] is not None]
        latencies = [r["latency_ms"] for r in ok_rows if r["latency_ms"] is not None]
        ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
        costs = [r["cost_estimate"] for r in rows if r["cost_estimate"] is not None]
        return {
            "total_requests": len(rows),
            "successful": len(ok_rows),
            "failed": len(rows) - len(ok_rows),
            "success_rate": _rate(len(ok_rows), len(rows)),
            "avg_latency_ms": _avg(latencies),
            "median_latency_ms": statistics.median(latencies) if latencies else None,
            "p95_latency_ms": percentile(latencies, 95),
            "p95_reliable": len(latencies) >= SMALL_SAMPLE,
            "avg_ttft_ms": _avg(ttfts),
            "ttft_sample_size": len(ttfts),
            "tokens_actual": {
                "input": tok_sum(actual, "input_tokens"), "output": tok_sum(actual, "output_tokens"),
                "total": tok_sum(actual, "total_tokens"), "requests": len(actual),
                "avg_per_request": _avg(actual_totals),
            },
            "tokens_estimated": {
                "input": tok_sum(estimated, "input_tokens"), "output": tok_sum(estimated, "output_tokens"),
                "total": tok_sum(estimated, "total_tokens"), "requests": len(estimated),
            },
            "requests_without_token_data": len(rows) - len(actual) - len(estimated),
            "model_distribution": dict(Counter(f"{r['provider']}/{r['model']}" for r in rows)),
            "retries": sum(r["retry_count"] or 0 for r in rows),
            "estimated_cost": sum(costs) if costs else None,
        }

    # ----------------------------------------------------------- reliability
    def reliability_metrics(self, since: Optional[float] = None, until: Optional[float] = None) -> Dict[str, Any]:
        sw, sp = _where_time("start_time", since, until)
        ew, ep = _where_time("ts", since, until)
        lw, lp = _where_time("request_time", since, until)
        spans = self.storage.query(
            f"SELECT kind, name, agent_name, status FROM spans WHERE {sw} AND status IN ('failed','timed_out','cancelled')", sp)
        errors = self.storage.query(f"SELECT exc_type FROM errors WHERE {ew}", ep)
        retries = self.storage.query(f"SELECT COALESCE(SUM(retry_count),0) AS r FROM llm_calls WHERE {lw}", lp)[0]["r"]
        return {
            "retry_count": int(retries or 0),
            "timeout_count": sum(1 for s in spans if s["status"] == Status.TIMED_OUT),
            "cancelled_count": sum(1 for s in spans if s["status"] == Status.CANCELLED),
            "error_distribution": dict(Counter(e["exc_type"] for e in errors).most_common()),
            "agent_failure_distribution": dict(Counter(s["agent_name"] or "?" for s in spans if s["kind"] == "agent").most_common()),
            "tool_failure_distribution": dict(Counter(s["name"] for s in spans if s["kind"] == "tool").most_common()),
            "total_errors": len(errors),
        }

    def per_agent(self, since: Optional[float] = None, until: Optional[float] = None) -> List[Dict[str, Any]]:
        where, params = _where_time("start_time", since, until)
        rows = self.storage.query(
            f"""SELECT agent_name, status, duration_ms, llm_calls, total_tokens, tokens_estimated, retries, failed_operations
                FROM agent_executions WHERE {where} AND status != 'running'""", params)
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[r["agent_name"]].append(r)
        out = []
        for name, rs in sorted(groups.items()):
            durs = [r["duration_ms"] for r in rs if r["duration_ms"] is not None]
            ok = sum(1 for r in rs if r["status"] == Status.COMPLETED)
            toks = [r["total_tokens"] for r in rs if r["total_tokens"] is not None]
            out.append({
                "agent": name, "executions": len(rs), "success_rate": _rate(ok, len(rs)),
                "avg_ms": _avg(durs), "median_ms": statistics.median(durs) if durs else None,
                "p95_ms": percentile(durs, 95), "llm_calls": sum(r["llm_calls"] for r in rs),
                "total_tokens": sum(toks) if toks else None,
                "tokens_estimated": any(r["tokens_estimated"] for r in rs),
                "retries": sum(r["retries"] for r in rs),
                "failed_operations": sum(r["failed_operations"] for r in rs),
            })
        return out

    # ------------------------------------------------------------ timeseries
    def timeseries(self, since: float, until: Optional[float] = None, bucket_s: int = 3600) -> List[Dict[str, Any]]:
        """Execution volume / success / latency / tokens / errors per bucket.
        Raw tables cover the retention window; older buckets come from
        `metrics_hourly` rollups."""
        until = until or time.time()
        b = f"CAST((start_time / {bucket_s}) AS INTEGER) * {bucket_s}"
        series: Dict[float, Dict[str, Any]] = defaultdict(lambda: {
            "executions": 0, "successes": 0, "failures": 0, "dur_sum": 0.0, "dur_n": 0,
            "llm_calls": 0, "llm_lat_sum": 0.0, "llm_lat_n": 0, "tokens": 0, "errors": 0})
        for r in self.storage.query(
                f"""SELECT {b} AS bucket, COUNT(*) AS n, SUM(status='completed') AS ok,
                           SUM(status IN ('failed','timed_out','cancelled')) AS bad,
                           SUM(duration_ms) AS dsum, COUNT(duration_ms) AS dn
                    FROM agent_executions WHERE start_time >= ? AND start_time < ? AND status != 'running'
                    GROUP BY bucket""", (since, until)):
            s = series[r["bucket"]]
            s["executions"] += r["n"]; s["successes"] += r["ok"] or 0; s["failures"] += r["bad"] or 0
            s["dur_sum"] += r["dsum"] or 0; s["dur_n"] += r["dn"] or 0
        b2 = b.replace("start_time", "request_time")
        for r in self.storage.query(
                f"""SELECT {b2} AS bucket, COUNT(*) AS n, SUM(CASE WHEN status='completed' THEN latency_ms END) AS lsum,
                           SUM(status='completed') AS ln,
                           SUM(CASE WHEN token_source='actual' THEN total_tokens END) AS tok
                    FROM llm_calls WHERE request_time >= ? AND request_time < ? AND status != 'running'
                    GROUP BY bucket""", (since, until)):
            s = series[r["bucket"]]
            s["llm_calls"] += r["n"]; s["llm_lat_sum"] += r["lsum"] or 0; s["llm_lat_n"] += r["ln"] or 0
            s["tokens"] += r["tok"] or 0
        b3 = b.replace("start_time", "ts")
        for r in self.storage.query(
                f"SELECT {b3} AS bucket, COUNT(*) AS n FROM errors WHERE ts >= ? AND ts < ? GROUP BY bucket", (since, until)):
            series[r["bucket"]]["errors"] += r["n"]
        # rollups (data older than the raw retention window)
        b4 = f"CAST((bucket_start / {bucket_s}) AS INTEGER) * {bucket_s}"
        for r in self.storage.query(
                f"""SELECT {b4} AS bucket, SUM(executions) e, SUM(exec_success) ok, SUM(exec_failed) bad,
                           SUM(exec_duration_sum_ms) d, SUM(llm_calls) l, SUM(llm_latency_sum_ms) ls,
                           SUM(llm_calls - llm_failed) ln, SUM(total_tokens) t, SUM(errors) er
                    FROM metrics_hourly WHERE bucket_start >= ? AND bucket_start < ? GROUP BY bucket""", (since, until)):
            s = series[r["bucket"]]
            s["executions"] += r["e"] or 0; s["successes"] += r["ok"] or 0; s["failures"] += r["bad"] or 0
            s["dur_sum"] += r["d"] or 0; s["dur_n"] += r["e"] or 0
            s["llm_calls"] += r["l"] or 0; s["llm_lat_sum"] += r["ls"] or 0; s["llm_lat_n"] += r["ln"] or 0
            s["tokens"] += r["t"] or 0; s["errors"] += r["er"] or 0
        out = []
        for bucket in sorted(series):
            s = series[bucket]
            done = s["successes"] + s["failures"]
            out.append({
                "bucket_start": bucket, "executions": s["executions"],
                "success_rate": _rate(s["successes"], done),
                "avg_execution_ms": (s["dur_sum"] / s["dur_n"]) if s["dur_n"] else None,
                "llm_calls": s["llm_calls"],
                "avg_llm_latency_ms": (s["llm_lat_sum"] / s["llm_lat_n"]) if s["llm_lat_n"] else None,
                "tokens_actual": s["tokens"], "errors": s["errors"],
            })
        return out

    # ------------------------------------------------------------- analysis
    def slow_span_anomalies(self, since: Optional[float] = None, min_samples: int = 10, sigma: float = 3.0,
                            limit: int = 50) -> List[Dict[str, Any]]:
        """Spans slower than mean + sigma*stdev of their own operation history."""
        where, params = _where_time("start_time", since, None)
        rows = self.storage.query(
            f"SELECT span_id, trace_id, name, kind, agent_name, start_time, duration_ms FROM spans "
            f"WHERE {where} AND duration_ms IS NOT NULL AND status='completed'", params)
        by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_name[r["name"]].append(r)
        out = []
        for name, rs in by_name.items():
            if len(rs) < min_samples:
                continue
            durs = [r["duration_ms"] for r in rs]
            mean, sd = statistics.mean(durs), statistics.pstdev(durs)
            if sd == 0:
                continue
            threshold = mean + sigma * sd
            for r in rs:
                if r["duration_ms"] > threshold:
                    out.append({**r, "baseline_mean_ms": mean, "threshold_ms": threshold,
                                "z_score": (r["duration_ms"] - mean) / sd})
        out.sort(key=lambda r: r["z_score"], reverse=True)
        return out[:limit]


def build_span_tree(spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return spans in depth-first order with `depth`, `self_ms` (time not
    covered by children) and `offset_ms` relative to the trace start."""
    if not spans:
        return []
    by_id = {s["span_id"]: dict(s, children=[]) for s in spans}
    roots = []
    for s in by_id.values():
        parent = by_id.get(s["parent_span_id"]) if s["parent_span_id"] else None
        (parent["children"] if parent else roots).append(s)
    t0 = min(s["start_time"] for s in spans)
    ordered: List[Dict[str, Any]] = []

    def visit(node, depth):
        node["children"].sort(key=lambda c: c["start_time"])
        child_ms = sum(c["duration_ms"] or 0 for c in node["children"])
        node_out = {k: v for k, v in node.items() if k != "children"}
        node_out["depth"] = depth
        node_out["offset_ms"] = (node["start_time"] - t0) * 1000.0
        node_out["child_count"] = len(node["children"])
        node_out["self_ms"] = max(0.0, (node["duration_ms"] or 0) - child_ms) if node["duration_ms"] is not None else None
        ordered.append(node_out)
        for c in node["children"]:
            visit(c, depth + 1)

    for r in sorted(roots, key=lambda r: r["start_time"]):
        visit(r, 0)
    return ordered


def bottleneck(tree: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The span with the largest self time (where the trace actually spent time)."""
    candidates = [s for s in tree if s.get("self_ms") is not None]
    return max(candidates, key=lambda s: s["self_ms"]) if candidates else None
