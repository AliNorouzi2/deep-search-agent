import time

import pytest

from observability.metrics import MetricsService, bottleneck, build_span_tree, percentile


def _exec(i, status, dur, agent="A", t=None, tokens=None, est=0):
    return ("agent_executions", {"execution_id": f"e{i}", "trace_id": f"t{i}", "agent_name": agent, "operation": "op",
                                 "start_time": t or time.time() - 10, "end_time": None, "duration_ms": dur,
                                 "status": status, "llm_calls": 1, "input_tokens": None, "output_tokens": None,
                                 "total_tokens": tokens, "tokens_estimated": est, "retries": 0, "failed_operations": 0})


def _llm(i, status="completed", lat=100.0, tok=None, src=None, model="llama3.2", retry=0):
    return ("llm_calls", {"call_id": f"c{i}", "trace_id": "t", "span_id": f"s{i}", "agent_name": "A",
                          "provider": "ollama", "model": model, "request_time": time.time() - 5,
                          "latency_ms": lat, "status": status, "input_tokens": tok and tok - 1,
                          "output_tokens": tok and 1, "total_tokens": tok, "token_source": src,
                          "retry_count": retry, "streaming": 0})


def test_percentile_nearest_rank():
    assert percentile([], 95) is None
    assert percentile([5], 95) == 5
    assert percentile(list(range(1, 101)), 95) == 95
    assert percentile([1, 2, 3, 4], 50) == 2


def test_empty_database_metrics(obs):
    svc = MetricsService(obs.storage)
    ex = svc.execution_metrics()
    assert ex["total_executions"] == 0 and ex["success_rate"] is None and ex["avg_duration_ms"] is None
    llm = svc.llm_metrics()
    assert llm["total_requests"] == 0 and llm["avg_latency_ms"] is None and llm["tokens_actual"]["total"] is None
    assert svc.timeseries(0) == [] and svc.per_agent() == [] and svc.slow_span_anomalies() == []
    assert svc.reliability_metrics()["total_errors"] == 0


def test_execution_metrics(obs):
    rows = [_exec(i, "completed", float(d)) for i, d in enumerate([100, 200, 300, 400])]
    rows += [_exec(10, "failed", 1000.0), _exec(11, "timed_out", 5000.0), _exec(12, "running", None)]
    obs.storage.write_batch(rows)
    m = MetricsService(obs.storage).execution_metrics()
    assert m["total_executions"] == 6 and m["running"] == 1
    assert m["successful"] == 4 and m["failed"] == 2 and m["timed_out"] == 1
    assert m["success_rate"] == pytest.approx(4 / 6) and m["failure_rate"] == pytest.approx(2 / 6)
    assert m["avg_duration_ms"] == pytest.approx(7000 / 6)
    assert m["median_duration_ms"] == 350
    assert m["p95_duration_ms"] == 5000 and m["p95_reliable"] is False


def test_llm_metrics_separate_actual_and_estimated(obs):
    obs.storage.write_batch([
        _llm(1, lat=100, tok=20, src="actual"), _llm(2, lat=300, tok=40, src="actual"),
        _llm(3, lat=200, tok=1000, src="estimated", model="qwen2.5"),
        _llm(4, lat=50, tok=None, src=None), _llm(5, status="failed", lat=10, retry=2),
    ])
    m = MetricsService(obs.storage).llm_metrics()
    assert m["total_requests"] == 5 and m["successful"] == 4 and m["failed"] == 1
    assert m["avg_latency_ms"] == pytest.approx((100 + 300 + 200 + 50) / 4)  # failed calls excluded
    assert m["tokens_actual"]["total"] == 60 and m["tokens_actual"]["requests"] == 2
    assert m["tokens_actual"]["avg_per_request"] == 30
    assert m["tokens_estimated"]["total"] == 1000 and m["tokens_estimated"]["requests"] == 1
    assert m["requests_without_token_data"] == 2
    assert m["model_distribution"] == {"ollama/llama3.2": 4, "ollama/qwen2.5": 1}
    assert m["retries"] == 2 and m["avg_ttft_ms"] is None


def test_per_agent_and_timeseries(obs):
    t = time.time() - 100
    obs.storage.write_batch([_exec(1, "completed", 100.0, "A", t, tokens=10),
                             _exec(2, "failed", 300.0, "B", t), _llm(1, tok=10, src="actual")])
    per = {a["agent"]: a for a in MetricsService(obs.storage).per_agent()}
    assert per["A"]["success_rate"] == 1.0 and per["A"]["total_tokens"] == 10
    assert per["B"]["success_rate"] == 0.0 and per["B"]["total_tokens"] is None
    ts = MetricsService(obs.storage).timeseries(time.time() - 3600 * 3)
    assert sum(b["executions"] for b in ts) == 2 and sum(b["tokens_actual"] for b in ts) == 10


def test_span_tree_and_bottleneck():
    spans = [
        {"span_id": "r", "parent_span_id": None, "start_time": 0.0, "duration_ms": 1000.0, "name": "root"},
        {"span_id": "a", "parent_span_id": "r", "start_time": 0.1, "duration_ms": 700.0, "name": "a"},
        {"span_id": "b", "parent_span_id": "a", "start_time": 0.2, "duration_ms": 100.0, "name": "b"},
        {"span_id": "c", "parent_span_id": "r", "start_time": 0.8, "duration_ms": 100.0, "name": "c"},
    ]
    tree = build_span_tree(spans)
    assert [s["name"] for s in tree] == ["root", "a", "b", "c"]
    assert [s["depth"] for s in tree] == [0, 1, 2, 1]
    assert tree[1]["self_ms"] == 600 and tree[0]["self_ms"] == 200
    assert bottleneck(tree)["name"] == "a"
