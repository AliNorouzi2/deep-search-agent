import sqlite3
import threading
import time

from observability.config import ObservabilityConfig
from observability.manager import ObservabilityManager
from observability.storage import SCHEMA_VERSION, Storage

from .conftest import make_manager


def test_schema_initialization_and_version(tmp_path):
    s = Storage(str(tmp_path / "a.db"))
    s.initialize()
    assert s.schema_version() == SCHEMA_VERSION
    s.initialize()  # idempotent
    tables = {r["name"] for r in s.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"traces", "spans", "agent_executions", "llm_calls", "events", "errors",
            "error_groups", "metrics_hourly", "schema_version"} <= tables
    idx = {r["name"] for r in s.query("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"ix_spans_trace", "ix_spans_start", "ix_llm_trace", "ix_errors_ts"} <= idx
    assert s.query("PRAGMA journal_mode")[0]["journal_mode"] == "wal"


def test_data_survives_restart(tmp_path):
    db = str(tmp_path / "p.db")
    m1 = make_manager(db)
    with m1.trace("wf") as root:
        with m1.agent("Planner", "select_source"):
            pass
    m1.flush(); m1.shutdown(); m1.storage.close()

    m2 = make_manager(db)  # "application restart"
    assert m2.storage.get_trace(root.trace_id)["status"] == "completed"
    assert len(m2.storage.get_spans(root.trace_id)) == 2
    m2.shutdown(); m2.storage.close()


def test_running_rows_are_replaced_by_final_rows(obs):
    with obs.trace("wf") as root:
        obs.flush()
        assert obs.storage.get_trace(root.trace_id)["status"] == "running"
    obs.flush()
    assert obs.storage.get_trace(root.trace_id)["status"] == "completed"
    assert len(obs.storage.query("SELECT * FROM traces")) == 1


def test_concurrent_writers_and_readers(tmp_path):
    db = str(tmp_path / "c.db")
    stores = [Storage(db) for _ in range(4)]
    errors = []

    def writer(store, k):
        try:
            for i in range(50):
                store.write_batch([("events", {"trace_id": f"t{k}", "span_id": None, "ts": time.time(),
                                               "event_type": "x", "agent_name": None, "message": str(i),
                                               "attributes": None})])
        except Exception as e:
            errors.append(e)

    def reader(store):
        try:
            for _ in range(50):
                store.query("SELECT COUNT(*) FROM events")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(stores[k], k)) for k in range(4)]
    threads += [threading.Thread(target=reader, args=(Storage(db),)) for _ in range(3)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert not errors
    assert stores[0].query("SELECT COUNT(*) c FROM events")[0]["c"] == 200


def test_batch_is_transactional(tmp_path):
    s = Storage(str(tmp_path / "t.db"))
    good = ("events", {"trace_id": "t", "span_id": None, "ts": 1.0, "event_type": "x",
                       "agent_name": None, "message": None, "attributes": None})
    try:
        s.write_batch([good, ("no_such_table", {})])
    except ValueError:
        pass
    assert s.query("SELECT COUNT(*) c FROM events")[0]["c"] == 0


def test_retention_rolls_up_then_deletes(obs):
    now = time.time()
    old = now - 40 * 86400
    old_bucket = int(old // 3600) * 3600
    rows = [
        ("agent_executions", {"execution_id": "e1", "trace_id": "t1", "agent_name": "A", "operation": "op",
                              "start_time": old, "end_time": old + 1, "duration_ms": 1000.0, "status": "completed",
                              "llm_calls": 1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                              "tokens_estimated": 0, "retries": 0, "failed_operations": 0}),
        ("llm_calls", {"call_id": "c1", "trace_id": "t1", "span_id": "s1", "agent_name": "A", "provider": "ollama",
                       "model": "m", "request_time": old, "response_time": old + 1, "latency_ms": 900.0,
                       "status": "completed", "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                       "token_source": "actual", "retry_count": 0, "streaming": 0}),
        ("traces", {"trace_id": "t1", "name": "wf", "root_span_id": "s0", "start_time": old, "status": "completed"}),
    ]
    obs.storage.write_batch(rows)
    with obs.trace("recent"):
        pass
    obs.flush()
    deleted = obs.storage.rollup_and_cleanup(retention_days=30, rollup_retention_days=365, now=now)
    assert deleted["agent_executions"] == 1 and deleted["llm_calls"] == 1 and deleted["traces"] == 1
    roll = obs.storage.query("SELECT * FROM metrics_hourly WHERE bucket_start=?", (old_bucket,))[0]
    assert roll["executions"] == 1 and roll["exec_success"] == 1 and roll["llm_calls"] == 1
    assert roll["total_tokens"] == 15 and roll["llm_latency_sum_ms"] == 900.0
    assert len(obs.storage.query("SELECT * FROM traces")) == 1  # recent trace kept
    # rollups past their own retention are removed
    obs.storage.rollup_and_cleanup(retention_days=30, rollup_retention_days=10, now=now)
    assert obs.storage.query("SELECT COUNT(*) c FROM metrics_hourly")[0]["c"] == 0
