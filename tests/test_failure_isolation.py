"""Monitoring problems must never break or alter the research workflow."""
import pytest

from observability.config import ObservabilityConfig
from observability.manager import ObservabilityManager, set_observability


def test_storage_failure_does_not_break_workflow(obs, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(obs.storage, "write_batch", broken)
    with obs.trace("wf"):
        with obs.agent("Planner", "select_source"):
            result = 1 + 1
    assert result == 2
    obs.flush()
    assert obs.collector.write_failures >= 1 and obs.collector.dropped > 0


def test_internal_monitoring_error_is_swallowed(obs, monkeypatch):
    import observability.tracer as T
    monkeypatch.setattr(T, "create_span", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    with obs.agent("Planner", "select_source") as span:
        value = "still runs"
    assert value == "still runs" and span.span_id is None
    assert obs.internal_errors >= 1


def test_user_exception_is_reraised_unchanged(obs):
    err = ValueError("original")
    with pytest.raises(ValueError) as info:
        with obs.agent("A", "op"):
            raise err
    assert info.value is err


def test_unwritable_db_path_does_not_crash(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    cfg = ObservabilityConfig(db_path=str(blocker / "sub" / "obs.db"), flush_interval_s=0.05)
    mgr = ObservabilityManager(cfg)
    set_observability(mgr)
    with mgr.trace("wf"):
        with mgr.agent("A", "op"):
            pass
    mgr.flush()
    mgr.shutdown()
    set_observability(None)


def test_disabled_monitoring_is_noop(tmp_path):
    cfg = ObservabilityConfig(enabled=False, db_path=str(tmp_path / "x.db"))
    mgr = ObservabilityManager(cfg)
    with mgr.trace("wf") as s:
        with mgr.agent("A", "op"):
            pass
    assert s.span_id is None
    assert not (tmp_path / "x.db").exists()


def test_queue_overflow_drops_instead_of_blocking(tmp_path):
    cfg = ObservabilityConfig(db_path=str(tmp_path / "q.db"), queue_max_size=5, flush_interval_s=5)
    mgr = ObservabilityManager(cfg)
    mgr.collector.stop()            # writer not draining ...
    mgr.collector.start = lambda: None  # ... and not restarted
    for _ in range(50):
        mgr.event("x")
    assert mgr.collector.dropped >= 40
