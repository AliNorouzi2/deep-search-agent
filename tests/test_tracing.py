import json
import threading

import pytest

from observability import SpanKind, Status
from observability.tracer import current_span


def _spans(obs, trace_id):
    obs.flush()
    return obs.storage.get_spans(trace_id)


def test_trace_creation_and_completion(obs):
    with obs.trace("research_workflow", attributes={"effort": "Low"}) as root:
        trace_id = root.trace_id
        assert current_span() is root
    assert current_span() is None
    obs.flush()
    trace = obs.storage.get_trace(trace_id)
    assert trace["status"] == Status.COMPLETED
    assert trace["end_time"] >= trace["start_time"]
    assert trace["duration_ms"] >= 0
    assert json.loads(trace["attributes"])["effort"] == "Low"
    spans = obs.storage.get_spans(trace_id)
    assert len(spans) == 1 and spans[0]["parent_span_id"] is None


def test_nested_spans_hierarchy(obs):
    with obs.trace("research_workflow") as root:
        with obs.agent("DocumentCollector", "search_papers") as dc:
            with obs.tool("arxiv.search") as tool:
                pass
            with obs.tool("pdf.download"):
                pass
        with obs.agent("OutputDesigner", "generate_article") as od:
            pass
    spans = {s["name"]: s for s in _spans(obs, root.trace_id)}
    assert spans["DocumentCollector.search_papers"]["parent_span_id"] == root.span_id
    assert spans["arxiv.search"]["parent_span_id"] == dc.span_id
    assert spans["pdf.download"]["parent_span_id"] == dc.span_id
    assert spans["OutputDesigner.generate_article"]["parent_span_id"] == root.span_id
    # tool spans inherit the agent name of their agent
    assert spans["arxiv.search"]["agent_name"] == "DocumentCollector"
    assert {s["trace_id"] for s in spans.values()} == {root.trace_id}
    execs = obs.storage.query("SELECT * FROM agent_executions WHERE trace_id=?", (root.trace_id,))
    assert {e["agent_name"] for e in execs} == {"DocumentCollector", "OutputDesigner"}
    assert all(e["status"] == "completed" for e in execs)


def test_agent_failure_propagates_and_is_recorded(obs):
    with pytest.raises(ValueError, match="boom"):
        with obs.trace("wf") as root:
            with obs.agent("Planner", "select_source"):
                raise ValueError("boom")
    obs.flush()
    spans = {s["name"]: s for s in obs.storage.get_spans(root.trace_id)}
    assert spans["Planner.select_source"]["status"] == Status.FAILED
    assert spans["Planner.select_source"]["error_type"] == "ValueError"
    assert obs.storage.get_trace(root.trace_id)["status"] == Status.FAILED
    errors = obs.storage.get_errors_for_trace(root.trace_id)
    assert len(errors) == 1, "an exception crossing several spans is recorded once"
    assert errors[0]["agent_name"] == "Planner"
    ex = obs.storage.query("SELECT * FROM agent_executions WHERE trace_id=?", (root.trace_id,))[0]
    assert ex["status"] == Status.FAILED


def test_timeout_and_cancel_statuses(obs):
    class ReadTimeout(Exception):
        pass

    with obs.trace("wf") as root:
        with pytest.raises(ReadTimeout):
            with obs.tool("semantic_scholar.search"):
                raise ReadTimeout("read timed out")
        with pytest.raises(KeyboardInterrupt):
            with obs.tool("long.task"):
                raise KeyboardInterrupt()
    spans = {s["name"]: s for s in _spans(obs, root.trace_id)}
    assert spans["semantic_scholar.search"]["status"] == Status.TIMED_OUT
    assert spans["long.task"]["status"] == Status.CANCELLED
    events = [e["event_type"] for e in obs.storage.get_events_for_trace(root.trace_id)]
    assert "timeout_occurred" in events and "cancelled" in events


def test_handled_failure_marks_span_failed(obs):
    with obs.trace("wf") as root:
        obs.mark_failed(ValueError("no documents"))
    obs.flush()
    assert obs.storage.get_trace(root.trace_id)["status"] == Status.FAILED
    err = obs.storage.get_errors_for_trace(root.trace_id)[0]
    assert err["handled"] == 1


def test_agent_outside_workflow_gets_independent_trace(obs):
    with obs.agent("IntentClassifier", "classify_intent") as a:
        pass
    with obs.agent("IntentClassifier", "classify_intent") as b:
        pass
    assert a.trace_id != b.trace_id
    obs.flush()
    assert obs.storage.get_trace(a.trace_id)["name"] == "IntentClassifier.classify_intent"


def test_concurrent_executions_are_isolated(obs):
    n_threads, n_children = 12, 5
    results = {}
    barrier = threading.Barrier(n_threads)

    def work(i):
        barrier.wait()
        with obs.trace(f"wf-{i}") as root:
            for j in range(n_children):
                with obs.agent(f"Agent{i}", f"op{j}"):
                    with obs.tool(f"tool-{i}-{j}"):
                        pass
        results[i] = root.trace_id

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    obs.flush()
    assert len(set(results.values())) == n_threads
    for i, trace_id in results.items():
        spans = obs.storage.get_spans(trace_id)
        assert len(spans) == 1 + 2 * n_children
        agents = {s["agent_name"] for s in spans if s["agent_name"]}
        assert agents == {f"Agent{i}"}, "spans of another thread leaked into this trace"
        ids = {s["span_id"] for s in spans}
        assert all(s["parent_span_id"] in ids for s in spans if s["parent_span_id"])


def test_new_thread_starts_without_context_but_propagate_carries_it(obs):
    seen = {}
    with obs.trace("wf") as root:
        t = threading.Thread(target=lambda: seen.setdefault("plain", current_span()))
        t.start(); t.join()

        def child():
            with obs.tool("in-thread") as s:
                seen["propagated"] = s.trace_id
        t = threading.Thread(target=obs.propagate(child))
        t.start(); t.join()
    assert seen["plain"] is None
    assert seen["propagated"] == root.trace_id


def test_wrap_workflow_creates_root_in_thread(obs):
    ids = []

    def target():
        with obs.agent("Planner", "select_source") as s:
            ids.append((s.trace_id, s.record.parent_span_id))

    t = threading.Thread(target=obs.wrap_workflow(target, "research_workflow"))
    t.start(); t.join()
    obs.flush()
    trace = obs.storage.get_trace(ids[0][0])
    assert trace["name"] == "research_workflow"
    assert ids[0][1] == trace["root_span_id"]


def test_decorator_form(obs):
    @obs.agent("Custom", "run")
    def run(x):
        return x * 2

    assert run(21) == 42
    obs.flush()
    assert obs.storage.query("SELECT COUNT(*) c FROM agent_executions WHERE agent_name='Custom'")[0]["c"] == 1
