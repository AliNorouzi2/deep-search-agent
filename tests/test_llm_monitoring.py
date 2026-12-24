import openai
import pytest

from observability import estimate_tokens
from observability.llm_monitor import detect_provider, obs_llm_call


def _client(**kw):
    return openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", **kw)


def _calls(obs):
    obs.flush()
    return obs.storage.query("SELECT * FROM llm_calls ORDER BY request_time")


def test_llm_call_recorded_with_actual_usage(obs, fake_ollama):
    with obs.agent("Planner", "select_source") as agent:
        resp = _client().chat.completions.create(
            model="llama3.2", max_tokens=10, messages=[{"role": "user", "content": "hello"}])
    assert resp.choices[0].message.content == "ok"
    [call] = _calls(obs)
    assert call["provider"] == "ollama" and call["model"] == "llama3.2"
    assert call["status"] == "completed"
    assert call["input_tokens"] == 10 and call["output_tokens"] == 5 and call["total_tokens"] == 15
    assert call["token_source"] == "actual"
    assert call["latency_ms"] > 0 and call["response_time"] >= call["request_time"]
    assert call["retry_count"] == 0 and call["streaming"] == 0 and call["max_tokens"] == 10
    assert call["ttft_ms"] is None, "TTFT is not measurable for non-streaming calls"
    assert call["prompt_payload"] is None and call["response_payload"] is None
    assert call["agent_name"] == "Planner" and call["trace_id"] == agent.trace_id
    ex = obs.storage.query("SELECT * FROM agent_executions WHERE execution_id=?", (agent.span_id,))[0]
    assert ex["llm_calls"] == 1 and ex["total_tokens"] == 15 and ex["tokens_estimated"] == 0
    llm_span = obs.storage.query("SELECT * FROM spans WHERE span_id=?", (call["span_id"],))[0]
    assert llm_span["kind"] == "llm" and llm_span["parent_span_id"] == agent.span_id


def test_missing_usage_is_stored_as_null(obs, fake_ollama):
    fake_ollama.include_usage = False
    _client().chat.completions.create(model="llama3.2", messages=[{"role": "user", "content": "hi"}])
    [call] = _calls(obs)
    assert call["input_tokens"] is None and call["output_tokens"] is None and call["total_tokens"] is None
    assert call["token_source"] is None


def test_estimation_is_optional_and_flagged(obs_factory, fake_ollama):
    obs = obs_factory(estimate_tokens=True)
    fake_ollama.include_usage = False
    fake_ollama.responder = lambda body: "x" * 40
    with obs.agent("AIAsk", "respond") as agent:
        _client().chat.completions.create(model="llama3.2", messages=[{"role": "user", "content": "y" * 80}])
    [call] = _calls(obs)
    assert call["token_source"] == "estimated"
    assert call["input_tokens"] == 20 and call["output_tokens"] == 10 and call["total_tokens"] == 30
    ex = obs.storage.query("SELECT * FROM agent_executions WHERE execution_id=?", (agent.span_id,))[0]
    assert ex["tokens_estimated"] == 1


def test_actual_usage_wins_over_estimation(obs_factory, fake_ollama):
    obs = obs_factory(estimate_tokens=True)
    _client().chat.completions.create(model="llama3.2", messages=[{"role": "user", "content": "hi"}])
    [call] = _calls(obs)
    assert call["token_source"] == "actual"


def test_token_estimation_helper():
    assert estimate_tokens(None) is None
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 400) == 100


def test_retries_are_counted_from_real_http_attempts(obs, fake_ollama):
    fake_ollama.fail_next = 1
    _client(max_retries=2).chat.completions.create(model="llama3.2", messages=[{"role": "user", "content": "hi"}])
    [call] = _calls(obs)
    assert call["status"] == "completed" and call["retry_count"] == 1
    events = obs.storage.get_events_for_trace(call["trace_id"])
    assert any(e["event_type"] == "retry_initiated" for e in events)


def test_failed_llm_call(obs, fake_ollama):
    fake_ollama.fail_next = 5
    with pytest.raises(openai.InternalServerError):
        with obs.agent("OutputDesigner", "generate_article") as agent:
            _client(max_retries=1).chat.completions.create(model="llama3.2", messages=[{"role": "user", "content": "hi"}])
    [call] = _calls(obs)
    assert call["status"] == "failed" and call["error_type"] == "openai.InternalServerError"
    assert call["retry_count"] == 1
    errors = obs.storage.get_errors_for_trace(agent.trace_id)
    assert len(errors) == 1 and errors[0]["retry_count"] == 1
    ex = obs.storage.query("SELECT * FROM agent_executions WHERE execution_id=?", (agent.span_id,))[0]
    assert ex["status"] == "failed" and ex["failed_operations"] == 1 and ex["retries"] == 1


def test_connection_error_when_ollama_down(obs):
    client = openai.OpenAI(base_url="http://127.0.0.1:9/v1", api_key="x", max_retries=0)
    with pytest.raises(openai.APIConnectionError):
        client.chat.completions.create(model="llama3.2", messages=[{"role": "user", "content": "hi"}])
    [call] = _calls(obs)
    assert call["status"] == "failed" and call["token_source"] is None


def test_streaming_records_ttft(obs, fake_ollama):
    stream = _client().chat.completions.create(model="llama3.2", stream=True,
                                               messages=[{"role": "user", "content": "hi"}])
    text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    assert text == "Hello"
    [call] = _calls(obs)
    assert call["streaming"] == 1 and call["ttft_ms"] is not None
    assert call["ttft_ms"] <= call["latency_ms"]
    assert call["response_chars"] == 5 and call["token_source"] is None


def test_payloads_only_when_enabled_and_redacted(obs_factory, fake_ollama):
    obs = obs_factory(store_payloads=True, payload_max_chars=50)
    _client().chat.completions.create(model="llama3.2",
                                      messages=[{"role": "user", "content": "key sk-abcdefghijklmnopqrstuvwxyz " + "z" * 100}])
    [call] = _calls(obs)
    assert "sk-abcdefghijklmnop" not in call["prompt_payload"]
    assert "[REDACTED]" in call["prompt_payload"] and "truncated" in call["prompt_payload"]


def test_generic_provider_call(obs):
    with obs_llm_call(provider="anthropic", model="claude-x", prompt_text="hello") as call:
        call.set_response_text("hi")
        call.set_usage(input_tokens=3, output_tokens=2)
    [row] = _calls(obs)
    assert row["provider"] == "anthropic" and row["total_tokens"] == 5 and row["token_source"] == "actual"
    assert row["cost_estimate"] is None  # no price configured -> unknown, not zero


def test_provider_detection():
    assert detect_provider("http://localhost:11434/v1") == "ollama"
    assert detect_provider("https://api.openai.com/v1") == "openai"
    assert detect_provider("http://my-host:8000/v1") == "my-host"
