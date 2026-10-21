"""Tests for the OpenAI + generic/OTel adapters (run on plain fixtures, no SDKs)."""
from agentspec.adapters.openai import from_openai_response, from_openai_messages
from agentspec.adapters.generic import from_dicts, from_otel_spans


# ---- OpenAI ----

def test_openai_response_extracts_tool_calls_with_json_args():
    resp = {"choices": [{"message": {"tool_calls": [
        {"type": "function", "function": {"name": "search",
                                          "arguments": '{"q": "india ai"}'}},
        {"type": "function", "function": {"name": "summarize", "arguments": "{}"}},
    ]}}]}
    s = from_openai_response(resp)
    assert s.call_names() == ["search", "summarize"]
    assert s.calls("search")[0].args == {"q": "india ai"}


def test_openai_messages_multi_turn_order():
    convo = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "a", "arguments": "{}"}}]},
        {"role": "tool", "content": "x"},
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "b", "arguments": '{"k": 1}'}}]},
        {"role": "assistant", "content": "done"},  # no tool calls
    ]
    s = from_openai_messages(convo)
    assert s.call_names() == ["a", "b"]
    assert s.calls("b")[0].args == {"k": 1}


def test_openai_malformed_args_preserved_not_crashed():
    resp = {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "x", "arguments": "{not json"}}]}}]}
    s = from_openai_response(resp)
    assert s.call_names() == ["x"]
    assert "_raw" in s.calls("x")[0].args  # kept, didn't blow up


# ---- generic ----

def test_from_dicts():
    s = from_dicts([
        {"name": "search", "args": {"q": "x"}},
        {"name": "write", "arguments": '{"path": "/a"}', "result": "ok"},
    ])
    assert s.call_names() == ["search", "write"]
    assert s.calls("write")[0].args == {"path": "/a"}


# ---- OpenTelemetry / OpenInference ----

def test_otel_tool_spans_ordered_by_start():
    spans = [
        {"name": "summarize", "start_time": 200,
         "attributes": {"openinference.span.kind": "TOOL", "tool.name": "summarize",
                        "tool.parameters": "{}"}},
        {"name": "search", "start_time": 100,
         "attributes": {"openinference.span.kind": "TOOL", "tool.name": "search",
                        "tool.parameters": '{"q": "x"}'}},
        {"name": "llm-call", "start_time": 50,
         "attributes": {"openinference.span.kind": "LLM"}},  # not a tool → ignored
    ]
    s = from_otel_spans(spans)
    assert s.call_names() == ["search", "summarize"]  # ordered by start_time
    assert s.calls("search")[0].args == {"q": "x"}


def test_otel_ignores_non_tool_spans():
    spans = [{"name": "chain", "attributes": {"openinference.span.kind": "CHAIN"}}]
    assert from_otel_spans(spans).call_names() == []
