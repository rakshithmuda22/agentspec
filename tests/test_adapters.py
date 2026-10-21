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
                        "input.value": "{}"}},
        {"name": "search", "start_time": 100,
         "attributes": {"openinference.span.kind": "TOOL", "tool.name": "search",
                        "input.value": '{"q": "x"}', "output.value": "3 hits",
                        # the tool's parameter SCHEMA, not the call's args
                        "tool.parameters": '{"q": {"type": "string"}}'}},
        {"name": "llm-call", "start_time": 50,
         "attributes": {"openinference.span.kind": "LLM"}},  # not a tool → ignored
    ]
    s = from_otel_spans(spans)
    assert s.call_names() == ["search", "summarize"]  # ordered by start_time
    assert s.calls("search")[0].args == {"q": "x"}  # from input.value, not the schema
    assert s.calls("search")[0].result == "3 hits"


def test_otel_genai_semconv_execute_tool_spans():
    spans = [
        {"name": "chat claude-sonnet-5-5", "start_time": 1,
         "attributes": {"gen_ai.operation.name": "chat"}},
        {"name": "execute_tool refund", "start_time": 3,
         "attributes": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "refund",
                        "gen_ai.tool.call.arguments": {"order_id": "5582", "amount": 240},
                        "gen_ai.tool.call.result": {"ok": True}}},
        {"name": "execute_tool lookup_order", "start_time": 2,
         "attributes": {"gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": "lookup_order",
                        "gen_ai.tool.call.arguments": '{"order_id": "5582"}'}},
    ]
    s = from_otel_spans(spans)
    assert s.call_names() == ["lookup_order", "refund"]
    assert s.calls("refund")[0].args == {"order_id": "5582", "amount": 240}
    assert s.calls("refund")[0].result == '{"ok": true}'


def test_otel_explicit_non_tool_kind_is_ignored_even_with_tool_name():
    spans = [{"name": "agent", "attributes": {"openinference.span.kind": "AGENT",
                                               "tool.name": "planner"}}]
    assert from_otel_spans(spans).call_names() == []


def test_openai_responses_api_function_calls():
    resp = {"object": "response", "output": [
        {"type": "reasoning", "summary": []},
        {"type": "function_call", "call_id": "c1", "name": "lookup_order",
         "arguments": '{"order_id": "5582"}'},
        {"type": "message", "role": "assistant", "content": []},
        {"type": "function_call", "call_id": "c2", "name": "process_refund",
         "arguments": '{"amount": 240}'},
    ]}
    s = from_openai_response(resp)
    assert s.call_names() == ["lookup_order", "process_refund"]
    assert s.calls("process_refund")[0].args == {"amount": 240}

    items = [{"role": "user", "content": "refund 5582"}] + resp["output"] + [
        {"type": "function_call_output", "call_id": "c2", "output": "ok"}]
    assert from_openai_messages(items).call_names() == ["lookup_order", "process_refund"]


def test_otel_ignores_non_tool_spans():
    spans = [{"name": "chain", "attributes": {"openinference.span.kind": "CHAIN"}}]
    assert from_otel_spans(spans).call_names() == []
