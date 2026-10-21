"""
agentspec/adapters/openai.py — Convert OpenAI tool-calling traces into AgentSession.

Most agents in the wild use OpenAI's chat-completions tool-calling format (or an
API that mirrors it: Azure OpenAI, Groq, Together, OpenRouter, vLLM, Ollama).
This adapter turns those traces into an AgentSession so AgentSpec's deterministic
contracts apply to them — no `openai` dependency needed (works on the response
objects OR plain recorded dicts, so it runs against fixtures in CI).

OpenAI shape (the part we care about):
    choices[].message.tool_calls[] = {
        "id": "...", "type": "function",
        "function": {"name": "search", "arguments": "{\"q\": \"x\"}"}  # args = JSON STRING
    }

Two entry points, mirroring the Anthropic adapter:
  from_openai_response(resp)   — one ChatCompletion (its choices' tool_calls),
                                 or one Responses API response (its
                                 `function_call` output items)
  from_openai_messages(msgs)   — a full conversation; every assistant turn's
                                 tool_calls in order (a multi-turn tool-use loop).
                                 Responses API `function_call` items in the
                                 list are picked up too.

Example:
    from openai import OpenAI
    from agentspec import ContractSet
    from agentspec.adapters.openai import from_openai_response

    resp = OpenAI().chat.completions.create(model=MODEL, tools=[...],
                                            messages=[{"role": "user", "content": "..."}])
    session = from_openai_response(resp)
    ContractSet("agent").must_call("search").must_not_call("delete").check(session).assert_all_pass()
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from agentspec.contracts import AgentSession, ToolCall


def _coerce(obj: Any) -> Any:
    """Accept SDK pydantic models OR plain dicts/fixtures."""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return obj


def _parse_args(raw: Any) -> dict:
    """OpenAI puts function args as a JSON STRING. Parse leniently → dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"_value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw}  # keep it; don't lose data on malformed args
    return {}


def _tool_calls_from_message(message: Any) -> list[ToolCall]:
    """Extract tool_calls from one assistant message (in order)."""
    m = _coerce(message)
    if not isinstance(m, dict):
        return []
    tcs = m.get("tool_calls") or []
    out: list[ToolCall] = []
    for tc in tcs:
        t = _coerce(tc)
        if not isinstance(t, dict):
            continue
        fn = _coerce(t.get("function") or {})
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name:
            continue
        args = _parse_args(fn.get("arguments") if isinstance(fn, dict) else None)
        out.append(ToolCall(name=name, args=args))
    return out


def _function_call_item(item: Any) -> list[ToolCall]:
    """A Responses API output item of type 'function_call' → [ToolCall]."""
    it = _coerce(item)
    if not isinstance(it, dict) or it.get("type") != "function_call":
        return []
    name = it.get("name")
    if not isinstance(name, str) or not name:
        return []
    return [ToolCall(name=name, args=_parse_args(it.get("arguments")))]


def from_openai_response(response: Any, spec_name: str = "agent") -> AgentSession:
    """Convert one ChatCompletion (every tool_call in every choice, in order) or
    one Responses API response (every `function_call` output item, in order)
    into an AgentSession."""
    resp = _coerce(response)
    calls: list[ToolCall] = []
    if isinstance(resp, dict) and isinstance(resp.get("output"), list):
        for item in resp["output"]:
            calls.extend(_function_call_item(item))
        return AgentSession(tool_calls=calls, metadata={"adapter": "openai", "spec": spec_name})
    choices = resp.get("choices", []) if isinstance(resp, dict) else []
    for ch in choices:
        c = _coerce(ch)
        msg = c.get("message") if isinstance(c, dict) else None
        if msg is not None:
            calls.extend(_tool_calls_from_message(msg))
    return AgentSession(tool_calls=calls, metadata={"adapter": "openai", "spec": spec_name})


def from_openai_messages(messages: Iterable[Any], spec_name: str = "agent") -> AgentSession:
    """Convert a full conversation (multi-turn tool-use loop) into an AgentSession
    — every assistant turn's tool_calls in chronological order."""
    calls: list[ToolCall] = []
    for msg in messages:
        m = _coerce(msg)
        if isinstance(m, dict) and m.get("type") == "function_call":
            calls.extend(_function_call_item(m))
            continue
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        if role == "assistant":
            calls.extend(_tool_calls_from_message(m))
    return AgentSession(tool_calls=calls, metadata={"adapter": "openai", "spec": spec_name})
