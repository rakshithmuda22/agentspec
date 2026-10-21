"""
agentspec/adapters/generic.py — framework-agnostic + OpenTelemetry trace adapters.

Two ways in for "everything else":

1. from_dicts([...]) — the simplest possible: a plain list of
   {"name": ..., "args": {...}, "result": ..., "timestamp": ...}. Use this from
   any framework (LangChain, LlamaIndex, CrewAI, a homegrown loop) by logging
   your tool calls as dicts. Zero coupling.

2. from_otel_spans(spans) — OpenTelemetry spans, so you can run contracts
   against RECORDED PRODUCTION TRACES, not just test runs. Two conventions
   are understood:
     * OpenTelemetry GenAI semantic conventions: `gen_ai.operation.name` =
       "execute_tool", `gen_ai.tool.name`, `gen_ai.tool.call.arguments`,
       `gen_ai.tool.call.result`
     * OpenInference (Arize/Phoenix): `openinference.span.kind` = "TOOL",
       `tool.name`, arguments in `input.value`, result in `output.value`
   (`tool.parameters` is deliberately ignored: in OpenInference it is the
   tool's parameter *schema*, not the arguments of the call.)

No otel dependency — works on span dicts or any object exposing .name/.attributes.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from agentspec.contracts import AgentSession, ToolCall


def from_dicts(items: Iterable[dict], spec_name: str = "agent") -> AgentSession:
    """Build an AgentSession from plain dicts. Each item needs at least `name`;
    `args`/`result`/`timestamp`/`step` are optional."""
    calls: list[ToolCall] = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        name = it.get("name") or it.get("tool") or it.get("function")
        if not isinstance(name, str) or not name:
            continue
        args = it.get("args") or it.get("arguments") or it.get("input") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = {"_value": args}
        calls.append(ToolCall(name=name, args=args,
                              result=str(it.get("result", "")),
                              step=it.get("step", i),
                              timestamp=it.get("timestamp")))
    return AgentSession(tool_calls=calls, metadata={"adapter": "generic", "spec": spec_name})


# ---- OpenTelemetry / OpenInference ------------------------------------------

def _span_attr(span: Any, *keys: str) -> Any:
    """Read an attribute from a span dict/object, trying several key spellings.
    Supports flat attribute dicts (OTel) and nested objects."""
    attrs = None
    if isinstance(span, dict):
        attrs = span.get("attributes") or span.get("attrs") or span
    else:
        attrs = getattr(span, "attributes", None) or {}
    if not isinstance(attrs, dict):
        try:
            attrs = dict(attrs)
        except Exception:
            return None
    for k in keys:
        if k in attrs and attrs[k] not in (None, ""):
            return attrs[k]
    return None


_NAME_KEYS = ("gen_ai.tool.name", "tool.name", "tool_name")
_ARG_KEYS = ("gen_ai.tool.call.arguments", "input.value", "tool_call.function.arguments",
             "tool.arguments")
_RESULT_KEYS = ("gen_ai.tool.call.result", "output.value", "tool.result")


def _is_tool_span(span: Any) -> bool:
    if _span_attr(span, "gen_ai.operation.name") == "execute_tool":
        return True
    kind = _span_attr(span, "openinference.span.kind", "span.kind", "openinference_span_kind")
    if isinstance(kind, str):
        return kind.upper() == "TOOL"
    # no span kind recorded: treat it as a tool span if it names a tool
    return _span_attr(span, *_NAME_KEYS) is not None


def from_otel_spans(spans: Iterable[Any], spec_name: str = "agent") -> AgentSession:
    """Convert OpenTelemetry (GenAI semconv) or OpenInference spans into an
    AgentSession. Only tool-execution spans become ToolCalls; they are ordered
    by `start_time` when present (spans without one keep their input order,
    after the timed ones)."""
    rows = []
    for sp in spans:
        if not _is_tool_span(sp):
            continue
        name = _span_attr(sp, *_NAME_KEYS)
        if not isinstance(name, str) or not name:
            # span objects often carry .name directly
            name = getattr(sp, "name", None) if not isinstance(sp, dict) else sp.get("name")
        if not isinstance(name, str) or not name:
            continue
        raw_args = _span_attr(sp, *_ARG_KEYS)
        args: dict = {}
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                p = json.loads(raw_args)
                args = p if isinstance(p, dict) else {"_value": p}
            except Exception:
                args = {"_raw": raw_args}
        result = _span_attr(sp, *_RESULT_KEYS)
        if result is None:
            result = ""
        elif not isinstance(result, str):
            result = json.dumps(result, default=str)
        start = (sp.get("start_time") if isinstance(sp, dict)
                 else getattr(sp, "start_time", None))
        rows.append((start, ToolCall(name=name, args=args, result=result)))
    # order by start time when present (None sorts stable/last)
    rows.sort(key=lambda r: (r[0] is None, r[0]))
    return AgentSession(tool_calls=[tc for _s, tc in rows],
                        metadata={"adapter": "otel", "spec": spec_name})
