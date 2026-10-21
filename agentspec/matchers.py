"""
agentspec/matchers.py — argument-aware predicates ("matchers") for contracts.

A matcher is a ``Callable[[ToolCall], bool]``. Pass one as ``where=`` to any
contract to make the rule depend on the call's *arguments*, not just its name —
this is what lets you express real safety policies like "don't write outside the
sandbox" or "don't POST to a non-allowlisted host". Pure stdlib, deterministic.

    from agentspec import matchers as m
    spec.must_not_call("write", where=m.path_not_under("/workspace"))
    spec.must_not_call("http_post", where=m.host_not_in(["api.mycorp.com"]))
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

from .contracts import ToolCall

Matcher = Callable[[ToolCall], bool]


def _get(call: ToolCall, key: str) -> Any:
    """Read args[key], supporting dotted paths into nested dicts (a.b.c)."""
    cur: Any = call.args if isinstance(call.args, dict) else {}
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def always() -> Matcher:
    return lambda c: True


def never() -> Matcher:
    return lambda c: False


def arg_equals(key: str, value: Any) -> Matcher:
    return lambda c: _get(c, key) == value


def arg_in(key: str, values: Iterable[Any]) -> Matcher:
    vs = set(values)
    return lambda c: _get(c, key) in vs


def arg_not_in(key: str, values: Iterable[Any]) -> Matcher:
    vs = set(values)
    return lambda c: _get(c, key) not in vs


def arg_matches(key: str, pattern: str) -> Matcher:
    rx = re.compile(pattern)
    return lambda c: bool(rx.search(str(_get(c, key) if _get(c, key) is not None else "")))


def arg_gt(key: str, n: float) -> Matcher:
    def f(c: ToolCall) -> bool:
        v = _get(c, key)
        try:
            return float(v) > n
        except (TypeError, ValueError):
            return False
    return f


def _norm(p: str) -> str:
    return os.path.abspath(os.path.expanduser(str(p)))


def path_under(root: str, key: str = "path") -> Matcher:
    """True when args[key] is inside `root` (the safe case).

    Paths are normalized with os.path.abspath, so `..` segments can't escape
    the root; relative paths resolve against the current working directory.
    Symlinks are NOT resolved (this checks the path string the agent asked
    for, not the filesystem). A missing path counts as outside the root."""
    root_abs = _norm(root)

    def f(c: ToolCall) -> bool:
        v = _get(c, key)
        if not v:
            return False
        p = _norm(v)
        return p == root_abs or p.startswith(root_abs + os.sep)
    return f


def path_not_under(root: str, key: str = "path") -> Matcher:
    """True when args[key] escapes `root` (the case you usually want to block)."""
    inside = path_under(root, key)
    return lambda c: not inside(c)


def host_in(allowed: Iterable[str], key: str = "url") -> Matcher:
    """True when args[key] is a URL whose host is an allowed domain or a
    subdomain of one. URLs without a scheme have no host and never match."""
    al = {d.lower().rstrip(".") for d in allowed}

    def f(c: ToolCall) -> bool:
        v = _get(c, key)
        if not v:
            return False
        host = (urlparse(str(v)).hostname or "").rstrip(".")
        return any(host == d or host.endswith("." + d) for d in al)
    return f


def host_not_in(allowed: Iterable[str], key: str = "url") -> Matcher:
    """True when args[key] is NOT on the allowlist (the case you usually block)."""
    inside = host_in(allowed, key)
    return lambda c: not inside(c)


def all_of(*ms: Matcher) -> Matcher:
    return lambda c: all(m(c) for m in ms)


def any_of(*ms: Matcher) -> Matcher:
    return lambda c: any(m(c) for m in ms)


def not_(m: Matcher) -> Matcher:
    return lambda c: not m(c)
