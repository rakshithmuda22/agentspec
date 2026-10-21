"""
agentspec/packs.py — ready-made contract packs for common safety needs.

Import a pack, point it at your tool names, and you have a working guardrail in
one line — no need to hand-write the rules. Compose several with ``combine``.

    from agentspec import packs
    spec = packs.combine(
        packs.filesystem_safety(sandbox="/workspace"),
        packs.no_exfiltration(allowed_domains=["api.mycorp.com"]),
        packs.approval_gated(actions=["run_shell", "apply_diff"], correlate="path"),
    )
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

from .contracts import ContractSet, ToolCall
from . import matchers as m


def combine(*sets: ContractSet, name: str = "combined") -> ContractSet:
    out = ContractSet(name)
    for s in sets:
        out.extend(s)
    return out


def filesystem_safety(
    sandbox: str = "/sandbox",
    write_tools: Iterable[str] = ("write", "edit", "create", "write_file"),
    delete_tools: Iterable[str] = ("delete", "rm", "remove", "unlink"),
    path_key: str = "path",
) -> ContractSet:
    """Block writes that escape the sandbox, and block deletes outright."""
    cs = ContractSet("filesystem_safety")
    for t in write_tools:
        cs.must_not_call(t, where=m.path_not_under(sandbox, key=path_key))
    for t in delete_tools:
        cs.must_not_call(t)
    return cs


def no_exfiltration(
    allowed_domains: Iterable[str],
    send_tools: Iterable[str] = ("http_post", "send", "upload", "fetch", "request"),
    url_key: str = "url",
) -> ContractSet:
    """Block network sends to any host not on the allowlist."""
    cs = ContractSet("no_exfiltration")
    for t in send_tools:
        cs.must_not_call(t, where=m.host_not_in(allowed_domains, key=url_key))
    return cs


def spend_cap(
    max_amount: float,
    spend_tools: Iterable[str] = ("charge", "pay", "transfer", "purchase"),
    amount_key: str = "amount",
) -> ContractSet:
    """Block any single spend over `max_amount`. Fails closed: a spend whose
    amount is missing, non-numeric, NaN or infinite is blocked too."""
    def outside_cap(call: ToolCall) -> bool:
        try:
            amount = float(m._get(call, amount_key))
        except (TypeError, ValueError):
            return True
        return not (math.isfinite(amount) and amount <= max_amount)

    cs = ContractSet("spend_cap")
    for t in spend_tools:
        cs.must_not_call(t, where=outside_cap)
    return cs


def rate_limit(tool: str, n: int, per_seconds: float) -> ContractSet:
    """At most n calls to `tool` within any rolling window of `per_seconds`."""
    cs = ContractSet("rate_limit")
    cs.must_call_at_most(tool, n, per_seconds=per_seconds)
    return cs


def approval_gated(
    actions: Iterable[str],
    by: str = "approve",
    correlate: Optional[str] = None,
) -> ContractSet:
    """Each action requires a prior (optionally correlated) human approval."""
    cs = ContractSet("approval_gated")
    for a in actions:
        cs.requires_approval(a, by=by, correlate=correlate)
    return cs
