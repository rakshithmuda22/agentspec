"""
agentspec/runtime.py — enforce a ContractSet LIVE, gating actions before they run.

Where ``ContractSet.check`` audits a finished session, ``GuardedSession`` lets you
ask "is this next call allowed?" *before* executing it:

    g = GuardedSession(spec)
    decision = g.check_call("apply_diff", {"path": "/workspace/app.py"}).decision
    if decision is Decision.REQUIRE_APPROVAL:
        ...ask a human...; g.approve(path="/workspace/app.py")
    g.commit("apply_diff", {"path": "/workspace/app.py"}, result="ok")

``check_call`` evaluates a *candidate* call without keeping it (so a refused call
never poisons the session); ``commit`` records it for real; ``approve`` records an
operator go-ahead (optionally correlated to a target).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from .contracts import AgentSession, ToolCall, ContractSet, ContractReport, Decision


class Blocked(Exception):
    """A tool call was refused by a BLOCK-severity contract."""


class ApprovalRequired(Exception):
    """A tool call needs human approval before it may proceed."""


class GuardedSession:
    def __init__(self, contracts: ContractSet, on_violation: Optional[Callable] = None):
        self.contracts = contracts
        self.session = AgentSession(tool_calls=[])
        self.on_violation = on_violation

    def report(self) -> ContractReport:
        return self.contracts.check(self.session)

    def check_call(self, name: str, args: Optional[dict] = None,
                   timestamp: Optional[float] = None) -> ContractReport:
        """Decision for performing `name(args)` NOW, without committing it."""
        self.session.tool_calls.append(ToolCall(name=name, args=args or {}, timestamp=timestamp))
        try:
            rep = self.contracts.check(self.session)
        finally:
            self.session.tool_calls.pop()
        if rep.decision is not Decision.ALLOW and self.on_violation:
            self.on_violation(rep)
        return rep

    def commit(self, name: str, args: Optional[dict] = None, result: Any = "",
               timestamp: Optional[float] = None) -> ContractReport:
        self.session.tool_calls.append(
            ToolCall(name=name, args=args or {}, result=result, timestamp=timestamp)
        )
        return self.contracts.check(self.session)

    def approve(self, **args: Any) -> None:
        """Record an operator approval. Pass the correlated key to tie it to one
        target, e.g. ``approve(path="/workspace/app.py")``."""
        self.session.tool_calls.append(ToolCall(name="approve", args=args))


def guarded(contracts: ContractSet) -> GuardedSession:
    return GuardedSession(contracts)
