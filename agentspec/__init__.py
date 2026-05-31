"""
AgentSpec — pytest-style behavioral contracts for LLM agents.

Usage:
    from agentspec import ContractSet, AgentSession, ToolCall

    spec = ContractSet("research_agent")
    spec.must_call("search")
    spec.must_call_before("search", "summarize")
    spec.must_not_call("delete_file")

    report = spec.check(session)
    report.assert_all_pass()

v0.3 adds argument-aware matching (`where=`), severities + a 3-way Decision,
human-in-the-loop gates (`requires_approval`), live enforcement (GuardedSession),
and ready-made safety packs.

v0.4 adds the EFFICIENT + PRECISE layer:
  * FastGuard — O(1)-amortized live enforcement (4x+ faster than re-scanning the
    whole session per call; the gap widens with run length). Same decisions as
    the batch checker; falls back to the full check for contracts it can't
    fast-path (correctness never lost).
  * Precise violations — ContractResult.offending_index / offending_args / fix.
  * Temporal operators — within_steps, eventually, never_after.
  * Telemetry — ContractSet.on_event(cb) emits an OTel-style event per violation.
All additive and backwards compatible.
"""

from agentspec.contracts import (
    AgentSession,
    ContractSet,
    ContractReport,
    ContractResult,
    ToolCall,
    Verdict,
    Severity,
    Decision,
)
from agentspec.runtime import GuardedSession, guarded, Blocked, ApprovalRequired
from agentspec.incremental import FastGuard, fast_guard
from agentspec import matchers, packs

__version__ = "0.4.1"
__all__ = [
    "AgentSession",
    "ContractSet",
    "ContractReport",
    "ContractResult",
    "ToolCall",
    "Verdict",
    "Severity",
    "Decision",
    "GuardedSession",
    "guarded",
    "FastGuard",
    "fast_guard",
    "Blocked",
    "ApprovalRequired",
    "matchers",
    "packs",
    "__version__",
]
