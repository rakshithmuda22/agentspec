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
and ready-made safety packs. All additive and backwards compatible.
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
from agentspec import matchers, packs

__version__ = "0.3.0"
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
    "Blocked",
    "ApprovalRequired",
    "matchers",
    "packs",
    "__version__",
]
