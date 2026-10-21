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

Also included:
  * argument-aware contracts (`where=` + agentspec.matchers), severities and a
    3-way Decision (allow / block / require_approval), approval gates
  * live enforcement before a call runs: GuardedSession (re-checks the whole
    session) and FastGuard (incremental, cost independent of session length)
  * ready-made safety packs (agentspec.packs) and trace adapters for Anthropic,
    OpenAI, OpenTelemetry/OpenInference spans and plain dicts (agentspec.adapters)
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
    "FastGuard",
    "fast_guard",
    "Blocked",
    "ApprovalRequired",
    "matchers",
    "packs",
    "__version__",
]
