"""
pytest_plugin.py — AgentSpec as a pytest plugin.

Register this in conftest.py:
    pytest_plugins = ["pytest_plugin"]

Or install via pyproject.toml entry_points for automatic discovery.

Provides the `contract_spec` fixture factory and the `agent_session` fixture.
"""
from __future__ import annotations
import pytest
from agentspec.contracts import ContractSet, AgentSession, ToolCall


def _fmt(report) -> str:
    lines = [f"AgentSpec '{report.spec_name}' "
             f"(decision={report.decision.value}):"]
    for r in report.results:
        lines.append(f"  [{r.verdict.value}] {r.contract_name}"
                     + (f" — {r.message}" if r.message else ""))
    return "\n".join(lines)


def assert_satisfies(spec: ContractSet, session: AgentSession, msg: str = ""):
    """Assert the session passes every (non-advisory) contract. Use in CI."""
    __tracebackhide__ = True
    report = spec.check(session)
    assert report.overall.value == "PASS", (msg + "\n" if msg else "") + _fmt(report)
    return report


def assert_violates(spec: ContractSet, session: AgentSession, contract: str | None = None):
    """Assert the session breaks at least one contract (optionally a named one)."""
    __tracebackhide__ = True
    report = spec.check(session)
    assert report.overall.value == "FAIL", "expected a violation, but all passed\n" + _fmt(report)
    if contract is not None:
        names = [r.contract_name for r in report.results if r.verdict.value == "FAIL"]
        assert any(contract in n for n in names), \
            f"expected a failure matching {contract!r}, got {names}"
    return report


@pytest.fixture
def contract_spec():
    """
    Fixture factory for ContractSet.

    Usage in tests:
        def test_my_agent(contract_spec):
            spec = contract_spec("my_agent")
            spec.must_call("search")
            ...
            report = spec.check(session)
            report.assert_all_pass()
    """
    def _make_spec(name: str) -> ContractSet:
        return ContractSet(name)
    return _make_spec


@pytest.fixture
def agent_session():
    """
    Fixture factory for AgentSession from a list of tool names.

    Usage in tests:
        def test_my_agent(agent_session):
            session = agent_session("search", "summarize", "write_report")
            ...
    """
    def _make_session(*tool_names: str, **metadata) -> AgentSession:
        return AgentSession(
            tool_calls=[ToolCall(name=name, step=i) for i, name in enumerate(tool_names)],
            metadata=metadata,
        )
    return _make_session


@pytest.fixture
def assert_contracts():
    """
    Fixture that provides a one-call contract checker.
    Builds a spec from a dict, checks a session, raises on failure.

    Usage:
        def test_agent(assert_contracts, agent_session):
            session = agent_session("search", "summarize")
            assert_contracts(session, {
                "must_call": ["search"],
                "must_not_call": ["delete_file"],
                "must_call_before": [("search", "summarize")],
            })
    """
    def _assert(session: AgentSession, rules: dict, name: str = "inline_spec") -> None:
        spec = ContractSet(name)
        for tool in rules.get("must_call", []):
            spec.must_call(tool)
        for tool in rules.get("must_not_call", []):
            spec.must_not_call(tool)
        for first, second in rules.get("must_call_before", []):
            spec.must_call_before(first, second)
        for tool, n in rules.get("must_call_at_most", []):
            spec.must_call_at_most(tool, n)
        for tool, n in rules.get("must_call_at_least", []):
            spec.must_call_at_least(tool, n)
        for tool, n in rules.get("must_call_exactly", []):
            spec.must_call_exactly(tool, n)
        spec.check(session).assert_all_pass()

    return _assert
