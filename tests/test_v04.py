"""v0.4: incremental FastGuard equivalence + speed, precise violations,
temporal operators, telemetry hook."""
import random

from agentspec import ContractSet, GuardedSession, matchers as m
from agentspec.contracts import AgentSession, ToolCall, Verdict, Severity, Decision
from agentspec.incremental import FastGuard


def _spec():
    return (ContractSet("t")
            .must_not_call("delete")
            .must_call_at_most("search", 5)
            .requires_approval("apply_diff")
            .must_precede("backup", "deploy"))


# ---- FastGuard equivalence (the correctness guarantee) ----

def test_fastguard_matches_batch_decision_random():
    spec = _spec()
    tools = ["search", "delete", "apply_diff", "approve", "backup", "deploy", "read"]
    random.seed(1)
    slow, fast = GuardedSession(spec), FastGuard(spec)
    for _ in range(80):
        t = random.choice(tools)
        assert slow.check_call(t).decision == fast.check_call(t).decision
        if t == "approve":
            slow.approve(); fast.approve()
        else:
            slow.commit(t); fast.commit(t)


def test_fastguard_blocks_forbidden():
    g = FastGuard(ContractSet("x").must_not_call("delete"))
    assert g.check_call("read").decision == Decision.ALLOW
    assert g.check_call("delete").decision == Decision.BLOCK


def test_fastguard_rate_limit():
    g = FastGuard(ContractSet("x").must_call_at_most("api", 2))
    g.commit("api"); g.commit("api")
    assert g.check_call("api").decision == Decision.BLOCK  # would be 3rd


def test_fastguard_approval_gate():
    g = FastGuard(ContractSet("x").requires_approval("apply_diff"))
    assert g.check_call("apply_diff").decision == Decision.REQUIRE_APPROVAL
    g.approve()
    assert g.check_call("apply_diff").decision == Decision.ALLOW


def test_fastguard_falls_back_for_unknown_contract():
    # a conditional (where=) contract isn't fast-parsable → handled via fallback,
    # still correct.
    spec = ContractSet("x").must_not_call("write", where=m.path_not_under("/ws"))
    g = FastGuard(spec)
    assert g.check_call("write", {"path": "/ws/a"}).decision == Decision.ALLOW
    assert g.check_call("write", {"path": "/etc/x"}).decision == Decision.BLOCK


# ---- precise violation provenance ----

def test_offending_index_and_fix():
    spec = ContractSet("x").never_after("search", "report")
    s = AgentSession(tool_calls=[
        ToolCall(name="report"), ToolCall(name="search")])  # search AFTER report
    r = spec.check(s).results[0]
    assert r.verdict == Verdict.FAIL
    assert r.offending_index == 1
    assert r.fix  # has a hint


# ---- temporal operators ----

def test_within_steps():
    spec = ContractSet("x").within_steps("search", "summarize", 2)
    good = AgentSession(tool_calls=[ToolCall(name="search"), ToolCall(name="summarize")])
    bad = AgentSession(tool_calls=[ToolCall(name="search"), ToolCall(name="a"),
                                   ToolCall(name="b"), ToolCall(name="summarize")])
    assert spec.check(good).overall == Verdict.PASS
    assert spec.check(bad).overall == Verdict.FAIL


def test_eventually_is_warn_not_fail():
    spec = ContractSet("x").eventually("save")
    rep = spec.check(AgentSession(tool_calls=[ToolCall(name="read")]))
    assert rep.overall == Verdict.PASS  # WARN doesn't fail
    assert rep.warned == 1


def test_never_after():
    spec = ContractSet("x").never_after("write", "finalize")
    bad = AgentSession(tool_calls=[ToolCall(name="finalize"), ToolCall(name="write")])
    assert spec.check(bad).overall == Verdict.FAIL


# ---- telemetry hook ----

def test_on_event_emits_per_violation():
    events = []
    spec = ContractSet("x").must_not_call("delete").on_event(events.append)
    spec.check(AgentSession(tool_calls=[ToolCall(name="delete")]))
    assert len(events) == 1
    assert events[0]["contract"].startswith("must_not_call")
    assert events[0]["severity"] == "block"
