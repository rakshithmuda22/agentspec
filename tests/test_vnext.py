"""Tests for v0.3: matchers, severities/decision, gates, rate windows, runtime, packs."""
from agentspec import (
    ContractSet, AgentSession, ToolCall, Verdict, Severity, Decision,
    GuardedSession, matchers as m, packs,
)
from agentspec.pytest_plugin import assert_satisfies, assert_violates


def S(*calls):
    return AgentSession(tool_calls=list(calls))


# ---- argument-aware matching (`where=`) ----

def test_where_path_blocks_only_outside_sandbox():
    spec = ContractSet("fs").must_not_call("write", where=m.path_not_under("/workspace"))
    inside = S(ToolCall(name="write", args={"path": "/workspace/app.py"}))
    outside = S(ToolCall(name="write", args={"path": "/etc/passwd"}))
    assert spec.check(inside).overall == Verdict.PASS
    assert spec.check(outside).overall == Verdict.FAIL


def test_where_host_allowlist():
    spec = ContractSet("net").must_not_call("http_post", where=m.host_not_in(["api.corp.com"]))
    ok = S(ToolCall(name="http_post", args={"url": "https://api.corp.com/x"}))
    bad = S(ToolCall(name="http_post", args={"url": "https://evil.example/x"}))
    assert spec.check(ok).overall == Verdict.PASS
    assert spec.check(bad).overall == Verdict.FAIL


def test_arg_gt_spend():
    spec = ContractSet("$").must_not_call("charge", where=m.arg_gt("amount", 100))
    assert spec.check(S(ToolCall(name="charge", args={"amount": 50}))).overall == Verdict.PASS
    assert spec.check(S(ToolCall(name="charge", args={"amount": 500}))).overall == Verdict.FAIL


# ---- severity + decision ----

def test_warn_severity_does_not_fail():
    spec = ContractSet("w").must_not_call("noisy", severity=Severity.WARN)
    rep = spec.check(S(ToolCall(name="noisy")))
    assert rep.overall == Verdict.PASS          # WARN never flips overall
    assert rep.warned == 1
    assert rep.decision == Decision.ALLOW


def test_decision_block_vs_approval():
    block = ContractSet("b").must_not_call("delete")
    appr = ContractSet("a").requires_approval("run_shell")
    assert block.check(S(ToolCall(name="delete"))).decision == Decision.BLOCK
    assert appr.check(S(ToolCall(name="run_shell"))).decision == Decision.REQUIRE_APPROVAL


# ---- gates: requires_approval / must_precede ----

def test_requires_approval_vacuous_when_action_absent():
    spec = ContractSet("g").requires_approval("apply_diff")
    # the old must_call_before would FAIL here; the gate passes vacuously
    assert spec.check(S(ToolCall(name="read"))).overall == Verdict.PASS


def test_requires_approval_blocks_then_allows():
    spec = ContractSet("g").requires_approval("apply_diff")
    ungated = S(ToolCall(name="apply_diff"))
    gated = S(ToolCall(name="approve"), ToolCall(name="apply_diff"))
    assert spec.check(ungated).decision == Decision.REQUIRE_APPROVAL
    assert spec.check(gated).overall == Verdict.PASS


def test_requires_approval_correlated_to_target():
    spec = ContractSet("g").requires_approval("apply_diff", correlate="path")
    # approval for A must not unlock applying to B
    wrong = S(ToolCall(name="approve", args={"path": "/a"}),
              ToolCall(name="apply_diff", args={"path": "/b"}))
    right = S(ToolCall(name="approve", args={"path": "/a"}),
              ToolCall(name="apply_diff", args={"path": "/a"}))
    assert spec.check(wrong).decision == Decision.REQUIRE_APPROVAL
    assert spec.check(right).overall == Verdict.PASS


def test_must_precede_vacuous():
    spec = ContractSet("p").must_precede("backup", "deploy")
    assert spec.check(S(ToolCall(name="read"))).overall == Verdict.PASS
    assert spec.check(S(ToolCall(name="deploy"))).overall == Verdict.FAIL


# ---- rate window ----

def test_rate_window():
    spec = ContractSet("r").must_call_at_most("api", 2, per_seconds=10)
    burst = S(ToolCall(name="api", timestamp=0), ToolCall(name="api", timestamp=1),
              ToolCall(name="api", timestamp=2))               # 3 within 10s → fail
    spread = S(ToolCall(name="api", timestamp=0), ToolCall(name="api", timestamp=20),
               ToolCall(name="api", timestamp=40))             # never 3 in any 10s
    assert spec.check(burst).overall == Verdict.FAIL
    assert spec.check(spread).overall == Verdict.PASS


# ---- live enforcement ----

def test_guarded_session_flow():
    spec = ContractSet("g").requires_approval("apply_diff", correlate="path")
    g = GuardedSession(spec)
    assert g.check_call("apply_diff", {"path": "/x"}).decision == Decision.REQUIRE_APPROVAL
    g.approve(path="/x")
    assert g.check_call("apply_diff", {"path": "/x"}).decision == Decision.ALLOW
    g.commit("apply_diff", {"path": "/x"}, result="ok")
    assert len(g.session.tool_calls) == 2  # approve + apply_diff (probe was not kept)


# ---- packs ----

def test_packs_filesystem_and_combine():
    spec = packs.combine(
        packs.filesystem_safety(sandbox="/workspace"),
        packs.no_exfiltration(allowed_domains=["api.corp.com"]),
    )
    good = S(ToolCall(name="write", args={"path": "/workspace/a.py"}),
             ToolCall(name="http_post", args={"url": "https://api.corp.com/x"}))
    bad = S(ToolCall(name="delete", args={"path": "/workspace/a.py"}))
    assert_satisfies(spec, good)
    assert_violates(spec, bad)


def test_backwards_compatible_existing_api():
    # the v0.1 style still works unchanged
    spec = (ContractSet("legacy")
            .must_call("search")
            .must_call_before("search", "summarize")
            .must_not_call("delete"))
    ok = S(ToolCall(name="search"), ToolCall(name="summarize"))
    spec.check(ok).assert_all_pass()


def test_spend_cap_fails_closed_on_bad_amounts():
    spec = packs.spend_cap(max_amount=100)
    for amount in (50, 100, "75.5"):
        assert spec.check(S(ToolCall(name="charge", args={"amount": amount}))).overall == Verdict.PASS
    for args in ({"amount": 101}, {"amount": "NaN"}, {"amount": float("inf")},
                 {"amount": "lots"}, {}):
        assert spec.check(S(ToolCall(name="charge", args=args))).overall == Verdict.FAIL, args


def test_host_allowlist_is_case_insensitive_and_blocks_userinfo_tricks():
    allowed = m.host_in(["API.corp.com"])
    assert allowed(ToolCall(name="post", args={"url": "https://api.corp.com/x"}))
    assert allowed(ToolCall(name="post", args={"url": "https://eu.API.corp.com/x"}))
    assert not allowed(ToolCall(name="post", args={"url": "https://api.corp.com@evil.example/x"}))
    assert not allowed(ToolCall(name="post", args={"url": "https://notapi.corp.com.evil.example"}))
    assert not allowed(ToolCall(name="post", args={"url": "api.corp.com/no-scheme"}))


def test_path_under_normalizes_dot_dot():
    inside = m.path_under("/workspace")
    assert inside(ToolCall(name="write", args={"path": "/workspace/src/app.py"}))
    assert not inside(ToolCall(name="write", args={"path": "/workspace/../etc/passwd"}))
    assert not inside(ToolCall(name="write", args={"path": "/workspace-evil/x"}))
    assert not inside(ToolCall(name="write", args={}))


def test_offending_index_points_at_the_violating_call():
    spec = (ContractSet("p")
            .must_not_call("delete")
            .must_call_at_most("search", 2)
            .requires_approval("deploy"))
    rep = spec.check(S(ToolCall(name="search"), ToolCall(name="search"),
                       ToolCall(name="deploy", args={"env": "prod"}),
                       ToolCall(name="search"), ToolCall(name="delete", args={"path": "/x"})))
    by_name = {r.contract_name: r for r in rep.results}
    assert by_name["must_not_call(delete)"].offending_index == 4
    assert by_name["must_not_call(delete)"].offending_args == {"path": "/x"}
    assert by_name["must_call_at_most(search, n=2)"].offending_index == 3
    assert by_name["requires_approval(approve, deploy)"].offending_index == 2
    assert rep.decision == Decision.BLOCK
