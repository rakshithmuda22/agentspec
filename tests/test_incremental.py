"""FastGuard must agree with the batch checker on every contract, every step.

The differential test builds hundreds of random specs (with where= predicates,
correlated approvals, custom approver tools, severities, rolling windows) and
random call streams, and at every step compares FastGuard.check_call against
ContractSet.check on (committed calls + candidate): same verdict, severity,
message, offending index and offending args for every contract.
"""
import random

import pytest

from agentspec import ContractSet, FastGuard, GuardedSession, Severity, Decision, matchers as m
from agentspec.contracts import AgentSession, ToolCall, ContractResult, Verdict

TOOLS = ["read", "write", "delete", "search", "apply_diff", "approve",
         "backup", "deploy", "charge", "finalize", "manager_ok"]
SEVERITIES = [Severity.BLOCK, Severity.APPROVAL, Severity.WARN, Severity.AUDIT]
WHERES = [None, None, m.path_not_under("/ws"), m.arg_gt("amount", 100),
          m.arg_equals("env", "prod")]


def _random_spec(rng: random.Random) -> ContractSet:
    spec = ContractSet("fuzz")
    t = lambda: rng.choice(TOOLS)  # noqa: E731
    builders = [
        lambda: spec.must_not_call(t(), where=rng.choice(WHERES), severity=rng.choice(SEVERITIES)),
        lambda: spec.must_call_at_most(t(), rng.randint(0, 3), where=rng.choice(WHERES),
                                       per_seconds=rng.choice([None, 0, 2, 5.5, 10]),
                                       severity=rng.choice(SEVERITIES)),
        lambda: spec.must_precede(t(), t(), correlate=rng.choice([None, "path"]),
                                  where_second=rng.choice(WHERES),
                                  severity=rng.choice(SEVERITIES)),
        lambda: spec.requires_approval(t(), by=rng.choice(["approve", "manager_ok"]),
                                       correlate=rng.choice([None, "path"]),
                                       where=rng.choice(WHERES)),
        lambda: spec.never_after(t(), t(), severity=rng.choice(SEVERITIES)),
        lambda: spec.must_not_call_after(t(), t()),
        lambda: spec.must_call(t(), where=rng.choice(WHERES), severity=rng.choice(SEVERITIES)),
        lambda: spec.eventually(t()),
        # slow-path contracts (no incremental implementation) must also agree
        lambda: spec.must_call_before(t(), t()),
        lambda: spec.within_steps(t(), t(), rng.randint(1, 3)),
        lambda: spec.must_call_at_least(t(), rng.randint(1, 2)),
        lambda: spec.add("custom_len", lambda s: ContractResult(
            "custom_len", Verdict.PASS if len(s.tool_calls) < 15 else Verdict.FAIL, "len")),
    ]
    for _ in range(rng.randint(1, 7)):
        rng.choice(builders)()
    return spec


def _random_args(rng: random.Random) -> dict:
    args = {}
    if rng.random() < 0.7:
        args["path"] = rng.choice(["/ws/a", "/ws/b", "/etc/passwd", "/ws/../etc"])
    if rng.random() < 0.4:
        args["amount"] = rng.choice([5, 99, 100, 101, 500])
    if rng.random() < 0.4:
        args["env"] = rng.choice(["prod", "dev"])
    return args


def _key(r: ContractResult):
    return (r.contract_name, r.verdict, r.severity, r.message,
            r.offending_index, r.offending_args)


@pytest.mark.parametrize("seed", range(40))
def test_fastguard_matches_batch_checker(seed):
    rng = random.Random(seed)
    for _ in range(10):  # 10 specs per seed → 400 random specs in total
        spec = _random_spec(rng)
        guard = FastGuard(spec)
        committed: list[ToolCall] = []
        clock = 0.0
        stamp_mode = rng.choice(["monotonic", "monotonic", "missing", "shuffled", "none"])
        for _step in range(40):
            clock += rng.choice([0, 0.5, 1, 2, 3, 7])
            ts = {"monotonic": clock, "none": None,
                  "missing": None if rng.random() < 0.2 else clock,
                  "shuffled": clock - rng.choice([0, 0, 0, 4, 9])}[stamp_mode]
            name, args = rng.choice(TOOLS), _random_args(rng)

            fast = guard.check_call(name, args, timestamp=ts)
            batch = spec.check(AgentSession(
                tool_calls=committed + [ToolCall(name=name, args=args, timestamp=ts)]))
            assert [_key(r) for r in fast.results] == [_key(r) for r in batch.results]
            assert fast.decision == batch.decision

            action = rng.random()
            if action < 0.6:
                guard.commit(name, args, timestamp=ts)
                committed.append(ToolCall(name=name, args=args, timestamp=ts))
            elif action < 0.75:
                approval = {"path": args["path"]} if "path" in args else {}
                guard.approve(**approval)
                committed.append(ToolCall(name="approve", args=approval))
            # else: probe only — a refused call must not change state


def test_fastguard_matches_guarded_session_on_regressions():
    """Specific cases where an earlier FastGuard disagreed with the batch checker."""
    cases = [
        # correlated approval: approving /a must not unlock /b
        (ContractSet("x").requires_approval("apply_diff", correlate="path"),
         [("approve", {"path": "/a"})], ("apply_diff", {"path": "/b"}), Decision.REQUIRE_APPROVAL),
        # WARN severity never blocks
        (ContractSet("x").must_not_call("noisy", severity=Severity.WARN),
         [], ("noisy", {}), Decision.ALLOW),
        # where= on a budget only counts matching calls
        (ContractSet("x").must_call_at_most("charge", 1, where=m.arg_gt("amount", 100)),
         [("charge", {"amount": 5})], ("charge", {"amount": 6}), Decision.ALLOW),
        # custom approver tool committed as a normal call satisfies by=
        (ContractSet("x").requires_approval("deploy", by="manager_ok"),
         [("manager_ok", {})], ("deploy", {}), Decision.ALLOW),
        # a plain approve() does not satisfy a gate that needs by="manager_ok"
        (ContractSet("x").requires_approval("deploy", by="manager_ok"),
         [("approve", {})], ("deploy", {}), Decision.REQUIRE_APPROVAL),
        # where_second limits which calls are gated
        (ContractSet("x").must_precede("backup", "deploy", where_second=m.arg_equals("env", "prod")),
         [], ("deploy", {"env": "dev"}), Decision.ALLOW),
    ]
    for spec, history, (name, args), expected in cases:
        slow, fast = GuardedSession(spec), FastGuard(spec)
        for hname, hargs in history:
            if hname == "approve":
                slow.approve(**hargs)
                fast.approve(**hargs)
            else:
                slow.commit(hname, hargs)
                fast.commit(hname, hargs)
        assert slow.check_call(name, args).decision == expected
        assert fast.check_call(name, args).decision == expected


def test_fastguard_work_per_check_is_independent_of_session_length():
    """Count predicate evaluations: the batch checker re-evaluates where= on
    every past call, FastGuard only on the candidate."""
    evaluations = {"n": 0}

    def outside_ws(call):
        evaluations["n"] += 1
        return not str(call.args.get("path", "")).startswith("/ws/")

    spec = (ContractSet("live")
            .must_not_call("write", where=outside_ws)
            .must_call_at_most("write", 10_000)
            .requires_approval("deploy", correlate="env"))
    fast, slow = FastGuard(spec), GuardedSession(spec)
    for i in range(2_000):
        fast.commit("write", {"path": f"/ws/f{i}"})
        slow.commit("write", {"path": f"/ws/f{i}"})

    evaluations["n"] = 0
    assert fast.check_call("write", {"path": "/ws/new"}).decision == Decision.ALLOW
    assert evaluations["n"] == 1

    evaluations["n"] = 0
    assert slow.check_call("write", {"path": "/ws/new"}).decision == Decision.ALLOW
    assert evaluations["n"] == 2_001


def test_fast_path_coverage_and_fallback():
    spec = (ContractSet("x")
            .must_not_call("delete")
            .must_call_at_most("api", 3, per_seconds=60)
            .requires_approval("deploy")
            .never_after("search", "finalize")
            .must_call_before("search", "summarize"))  # no incremental version
    g = FastGuard(spec)
    assert g.fast_path_contracts == [
        "must_not_call(delete)",
        "must_call_at_most(api, n=3, per_seconds=60)",
        "requires_approval(approve, deploy)",
        "never_after(search, finalize)",
    ]


def test_fastguard_on_violation_and_telemetry():
    seen, events = [], []
    spec = ContractSet("x").must_not_call("delete").on_event(events.append)
    g = FastGuard(spec, on_violation=seen.append)
    g.check_call("read")
    assert seen == [] and events == []
    g.check_call("delete")
    assert len(seen) == 1 and seen[0].decision == Decision.BLOCK
    assert events[0]["contract"] == "must_not_call(delete)"
    assert events[0]["offending_index"] == 0


@pytest.mark.parametrize("guard_cls", [GuardedSession, FastGuard])
def test_enforce_raises_typed_exceptions(guard_cls):
    from agentspec import Blocked, ApprovalRequired
    spec = (ContractSet("ops")
            .must_not_call("drop_table")
            .requires_approval("deploy", correlate="env"))
    g = guard_cls(spec)
    assert g.enforce("read").decision == Decision.ALLOW
    with pytest.raises(Blocked) as blocked:
        g.enforce("drop_table")
    assert blocked.value.report.decision == Decision.BLOCK
    with pytest.raises(ApprovalRequired):
        g.enforce("deploy", {"env": "prod"})
    g.approve(env="prod")
    g.enforce("deploy", {"env": "prod"})
    with pytest.raises(ApprovalRequired):
        g.enforce("deploy", {"env": "staging"})  # approval was for prod only
    assert [c.name for c in g.session.tool_calls] == ["approve"]  # enforce never commits
