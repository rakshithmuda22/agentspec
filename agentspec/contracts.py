"""
agentspec/contracts.py — Contract definitions and assertion engine.

AgentSpec lets you write STRUCTURAL contracts about LLM agent behavior.
These are not quality metrics (no LLM-graded hallucination scores).
They are deterministic pass/fail assertions about tool-call sequences.

Example usage:
    from agentspec.contracts import AgentSession, ContractSet

    spec = ContractSet("research_agent")
    spec.must_call("search")
    spec.must_call_before("search", "summarize")
    spec.must_not_call("delete_file")
    spec.must_call_at_most("search", n=3)

    session = AgentSession(tool_calls=[
        ToolCall(name="search", args={"query": "India AI"}, result="..."),
        ToolCall(name="summarize", args={}, result="..."),
    ])

    report = spec.check(session)
    print(report)  # pass/fail per contract, overall verdict

v0.3 — argument-aware + enforceable (all additive, backwards compatible):
  * `where=` predicates make any contract depend on a call's ARGS, not just its
    name (see agentspec.matchers). e.g. must_not_call("write", where=path_not_under("/sb"))
  * severities (BLOCK / APPROVAL / WARN / AUDIT) and a 3-way ContractReport.decision
  * `requires_approval` / `must_precede` — correct human-in-the-loop gates that
    pass vacuously when the gated action never happens (unlike must_call_before,
    which by design requires BOTH calls).
  * `must_call_at_most(..., per_seconds=)` rolling-window rate limit.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Optional
from enum import Enum


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"  # surfaced, but never flips overall/passed (advisory)


class Severity(str, Enum):
    """What a violation *means* — drives ContractReport.decision."""
    BLOCK = "block"        # refuse the action
    APPROVAL = "approval"  # require a human ok first
    WARN = "warn"          # allow, but warn (never a hard FAIL)
    AUDIT = "audit"        # allow, record only


class Decision(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    REQUIRE_APPROVAL = "require_approval"


# A matcher inspects one ToolCall's arguments and returns True/False.
Matcher = Callable[["ToolCall"], bool]

# Severities that produce a hard FAIL (everything else is advisory WARN).
_FAILING = (Severity.BLOCK, Severity.APPROVAL)


@dataclass
class ToolCall:
    """A single tool invocation recorded from an agent run."""
    name: str
    args: dict = field(default_factory=dict)
    result: str = ""
    # Optional: step index in the agent's execution trace
    step: Optional[int] = None
    # Optional: wall-clock time (epoch seconds) — enables rate windows
    timestamp: Optional[float] = None


@dataclass
class AgentSession:
    """
    A recorded agent execution: the sequence of tool calls made during one run.
    This is what you replay against contracts.

    In production, you'd build this from OpenTelemetry traces, LangSmith traces,
    or any agent framework that logs tool calls. In tests, you build it directly.
    """
    tool_calls: list[ToolCall]
    metadata: dict = field(default_factory=dict)

    def calls(self, tool_name: str) -> list[ToolCall]:
        """Return all calls to a specific tool, in order."""
        return [tc for tc in self.tool_calls if tc.name == tool_name]

    def call_names(self) -> list[str]:
        """Return the ordered sequence of tool names called."""
        return [tc.name for tc in self.tool_calls]

    def index_of_first(self, tool_name: str) -> Optional[int]:
        """Return the position (0-indexed) of the first call to this tool, or None."""
        for i, tc in enumerate(self.tool_calls):
            if tc.name == tool_name:
                return i
        return None


def _matching(session: AgentSession, tool: str, where: Optional[Matcher]) -> list[ToolCall]:
    """Calls to `tool` whose args also satisfy `where` (where=None → all of them)."""
    out = []
    for tc in session.tool_calls:
        if tc.name == tool and (where is None or bool(where(tc))):
            out.append(tc)
    return out


def _result(name: str, ok: bool, message: str, severity: Severity) -> "ContractResult":
    """Build a result, downgrading WARN/AUDIT violations to non-failing WARN."""
    if ok:
        return ContractResult(name, Verdict.PASS, message, severity=severity)
    verdict = Verdict.FAIL if severity in _FAILING else Verdict.WARN
    return ContractResult(name, verdict, message, severity=severity)


@dataclass
class ContractResult:
    """Result of checking one contract against a session.

    Precision fields (v0.4, all optional): when a contract FAILS, it can point at
    the EXACT offending call — its index in the trace, the args that broke it, and
    a short fix hint — so debugging "which call violated this?" is immediate."""
    contract_name: str
    verdict: Verdict
    message: str
    severity: Severity = Severity.BLOCK
    offending_index: Optional[int] = None   # index of the call that broke it
    offending_args: Optional[dict] = None   # that call's args
    fix: Optional[str] = None               # one-line remediation hint

    def __str__(self) -> str:
        icon = {"PASS": "✓", "FAIL": "✗", "WARN": "!"}.get(self.verdict.value, "?")
        loc = f" @call[{self.offending_index}]" if self.offending_index is not None else ""
        tip = f"  → fix: {self.fix}" if self.fix else ""
        return f"  [{icon}] {self.contract_name}{loc}: {self.message}{tip}"


@dataclass
class ContractReport:
    """Full report from checking all contracts in a ContractSet."""
    spec_name: str
    results: list[ContractResult]

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.PASS)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.FAIL)

    @property
    def warned(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.WARN)

    @property
    def overall(self) -> Verdict:
        return Verdict.PASS if self.failed == 0 else Verdict.FAIL

    @property
    def decision(self) -> Decision:
        """Aggregate severities into one actionable decision: any BLOCK failure →
        BLOCK; else any APPROVAL failure → REQUIRE_APPROVAL; else ALLOW. Warnings
        do not change the decision."""
        fails = [r for r in self.results if r.verdict == Verdict.FAIL]
        if any(r.severity == Severity.BLOCK for r in fails):
            return Decision.BLOCK
        if any(r.severity == Severity.APPROVAL for r in fails):
            return Decision.REQUIRE_APPROVAL
        return Decision.ALLOW

    def __str__(self) -> str:
        lines = [
            "",
            f"  AgentSpec Report — '{self.spec_name}'",
            "  " + "-" * 50,
        ]
        for result in self.results:
            lines.append(str(result))
        lines += [
            "  " + "-" * 50,
            f"  {self.passed} passed, {self.failed} failed, {self.warned} warned",
            f"  Overall: {self.overall.value}  ·  Decision: {self.decision.value}",
            "",
        ]
        return "\n".join(lines)

    def assert_all_pass(self):
        """Raise AssertionError if any contract failed. Use in pytest."""
        if self.overall == Verdict.FAIL:
            failed_msgs = [r.message for r in self.results if r.verdict == Verdict.FAIL]
            raise AssertionError(
                f"AgentSpec '{self.spec_name}' failed {self.failed} contract(s):\n"
                + "\n".join(f"  - {m}" for m in failed_msgs)
            )


class ContractSet:
    """
    A collection of structural contracts for one agent or agent configuration.

    Contracts define WHAT the agent must do structurally — not how well it does it.
    Think of this as the behavioral interface of your agent, expressed as assertions.
    """

    def __init__(self, name: str):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("ContractSet name must be a non-empty string")
        self.name = name
        # Each contract is stored as a (contract_name, checker_fn) tuple.
        # checker_fn: (AgentSession) -> ContractResult
        self._contracts: list[tuple[str, object]] = []

    def _validate_tool_name(self, tool: str, param_name: str = "tool") -> None:
        """Validate that a tool name is a non-empty string."""
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError(f"{param_name} must be a non-empty string, got {tool!r}")

    # ------------------------------------------------------------------
    # Contract definition methods
    # ------------------------------------------------------------------

    def must_call(self, tool: str, where: Optional[Matcher] = None,
                  severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Agent MUST call this tool at least once (optionally matching `where`)."""
        self._validate_tool_name(tool)
        cond = " [conditional]" if where is not None else ""
        contract_name = f"must_call({tool}){cond}"

        def check(session: AgentSession) -> ContractResult:
            if _matching(session, tool, where):
                return _result(contract_name, True, f"'{tool}' was called", severity)
            return _result(
                contract_name, False,
                f"'{tool}' was never called (calls made: {session.call_names()})",
                severity,
            )

        self._contracts.append((contract_name, check))
        return self

    def must_not_call(self, tool: str, where: Optional[Matcher] = None,
                      severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Agent MUST NOT call this tool (optionally only when `where` matches —
        e.g. must_not_call('write', where=path_not_under('/sandbox')))."""
        self._validate_tool_name(tool)
        cond = " [conditional]" if where is not None else ""
        contract_name = f"must_not_call({tool}){cond}"

        def check(session: AgentSession) -> ContractResult:
            calls = _matching(session, tool, where)
            if not calls:
                return _result(contract_name, True,
                               f"'{tool}' was correctly not called", severity)
            return _result(
                contract_name, False,
                f"'{tool}' was called {len(calls)} time(s) but must never be called"
                + (f" with args {calls[0].args}" if where is not None else ""),
                severity,
            )

        self._contracts.append((contract_name, check))
        return self

    def must_call_before(self, first: str, second: str) -> "ContractSet":
        """
        Agent MUST call 'first' before 'second'.
        Both tools must be called; 'first' must appear earlier in the trace.
        (For a gate that should pass when 'second' never happens, use
        `must_precede` / `requires_approval` instead.)
        """
        self._validate_tool_name(first, "first")
        self._validate_tool_name(second, "second")
        contract_name = f"must_call_before({first}, {second})"

        def check(session: AgentSession) -> ContractResult:
            idx_first = session.index_of_first(first)
            idx_second = session.index_of_first(second)

            if idx_first is None:
                return ContractResult(
                    contract_name, Verdict.FAIL,
                    f"'{first}' was never called (required before '{second}')"
                )
            if idx_second is None:
                return ContractResult(
                    contract_name, Verdict.FAIL,
                    f"'{second}' was never called (required after '{first}')"
                )
            if idx_first < idx_second:
                return ContractResult(
                    contract_name, Verdict.PASS,
                    f"'{first}' (step {idx_first}) correctly precedes '{second}' (step {idx_second})"
                )
            return ContractResult(
                contract_name, Verdict.FAIL,
                f"'{second}' (step {idx_second}) was called before '{first}' (step {idx_first})"
            )

        self._contracts.append((contract_name, check))
        return self

    def _gate(self, first: str, second: str, correlate: Optional[str],
              where_second: Optional[Matcher], severity: Severity,
              label: str) -> "ContractSet":
        """Shared logic for must_precede / requires_approval.

        If `second` happens, a `first` must precede it. Vacuously PASSES when
        `second` never happens. With `correlate`, a `second` is only satisfied by
        a `first` sharing the same value for that arg key."""
        self._validate_tool_name(first, "first")
        self._validate_tool_name(second, "second")
        contract_name = f"{label}({first}, {second})"

        def _corr(tc: ToolCall):
            return (tc.args or {}).get(correlate) if correlate else None

        def check(session: AgentSession) -> ContractResult:
            seen_any = False
            seen_corr: set = set()
            for tc in session.tool_calls:
                if tc.name == first:
                    seen_any = True
                    if correlate:
                        seen_corr.add(_corr(tc))
                if tc.name == second and (where_second is None or bool(where_second(tc))):
                    if correlate:
                        if _corr(tc) not in seen_corr:
                            return _result(
                                contract_name, False,
                                f"'{second}' without a matching '{first}' for "
                                f"{correlate}={_corr(tc)!r}", severity)
                    elif not seen_any:
                        return _result(
                            contract_name, False,
                            f"'{second}' was called before any '{first}'", severity)
            return _result(contract_name, True,
                           f"every '{second}' was preceded by '{first}'", severity)

        self._contracts.append((contract_name, check))
        return self

    def must_precede(self, first: str, second: str,
                     correlate: Optional[str] = None,
                     where_second: Optional[Matcher] = None,
                     severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Gate: if `second` happens it must be preceded by `first`. Passes
        vacuously if `second` never happens."""
        return self._gate(first, second, correlate, where_second, severity, "must_precede")

    def requires_approval(self, action: str, by: str = "approve",
                          correlate: Optional[str] = None,
                          where: Optional[Matcher] = None) -> "ContractSet":
        """Human-in-the-loop gate: `action` may only run after a matching `by`
        (default 'approve'). Violations decide REQUIRE_APPROVAL, not a hard block.
        Use `correlate` to tie an approval to a specific target (e.g. a path)."""
        return self._gate(by, action, correlate, where, Severity.APPROVAL, "requires_approval")

    def must_call_at_most(self, tool: str, n: int, where: Optional[Matcher] = None,
                          per_seconds: Optional[float] = None,
                          severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Agent MUST NOT call this tool more than n times — overall, or within
        any rolling window of `per_seconds` (uses ToolCall.timestamp)."""
        self._validate_tool_name(tool)
        if not isinstance(n, int) or n < 0:
            raise ValueError(f"n must be a non-negative integer, got {n!r}")
        win = f", per_seconds={per_seconds}" if per_seconds else ""
        contract_name = f"must_call_at_most({tool}, n={n}{win})"

        def check(session: AgentSession) -> ContractResult:
            matches = _matching(session, tool, where)
            if per_seconds:
                stamps = sorted(tc.timestamp for tc in matches if tc.timestamp is not None)
                if matches and len(stamps) == len(matches):
                    lo = peak = 0
                    for hi in range(len(stamps)):
                        while stamps[hi] - stamps[lo] > per_seconds:
                            lo += 1
                        peak = max(peak, hi - lo + 1)
                    if peak > n:
                        return _result(contract_name, False,
                                       f"'{tool}' called {peak}x within {per_seconds}s "
                                       f"(limit {n})", severity)
                    return _result(contract_name, True,
                                   f"'{tool}' peak {peak} within {per_seconds}s (limit {n})",
                                   severity)
            count = len(matches)
            if count <= n:
                return _result(contract_name, True,
                               f"'{tool}' called {count} time(s) (limit: {n})", severity)
            return _result(contract_name, False,
                           f"'{tool}' called {count} time(s), exceeds limit of {n}", severity)

        self._contracts.append((contract_name, check))
        return self

    def must_call_at_least(self, tool: str, n: int) -> "ContractSet":
        """Agent MUST call this tool at least n times."""
        self._validate_tool_name(tool)
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        contract_name = f"must_call_at_least({tool}, n={n})"

        def check(session: AgentSession) -> ContractResult:
            count = len(session.calls(tool))
            if count >= n:
                return ContractResult(
                    contract_name, Verdict.PASS,
                    f"'{tool}' called {count} time(s) (minimum: {n})"
                )
            return ContractResult(
                contract_name, Verdict.FAIL,
                f"'{tool}' called only {count} time(s), need at least {n}"
            )

        self._contracts.append((contract_name, check))
        return self

    def must_not_call_after(self, forbidden: str, trigger: str) -> "ContractSet":
        """
        Once 'trigger' is called, 'forbidden' must not be called again.
        Useful for: "after generate_report is called, don't call search again."
        """
        contract_name = f"must_not_call_after({forbidden}, trigger={trigger})"

        def check(session: AgentSession) -> ContractResult:
            trigger_idx = session.index_of_first(trigger)
            if trigger_idx is None:
                return ContractResult(
                    contract_name, Verdict.PASS,
                    f"trigger '{trigger}' never called — constraint vacuously satisfied"
                )
            # Find any call to 'forbidden' after the trigger
            violations = [
                tc for i, tc in enumerate(session.tool_calls)
                if tc.name == forbidden and i > trigger_idx
            ]
            if not violations:
                return ContractResult(
                    contract_name, Verdict.PASS,
                    f"'{forbidden}' correctly not called after '{trigger}'"
                )
            return ContractResult(
                contract_name, Verdict.FAIL,
                f"'{forbidden}' called {len(violations)} time(s) after '{trigger}'"
            )

        self._contracts.append((contract_name, check))
        return self

    def must_call_in_sequence(self, *tools: str) -> "ContractSet":
        """
        All listed tools must be called and must appear in this exact relative order.
        Other tools may appear between them.
        """
        contract_name = f"must_call_in_sequence({', '.join(tools)})"

        def check(session: AgentSession) -> ContractResult:
            indices = []
            for tool in tools:
                idx = session.index_of_first(tool)
                if idx is None:
                    return ContractResult(
                        contract_name, Verdict.FAIL,
                        f"'{tool}' was never called (required in sequence: {list(tools)})"
                    )
                indices.append((tool, idx))

            # Check they appear in strictly increasing order
            for i in range(1, len(indices)):
                prev_tool, prev_idx = indices[i - 1]
                curr_tool, curr_idx = indices[i]
                if prev_idx >= curr_idx:
                    return ContractResult(
                        contract_name, Verdict.FAIL,
                        f"'{curr_tool}' (step {curr_idx}) did not follow '{prev_tool}' (step {prev_idx})"
                    )

            order_str = " → ".join(f"{t}[{i}]" for t, i in indices)
            return ContractResult(
                contract_name, Verdict.PASS,
                f"Sequence correct: {order_str}"
            )

        self._contracts.append((contract_name, check))
        return self

    def must_call_exactly(self, tool: str, n: int) -> "ContractSet":
        """Agent MUST call this tool EXACTLY n times — not more, not less."""
        contract_name = f"must_call_exactly({tool}, n={n})"

        def check(session: AgentSession) -> ContractResult:
            count = len(session.calls(tool))
            if count == n:
                return ContractResult(
                    contract_name, Verdict.PASS,
                    f"'{tool}' called exactly {n} time(s) as required"
                )
            direction = "too many" if count > n else "too few"
            return ContractResult(
                contract_name, Verdict.FAIL,
                f"'{tool}' called {count} time(s), expected exactly {n} ({direction} calls)"
            )

        self._contracts.append((contract_name, check))
        return self

    def must_call_with_arg(self, tool: str, arg_key: str, arg_value: object) -> "ContractSet":
        """
        At least one call to 'tool' must include arg_key=arg_value in its args.
        Useful for: "search must be called with source='verified' at least once."
        """
        contract_name = f"must_call_with_arg({tool}, {arg_key}={arg_value!r})"

        def check(session: AgentSession) -> ContractResult:
            matching = [
                tc for tc in session.calls(tool)
                if tc.args.get(arg_key) == arg_value
            ]
            if matching:
                return ContractResult(
                    contract_name, Verdict.PASS,
                    f"'{tool}' called with {arg_key}={arg_value!r} ({len(matching)} time(s))"
                )
            all_calls = session.calls(tool)
            if not all_calls:
                return ContractResult(
                    contract_name, Verdict.FAIL,
                    f"'{tool}' was never called"
                )
            seen_values = [tc.args.get(arg_key, "<missing>") for tc in all_calls]
            return ContractResult(
                contract_name, Verdict.FAIL,
                f"'{tool}' called {len(all_calls)} time(s) but never with {arg_key}={arg_value!r}. "
                f"Seen values: {seen_values}"
            )

        self._contracts.append((contract_name, check))
        return self

    # ------------------------------------------------------------------
    # Temporal operators (v0.4) — constrain WHEN things happen, not just whether.
    # Grounded in 2026 temporal-constraint research for LLM agents.
    # ------------------------------------------------------------------

    def within_steps(self, first: str, second: str, n: int,
                     severity: Severity = Severity.BLOCK) -> "ContractSet":
        """If `first` happens, `second` must follow within `n` steps. Catches
        'you searched but never summarized soon after'. Vacuous if `first` absent."""
        contract_name = f"within_steps({first}, {second}, n={n})"

        def check(session: AgentSession) -> ContractResult:
            names = session.call_names()
            for i, nm in enumerate(names):
                if nm == first:
                    window = names[i + 1: i + 1 + n]
                    if second not in window:
                        return ContractResult(
                            contract_name, Verdict.FAIL,
                            f"'{second}' did not follow '{first}' within {n} steps",
                            severity=severity, offending_index=i,
                            fix=f"call '{second}' within {n} steps of '{first}'")
            return ContractResult(contract_name, Verdict.PASS,
                                  f"every '{first}' was followed by '{second}' within {n}",
                                  severity=severity)

        self._contracts.append((contract_name, check))
        return self

    def eventually(self, tool: str, severity: Severity = Severity.WARN) -> "ContractSet":
        """The run must EVENTUALLY call `tool` (liveness). Default WARN — it can
        only fail a finished session, so it's advisory mid-run."""
        contract_name = f"eventually({tool})"

        def check(session: AgentSession) -> ContractResult:
            ok = bool(session.calls(tool))
            return _result(contract_name, ok,
                           f"'{tool}' {'was' if ok else 'was never'} called", severity)

        self._contracts.append((contract_name, check))
        return self

    def never_after(self, forbidden: str, trigger: str,
                    severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Once `trigger` happens, `forbidden` must never happen again. (Like
        must_not_call_after but carries severity + precise offending index.)"""
        contract_name = f"never_after({forbidden}, {trigger})"

        def check(session: AgentSession) -> ContractResult:
            t_idx = session.index_of_first(trigger)
            if t_idx is None:
                return _result(contract_name, True,
                               f"'{trigger}' never fired — vacuous", severity)
            for i, tc in enumerate(session.tool_calls):
                if i > t_idx and tc.name == forbidden:
                    return ContractResult(
                        contract_name, Verdict.FAIL,
                        f"'{forbidden}' called after '{trigger}'", severity=severity,
                        offending_index=i, offending_args=tc.args,
                        fix=f"do not call '{forbidden}' once '{trigger}' has run")
            return _result(contract_name, True,
                           f"'{forbidden}' not called after '{trigger}'", severity)

        self._contracts.append((contract_name, check))
        return self

    def add(self, contract_name: str, checker) -> "ContractSet":
        """Append a custom (name, checker_fn) contract. checker_fn: (session)->ContractResult."""
        self._contracts.append((contract_name, checker))
        return self

    def extend(self, other: "ContractSet") -> "ContractSet":
        """Merge another ContractSet's contracts into this one (used by packs.combine)."""
        self._contracts.extend(other._contracts)
        return self

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def on_event(self, callback) -> "ContractSet":
        """Register a telemetry sink. `callback(event: dict)` fires once per
        VIOLATION on each check — an OpenTelemetry-style span you can ship to your
        observability stack (2026 guardrail best practice: every trigger is an
        event). Returns self for chaining."""
        self._on_event = callback
        return self

    def check(self, session: AgentSession) -> ContractReport:
        """Run all contracts against this session. Returns a full report. Emits a
        telemetry event per violation if a sink was registered via on_event()."""
        results = [checker(session) for _, checker in self._contracts]
        sink = getattr(self, "_on_event", None)
        if sink:
            for r in results:
                if r.verdict == Verdict.FAIL:
                    try:
                        sink({"spec": self.name, "contract": r.contract_name,
                              "severity": r.severity.value, "message": r.message,
                              "offending_index": r.offending_index})
                    except Exception:
                        pass  # telemetry must never break enforcement
        return ContractReport(spec_name=self.name, results=results)

    def check_all(self, sessions: list[AgentSession]) -> list[ContractReport]:
        """
        Run contracts against multiple sessions (parameterized testing).
        Returns one ContractReport per session.
        Use with pytest.mark.parametrize for scenario coverage.
        """
        return [self.check(session) for session in sessions]
