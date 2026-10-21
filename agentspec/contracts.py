"""
agentspec/contracts.py — Contract definitions and assertion engine.

AgentSpec lets you write STRUCTURAL contracts about LLM agent behavior.
These are not quality metrics (no LLM-graded hallucination scores).
They are deterministic pass/fail assertions about tool-call sequences.

Example usage:
    from agentspec.contracts import AgentSession, ContractSet, ToolCall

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

Beyond tool names, contracts can also:
  * depend on a call's ARGS via `where=` predicates (see agentspec.matchers),
    e.g. must_not_call("write", where=path_not_under("/sandbox"))
  * carry a severity (BLOCK / APPROVAL / WARN / AUDIT) that rolls up into a
    3-way ContractReport.decision (allow / block / require_approval)
  * express gates (`must_precede`, `requires_approval`) that pass vacuously
    when the gated action never happens (unlike must_call_before, which by
    design requires BOTH calls)
  * rate-limit within a rolling time window (`must_call_at_most(..., per_seconds=)`)

Every built-in contract also records a machine-readable description of itself
(``checker.spec``) so the incremental live guard (agentspec.incremental) can
evaluate it from running state instead of re-scanning the whole session.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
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


# A matcher inspects one ToolCall and returns True/False.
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

    Build it with an adapter (agentspec.adapters: Anthropic, OpenAI, OpenTelemetry
    spans, plain dicts) or directly in tests.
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


def _matches(tc: ToolCall, tool: str, where: Optional[Matcher]) -> bool:
    """True if `tc` is a call to `tool` whose args also satisfy `where`."""
    return tc.name == tool and (where is None or bool(where(tc)))


def _matching(session: AgentSession, tool: str,
              where: Optional[Matcher]) -> list[tuple[int, ToolCall]]:
    """(index, call) pairs for calls to `tool` matching `where` (None → all)."""
    return [(i, tc) for i, tc in enumerate(session.tool_calls) if _matches(tc, tool, where)]


def _not_called_msg(tool: str, where: Optional[Matcher]) -> str:
    if where is None:
        return f"'{tool}' was correctly not called"
    return f"no '{tool}' call matched the condition"


def _corr_value(tc: ToolCall, key: str) -> Any:
    """The value a gate correlates on (args[key]), or None if absent."""
    return tc.args.get(key) if isinstance(tc.args, dict) else None


@dataclass
class ContractResult:
    """Result of checking one contract against a session.

    When a contract fails because of a specific call, `offending_index` is that
    call's position in the trace, `offending_args` are its args and `fix` is a
    one-line remediation hint. They are None for failures that are about a call
    that never happened (e.g. must_call)."""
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


def _result(name: str, ok: bool, message: str, severity: Severity = Severity.BLOCK,
            index: Optional[int] = None, call: Optional[ToolCall] = None,
            fix: Optional[str] = None) -> ContractResult:
    """Build a result. Violations of WARN/AUDIT contracts become a non-failing
    WARN verdict; BLOCK/APPROVAL violations are a hard FAIL."""
    if ok:
        return ContractResult(name, Verdict.PASS, message, severity=severity)
    verdict = Verdict.FAIL if severity in _FAILING else Verdict.WARN
    args = dict(call.args) if call is not None and isinstance(call.args, dict) else None
    return ContractResult(name, verdict, message, severity=severity,
                          offending_index=index, offending_args=args, fix=fix)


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
        __tracebackhide__ = True  # pytest: show the caller's line, not this one
        if self.overall == Verdict.FAIL:
            lines = []
            for r in self.results:
                if r.verdict != Verdict.FAIL:
                    continue
                loc = f" @call[{r.offending_index}]" if r.offending_index is not None else ""
                lines.append(f"  - {r.contract_name}{loc}: {r.message}")
            raise AssertionError(
                f"AgentSpec '{self.spec_name}' failed {self.failed} contract(s):\n"
                + "\n".join(lines)
            )


Checker = Callable[[AgentSession], ContractResult]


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
        self._contracts: list[tuple[str, Checker]] = []
        self._on_event: Optional[Callable[[dict], Any]] = None

    def _validate_tool_name(self, tool: str, param_name: str = "tool") -> None:
        """Validate that a tool name is a non-empty string."""
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError(f"{param_name} must be a non-empty string, got {tool!r}")

    def _register(self, contract_name: str, check: Checker, kind: str, **params) -> "ContractSet":
        """Store a checker plus a structured description of what it checks."""
        check.spec = {"kind": kind, **params}  # type: ignore[attr-defined]
        self._contracts.append((contract_name, check))
        return self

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
            if any(_matches(tc, tool, where) for tc in session.tool_calls):
                return _result(contract_name, True, f"'{tool}' was called", severity)
            return _result(
                contract_name, False,
                f"'{tool}' was never called (calls made: {session.call_names()})",
                severity,
            )

        return self._register(contract_name, check, "must_call",
                              tool=tool, where=where, severity=severity)

    def must_not_call(self, tool: str, where: Optional[Matcher] = None,
                      severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Agent MUST NOT call this tool (optionally only when `where` matches —
        e.g. must_not_call('write', where=path_not_under('/sandbox')))."""
        self._validate_tool_name(tool)
        cond = " [conditional]" if where is not None else ""
        contract_name = f"must_not_call({tool}){cond}"

        def check(session: AgentSession) -> ContractResult:
            hits = _matching(session, tool, where)
            if not hits:
                return _result(contract_name, True, _not_called_msg(tool, where), severity)
            idx, first = hits[0]
            return _result(
                contract_name, False,
                f"'{tool}' was called {len(hits)} time(s) but must never be called"
                + (f" with args {first.args}" if where is not None else ""),
                severity, index=idx, call=first,
                fix=f"remove the '{tool}' call or take the tool away from the agent",
            )

        return self._register(contract_name, check, "must_not_call",
                              tool=tool, where=where, severity=severity)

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
                return _result(contract_name, False,
                               f"'{first}' was never called (required before '{second}')")
            if idx_second is None:
                return _result(contract_name, False,
                               f"'{second}' was never called (required after '{first}')")
            if idx_first < idx_second:
                return _result(
                    contract_name, True,
                    f"'{first}' (step {idx_first}) correctly precedes '{second}' (step {idx_second})")
            return _result(
                contract_name, False,
                f"'{second}' (step {idx_second}) was called before '{first}' (step {idx_first})",
                index=idx_second, call=session.tool_calls[idx_second],
                fix=f"call '{first}' before '{second}'")

        return self._register(contract_name, check, "must_call_before",
                              first=first, second=second)

    def _gate(self, first: str, second: str, correlate: Optional[str],
              where_second: Optional[Matcher], severity: Severity,
              label: str) -> "ContractSet":
        """Shared logic for must_precede / requires_approval.

        If `second` happens, a `first` must precede it. Vacuously PASSES when
        `second` never happens. With `correlate`, a `second` is only satisfied by
        an earlier `first` sharing the same value for that arg key."""
        self._validate_tool_name(first, "first")
        self._validate_tool_name(second, "second")
        cond = " [conditional]" if where_second is not None else ""
        corr = f", correlate={correlate}" if correlate else ""
        contract_name = f"{label}({first}, {second}{corr}){cond}"

        def check(session: AgentSession) -> ContractResult:
            seen_any = False
            seen_corr: set = set()
            for i, tc in enumerate(session.tool_calls):
                if tc.name == first:
                    seen_any = True
                    if correlate:
                        seen_corr.add(_corr_value(tc, correlate))
                if _matches(tc, second, where_second):
                    if correlate:
                        value = _corr_value(tc, correlate)
                        if value not in seen_corr:
                            return _result(
                                contract_name, False,
                                f"'{second}' without a matching '{first}' for "
                                f"{correlate}={value!r}", severity, index=i, call=tc,
                                fix=f"record '{first}' with {correlate}={value!r} first")
                    elif not seen_any:
                        return _result(
                            contract_name, False,
                            f"'{second}' was called before any '{first}'", severity,
                            index=i, call=tc, fix=f"call '{first}' before '{second}'")
            return _result(contract_name, True,
                           f"every '{second}' was preceded by '{first}'", severity)

        return self._register(contract_name, check, "gate", first=first, second=second,
                              correlate=correlate, where=where_second, severity=severity)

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
        call (default 'approve'). Violations decide REQUIRE_APPROVAL, not a hard
        block. Use `correlate` to tie an approval to a specific target (e.g. a
        path): an approval for /a then does not unlock an action on /b."""
        return self._gate(by, action, correlate, where, Severity.APPROVAL, "requires_approval")

    def must_call_at_most(self, tool: str, n: int, where: Optional[Matcher] = None,
                          per_seconds: Optional[float] = None,
                          severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Agent MUST NOT call this tool more than n times — overall, or within
        any rolling window of `per_seconds` (uses ToolCall.timestamp). If any
        matching call lacks a timestamp, the window can't be computed and the
        overall count is used instead."""
        self._validate_tool_name(tool)
        if not isinstance(n, int) or n < 0:
            raise ValueError(f"n must be a non-negative integer, got {n!r}")
        if per_seconds is not None and per_seconds < 0:
            raise ValueError(f"per_seconds must be >= 0, got {per_seconds!r}")
        win = f", per_seconds={per_seconds}" if per_seconds else ""
        cond = " [conditional]" if where is not None else ""
        contract_name = f"must_call_at_most({tool}, n={n}{win}){cond}"
        fix = f"cap '{tool}' at {n} call(s)" + (f" per {per_seconds}s" if per_seconds else "")

        def check(session: AgentSession) -> ContractResult:
            hits = _matching(session, tool, where)
            if per_seconds and hits and all(tc.timestamp is not None for _, tc in hits):
                stamped = sorted((tc.timestamp, i) for i, tc in hits)
                lo = peak = 0
                over_at = None
                for hi in range(len(stamped)):
                    while stamped[hi][0] - stamped[lo][0] > per_seconds:
                        lo += 1
                    peak = max(peak, hi - lo + 1)
                    if over_at is None and hi - lo + 1 > n:
                        over_at = stamped[hi][1]
                if over_at is not None:
                    return _result(contract_name, False,
                                   f"'{tool}' called {peak}x within {per_seconds}s "
                                   f"(limit {n})", severity, index=over_at,
                                   call=session.tool_calls[over_at], fix=fix)
                return _result(contract_name, True,
                               f"'{tool}' peak {peak} within {per_seconds}s (limit {n})",
                               severity)
            count = len(hits)
            if count <= n:
                return _result(contract_name, True,
                               f"'{tool}' called {count} time(s) (limit: {n})", severity)
            idx, call = hits[n]  # the first call over the limit
            return _result(contract_name, False,
                           f"'{tool}' called {count} time(s), exceeds limit of {n}",
                           severity, index=idx, call=call, fix=fix)

        return self._register(contract_name, check, "must_call_at_most", tool=tool, n=n,
                              where=where, per_seconds=per_seconds, severity=severity)

    def must_call_at_least(self, tool: str, n: int) -> "ContractSet":
        """Agent MUST call this tool at least n times."""
        self._validate_tool_name(tool)
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        contract_name = f"must_call_at_least({tool}, n={n})"

        def check(session: AgentSession) -> ContractResult:
            count = len(session.calls(tool))
            if count >= n:
                return _result(contract_name, True,
                               f"'{tool}' called {count} time(s) (minimum: {n})")
            return _result(contract_name, False,
                           f"'{tool}' called only {count} time(s), need at least {n}")

        return self._register(contract_name, check, "must_call_at_least", tool=tool, n=n)

    def must_not_call_after(self, forbidden: str, trigger: str) -> "ContractSet":
        """
        Once 'trigger' is called, 'forbidden' must not be called again.
        Useful for: "after generate_report is called, don't call search again."
        """
        self._validate_tool_name(forbidden, "forbidden")
        self._validate_tool_name(trigger, "trigger")
        contract_name = f"must_not_call_after({forbidden}, trigger={trigger})"

        def check(session: AgentSession) -> ContractResult:
            trigger_idx = session.index_of_first(trigger)
            if trigger_idx is None:
                return _result(contract_name, True,
                               f"trigger '{trigger}' never called — constraint vacuously satisfied")
            violations = [
                (i, tc) for i, tc in enumerate(session.tool_calls)
                if tc.name == forbidden and i > trigger_idx
            ]
            if not violations:
                return _result(contract_name, True,
                               f"'{forbidden}' correctly not called after '{trigger}'")
            idx, call = violations[0]
            return _result(contract_name, False,
                           f"'{forbidden}' called {len(violations)} time(s) after '{trigger}'",
                           index=idx, call=call,
                           fix=f"do not call '{forbidden}' once '{trigger}' has run")

        return self._register(contract_name, check, "never_after", forbidden=forbidden,
                              trigger=trigger, severity=Severity.BLOCK)

    def must_call_in_sequence(self, *tools: str) -> "ContractSet":
        """
        All listed tools must be called and must appear in this exact relative order
        (by first occurrence). Other tools may appear between them.
        """
        if not tools:
            raise ValueError("must_call_in_sequence needs at least one tool")
        for t in tools:
            self._validate_tool_name(t)
        contract_name = f"must_call_in_sequence({', '.join(tools)})"

        def check(session: AgentSession) -> ContractResult:
            indices = []
            for tool in tools:
                idx = session.index_of_first(tool)
                if idx is None:
                    return _result(contract_name, False,
                                   f"'{tool}' was never called (required in sequence: {list(tools)})")
                indices.append((tool, idx))

            for i in range(1, len(indices)):
                prev_tool, prev_idx = indices[i - 1]
                curr_tool, curr_idx = indices[i]
                if prev_idx >= curr_idx:
                    return _result(
                        contract_name, False,
                        f"'{curr_tool}' (step {curr_idx}) did not follow '{prev_tool}' (step {prev_idx})",
                        index=curr_idx, call=session.tool_calls[curr_idx])

            order_str = " → ".join(f"{t}[{i}]" for t, i in indices)
            return _result(contract_name, True, f"Sequence correct: {order_str}")

        return self._register(contract_name, check, "must_call_in_sequence", tools=tools)

    def must_call_exactly(self, tool: str, n: int) -> "ContractSet":
        """Agent MUST call this tool EXACTLY n times — not more, not less."""
        self._validate_tool_name(tool)
        if not isinstance(n, int) or n < 0:
            raise ValueError(f"n must be a non-negative integer, got {n!r}")
        contract_name = f"must_call_exactly({tool}, n={n})"

        def check(session: AgentSession) -> ContractResult:
            count = len(session.calls(tool))
            if count == n:
                return _result(contract_name, True,
                               f"'{tool}' called exactly {n} time(s) as required")
            direction = "too many" if count > n else "too few"
            return _result(contract_name, False,
                           f"'{tool}' called {count} time(s), expected exactly {n} ({direction} calls)")

        return self._register(contract_name, check, "must_call_exactly", tool=tool, n=n)

    def must_call_with_arg(self, tool: str, arg_key: str, arg_value: object) -> "ContractSet":
        """
        At least one call to 'tool' must include arg_key=arg_value in its args.
        Useful for: "search must be called with source='verified' at least once."
        """
        self._validate_tool_name(tool)
        contract_name = f"must_call_with_arg({tool}, {arg_key}={arg_value!r})"

        def check(session: AgentSession) -> ContractResult:
            all_calls = session.calls(tool)
            matching = [tc for tc in all_calls if _corr_value(tc, arg_key) == arg_value]
            if matching:
                return _result(contract_name, True,
                               f"'{tool}' called with {arg_key}={arg_value!r} ({len(matching)} time(s))")
            if not all_calls:
                return _result(contract_name, False, f"'{tool}' was never called")
            seen_values = [(tc.args or {}).get(arg_key, "<missing>") for tc in all_calls]
            return _result(contract_name, False,
                           f"'{tool}' called {len(all_calls)} time(s) but never with "
                           f"{arg_key}={arg_value!r}. Seen values: {seen_values}")

        return self._register(contract_name, check, "must_call_with_arg",
                              tool=tool, key=arg_key, value=arg_value)

    # ------------------------------------------------------------------
    # Temporal operators — constrain WHEN things happen, not just whether.
    # ------------------------------------------------------------------

    def within_steps(self, first: str, second: str, n: int,
                     severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Every `first` must be followed by a `second` within the next `n` calls.
        Vacuous if `first` never happens. On a session that is still running, a
        recent `first` whose window hasn't elapsed yet also counts as unmet."""
        self._validate_tool_name(first, "first")
        self._validate_tool_name(second, "second")
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        contract_name = f"within_steps({first}, {second}, n={n})"

        def check(session: AgentSession) -> ContractResult:
            names = session.call_names()
            for i, nm in enumerate(names):
                if nm == first and second not in names[i + 1: i + 1 + n]:
                    return _result(
                        contract_name, False,
                        f"'{second}' did not follow '{first}' within {n} steps",
                        severity, index=i, call=session.tool_calls[i],
                        fix=f"call '{second}' within {n} steps of '{first}'")
            return _result(contract_name, True,
                           f"every '{first}' was followed by '{second}' within {n}", severity)

        return self._register(contract_name, check, "within_steps",
                              first=first, second=second, n=n, severity=severity)

    def eventually(self, tool: str, severity: Severity = Severity.WARN) -> "ContractSet":
        """The run must EVENTUALLY call `tool` (liveness). Default WARN, because
        it can only be judged on a finished session."""
        self._validate_tool_name(tool)
        contract_name = f"eventually({tool})"

        def check(session: AgentSession) -> ContractResult:
            ok = any(tc.name == tool for tc in session.tool_calls)
            return _result(contract_name, ok,
                           f"'{tool}' {'was' if ok else 'was never'} called", severity)

        return self._register(contract_name, check, "must_call",
                              tool=tool, where=None, severity=severity)

    def never_after(self, forbidden: str, trigger: str,
                    severity: Severity = Severity.BLOCK) -> "ContractSet":
        """Once `trigger` happens, `forbidden` must never happen again. Same rule
        as must_not_call_after, with a configurable severity."""
        self._validate_tool_name(forbidden, "forbidden")
        self._validate_tool_name(trigger, "trigger")
        contract_name = f"never_after({forbidden}, {trigger})"

        def check(session: AgentSession) -> ContractResult:
            t_idx = session.index_of_first(trigger)
            if t_idx is None:
                return _result(contract_name, True,
                               f"'{trigger}' never fired — vacuous", severity)
            for i, tc in enumerate(session.tool_calls):
                if i > t_idx and tc.name == forbidden:
                    return _result(contract_name, False,
                                   f"'{forbidden}' called after '{trigger}'", severity,
                                   index=i, call=tc,
                                   fix=f"do not call '{forbidden}' once '{trigger}' has run")
            return _result(contract_name, True,
                           f"'{forbidden}' not called after '{trigger}'", severity)

        return self._register(contract_name, check, "never_after", forbidden=forbidden,
                              trigger=trigger, severity=severity)

    def add(self, contract_name: str, checker: Checker) -> "ContractSet":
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

    def on_event(self, callback: Callable[[dict], Any]) -> "ContractSet":
        """Register a telemetry sink. `callback(event: dict)` is called once per
        FAILED contract on every check (keys: spec, contract, severity, message,
        offending_index). Exceptions raised by the sink are swallowed so
        telemetry can never break enforcement. Returns self for chaining."""
        self._on_event = callback
        return self

    def _emit(self, results: list[ContractResult]) -> None:
        sink = self._on_event
        if sink is None:
            return
        for r in results:
            if r.verdict == Verdict.FAIL:
                try:
                    sink({"spec": self.name, "contract": r.contract_name,
                          "severity": r.severity.value, "message": r.message,
                          "offending_index": r.offending_index})
                except Exception:
                    pass  # telemetry must never break enforcement

    def check(self, session: AgentSession) -> ContractReport:
        """Run all contracts against this session. Returns a full report."""
        results = [checker(session) for _, checker in self._contracts]
        self._emit(results)
        return ContractReport(spec_name=self.name, results=results)

    def check_all(self, sessions: list[AgentSession]) -> list[ContractReport]:
        """
        Run contracts against multiple sessions (parameterized testing).
        Returns one ContractReport per session.
        """
        return [self.check(session) for session in sessions]
