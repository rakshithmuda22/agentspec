"""
agentspec/incremental.py — incremental live enforcement for the hot path.

``GuardedSession.check_call`` (runtime.py) re-runs every contract over the WHOLE
session on each call, so the cost of one check grows with session length —
O(N) per call, O(N^2) over a run.

``FastGuard`` keeps a small running state per contract (match counts, first
offending index, gate state, recent timestamps) that is updated once per
committed call. Answering "is this next call allowed?" then looks only at that
state plus the candidate call, so the cost does not depend on how long the
session already is.

It reproduces the batch checker exactly — same verdict, severity and
offending index for every contract — and that equivalence is enforced by a
randomized differential test (tests/test_incremental.py). Contracts with an
incremental implementation:

    must_not_call, must_call_at_most (incl. where= and rolling windows),
    must_precede / requires_approval (incl. correlate= and where=),
    never_after / must_not_call_after, must_call, eventually

Every other contract (and custom ``ContractSet.add`` checkers) falls back to
the regular checker on the real session, so results stay correct but those
contracts cost O(N) per call. A rolling-window rate limit also falls back if
timestamps arrive out of order.

Live specs should mostly hold *safety* rules (must_not_call, must_call_at_most,
gates, never_after). Liveness rules such as must_call fail until they are
satisfied, so in a live guard they block every call until then.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from .contracts import (
    AgentSession, ToolCall, ContractSet, ContractReport, ContractResult,
    Decision, _matches, _corr_value, _not_called_msg, _result,
)


class _Stepper:
    """Incremental evaluator for one contract.

    evaluate(cand, idx) -> result for (committed calls + cand), no mutation,
                           or None to request the slow path.
    record(tc, idx)     -> fold a committed call into the state.
    """

    def __init__(self, name: str, checker):
        self.name = name
        self.checker = checker

    def evaluate(self, cand: ToolCall, idx: int, calls: list) -> Optional[ContractResult]:
        raise NotImplementedError

    def record(self, tc: ToolCall, idx: int) -> None:
        raise NotImplementedError


class _NotCall(_Stepper):
    def __init__(self, name, checker, tool, where, severity, **_):
        super().__init__(name, checker)
        self.tool, self.where, self.severity = tool, where, severity
        self.hits = 0
        self.first: Optional[int] = None

    def record(self, tc, idx):
        if _matches(tc, self.tool, self.where):
            self.hits += 1
            if self.first is None:
                self.first = idx

    def evaluate(self, cand, idx, calls):
        cand_hit = _matches(cand, self.tool, self.where)
        hits = self.hits + (1 if cand_hit else 0)
        if hits == 0:
            return _result(self.name, True, _not_called_msg(self.tool, self.where),
                           self.severity)
        at = self.first if self.first is not None else idx
        call = calls[at] if at < len(calls) else cand
        return _result(self.name, False,
                       f"'{self.tool}' was called {hits} time(s) but must never be called"
                       + (f" with args {call.args}" if self.where is not None else ""),
                       self.severity, index=at, call=call,
                       fix=f"remove the '{self.tool}' call or take the tool away from the agent")


class _AtMost(_Stepper):
    def __init__(self, name, checker, tool, n, where, per_seconds, severity, **_):
        super().__init__(name, checker)
        self.tool, self.n, self.where, self.severity = tool, n, where, severity
        self.per = per_seconds or None
        self.fix = f"cap '{tool}' at {n} call(s)" + (f" per {per_seconds}s" if self.per else "")
        # overall-count state
        self.count = 0
        self.nth: Optional[int] = None      # index of the (n+1)-th matching call
        # rolling-window state (only stamped matching calls)
        self.unstamped = 0
        self.stamps: list[float] = []
        self.lo = 0                          # stamps[lo:] are inside the latest window
        self.peak = 0
        self.over_at: Optional[int] = None   # first index where a window exceeded n
        self.out_of_order = False

    def record(self, tc, idx):
        if not _matches(tc, self.tool, self.where):
            return
        self.count += 1
        if self.count == self.n + 1:
            self.nth = idx
        if not self.per:
            return
        ts = tc.timestamp
        if ts is None:
            self.unstamped += 1
            return
        if self.stamps and ts < self.stamps[-1]:
            self.out_of_order = True
        self.stamps.append(ts)
        while ts - self.stamps[self.lo] > self.per:
            self.lo += 1
        size = len(self.stamps) - self.lo
        self.peak = max(self.peak, size)
        if self.over_at is None and size > self.n:
            self.over_at = idx

    def _window_start(self, ts: float) -> int:
        """First position j >= lo with ts - stamps[j] <= per (binary search on
        the exact comparison the batch checker uses, so float rounding agrees)."""
        lo, hi = self.lo, len(self.stamps)
        while lo < hi:
            mid = (lo + hi) // 2
            if ts - self.stamps[mid] > self.per:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def evaluate(self, cand, idx, calls):
        cand_hit = _matches(cand, self.tool, self.where)
        if self.per:
            if self.out_of_order or (cand_hit and cand.timestamp is not None
                                     and self.stamps and cand.timestamp < self.stamps[-1]):
                return None  # batch sorts by timestamp; let it handle disorder
            all_stamped = self.unstamped == 0 and not (cand_hit and cand.timestamp is None)
            if all_stamped and (self.count or cand_hit):
                peak, over_at = self.peak, self.over_at
                if cand_hit:
                    ts = cand.timestamp
                    size = len(self.stamps) - self._window_start(ts) + 1
                    peak = max(peak, size)
                    if over_at is None and size > self.n:
                        over_at = idx
                if over_at is not None:
                    call = calls[over_at] if over_at < len(calls) else cand
                    return _result(self.name, False,
                                   f"'{self.tool}' called {peak}x within {self.per}s "
                                   f"(limit {self.n})", self.severity, index=over_at,
                                   call=call, fix=self.fix)
                return _result(self.name, True,
                               f"'{self.tool}' peak {peak} within {self.per}s (limit {self.n})",
                               self.severity)
        count = self.count + (1 if cand_hit else 0)
        if count <= self.n:
            return _result(self.name, True,
                           f"'{self.tool}' called {count} time(s) (limit: {self.n})",
                           self.severity)
        at = self.nth if self.nth is not None else idx
        call = calls[at] if at < len(calls) else cand
        return _result(self.name, False,
                       f"'{self.tool}' called {count} time(s), exceeds limit of {self.n}",
                       self.severity, index=at, call=call, fix=self.fix)


class _Gate(_Stepper):
    def __init__(self, name, checker, first, second, correlate, where, severity, **_):
        super().__init__(name, checker)
        self.first, self.second = first, second
        self.correlate, self.where, self.severity = correlate, where, severity
        self.seen_any = False
        self.seen_corr: set = set()
        self.violation: Optional[tuple[int, ToolCall]] = None

    def _violates(self, tc, seen_any, seen_corr) -> bool:
        if not _matches(tc, self.second, self.where):
            return False
        if self.correlate:
            return _corr_value(tc, self.correlate) not in seen_corr
        return not seen_any

    def record(self, tc, idx):
        if tc.name == self.first:
            self.seen_any = True
            if self.correlate:
                self.seen_corr.add(_corr_value(tc, self.correlate))
        if self.violation is None and self._violates(tc, self.seen_any, self.seen_corr):
            self.violation = (idx, tc)

    def _fail(self, idx, tc):
        if self.correlate:
            value = _corr_value(tc, self.correlate)
            return _result(self.name, False,
                           f"'{self.second}' without a matching '{self.first}' for "
                           f"{self.correlate}={value!r}", self.severity, index=idx, call=tc,
                           fix=f"record '{self.first}' with {self.correlate}={value!r} first")
        return _result(self.name, False,
                       f"'{self.second}' was called before any '{self.first}'", self.severity,
                       index=idx, call=tc, fix=f"call '{self.first}' before '{self.second}'")

    def evaluate(self, cand, idx, calls):
        if self.violation is not None:
            return self._fail(*self.violation)
        seen_any, seen_corr = self.seen_any, self.seen_corr
        if cand.name == self.first:
            seen_any = True
            if self.correlate:
                seen_corr = seen_corr | {_corr_value(cand, self.correlate)}
        if self._violates(cand, seen_any, seen_corr):
            return self._fail(idx, cand)
        return _result(self.name, True,
                       f"every '{self.second}' was preceded by '{self.first}'", self.severity)


class _NeverAfter(_Stepper):
    def __init__(self, name, checker, forbidden, trigger, severity, **_):
        super().__init__(name, checker)
        self.forbidden, self.trigger, self.severity = forbidden, trigger, severity
        self.triggered = False
        self.violations = 0
        self.first: Optional[int] = None

    def record(self, tc, idx):
        if self.triggered and tc.name == self.forbidden:
            self.violations += 1
            if self.first is None:
                self.first = idx
        if tc.name == self.trigger:
            self.triggered = True

    def evaluate(self, cand, idx, calls):
        legacy = self.name.startswith("must_not_call_after(")
        triggered = self.triggered or cand.name == self.trigger
        if not triggered:
            msg = (f"trigger '{self.trigger}' never called — constraint vacuously satisfied"
                   if legacy else f"'{self.trigger}' never fired — vacuous")
            return _result(self.name, True, msg, self.severity)
        violations = self.violations + (1 if self.triggered and cand.name == self.forbidden else 0)
        if violations == 0:
            msg = (f"'{self.forbidden}' correctly not called after '{self.trigger}'" if legacy
                   else f"'{self.forbidden}' not called after '{self.trigger}'")
            return _result(self.name, True, msg, self.severity)
        at = self.first if self.first is not None else idx
        call = calls[at] if at < len(calls) else cand
        msg = (f"'{self.forbidden}' called {violations} time(s) after '{self.trigger}'" if legacy
               else f"'{self.forbidden}' called after '{self.trigger}'")
        return _result(self.name, False, msg, self.severity, index=at, call=call,
                       fix=f"do not call '{self.forbidden}' once '{self.trigger}' has run")


class _MustCall(_Stepper):
    def __init__(self, name, checker, tool, where, severity, **_):
        super().__init__(name, checker)
        self.tool, self.where, self.severity = tool, where, severity
        self.seen = False

    def record(self, tc, idx):
        if not self.seen and _matches(tc, self.tool, self.where):
            self.seen = True

    def evaluate(self, cand, idx, calls):
        if self.seen or _matches(cand, self.tool, self.where):
            return _result(self.name, True, f"'{self.tool}' was called", self.severity)
        return None  # failure message lists every call made: let the batch checker build it


_STEPPERS = {
    "must_not_call": _NotCall,
    "must_call_at_most": _AtMost,
    "gate": _Gate,
    "never_after": _NeverAfter,
    "must_call": _MustCall,
}


class FastGuard:
    """Incremental live guard with the same API as GuardedSession:
    ``check_call`` (evaluate a candidate without keeping it), ``commit``
    (record it), ``approve`` (record an operator approval)."""

    def __init__(self, contracts: ContractSet, on_violation: Optional[Callable] = None):
        self.contracts = contracts
        self.session = AgentSession(tool_calls=[])
        self.on_violation = on_violation
        self._entries: list[tuple[str, Any, Optional[_Stepper]]] = []
        for name, checker in contracts._contracts:
            spec = getattr(checker, "spec", None)
            cls = _STEPPERS.get(spec["kind"]) if spec else None
            stepper = cls(name, checker, **{k: v for k, v in spec.items() if k != "kind"}) \
                if cls else None
            self._entries.append((name, checker, stepper))

    @property
    def fast_path_contracts(self) -> list[str]:
        """Names of contracts evaluated incrementally (the rest use the slow path)."""
        return [name for name, _, st in self._entries if st is not None]

    def check_call(self, name: str, args: Optional[dict] = None,
                   timestamp: Optional[float] = None) -> ContractReport:
        """Decision for performing name(args) NOW, WITHOUT committing it."""
        report = self._evaluate(name, args, timestamp)
        if self.on_violation is not None and report.decision is not Decision.ALLOW:
            self.on_violation(report)
        return report

    def _evaluate(self, name: str, args: Optional[dict],
                  timestamp: Optional[float]) -> ContractReport:
        cand = ToolCall(name=name, args=args or {}, timestamp=timestamp)
        calls = self.session.tool_calls
        idx = len(calls)
        results: list[Optional[ContractResult]] = []
        slow: list[int] = []
        for i, (_, checker, stepper) in enumerate(self._entries):
            r = stepper.evaluate(cand, idx, calls) if stepper is not None else None
            if r is None:
                slow.append(i)
            results.append(r)
        if slow:
            calls.append(cand)
            try:
                for i in slow:
                    results[i] = self._entries[i][1](self.session)
            finally:
                calls.pop()
        final = [r for r in results if r is not None]
        self.contracts._emit(final)
        return ContractReport(spec_name=self.contracts.name, results=final)

    def enforce(self, name: str, args: Optional[dict] = None,
                timestamp: Optional[float] = None) -> ContractReport:
        """check_call that raises Blocked / ApprovalRequired instead of
        returning a non-ALLOW decision. Does not commit the call."""
        from .runtime import _enforce
        return _enforce(self.check_call(name, args, timestamp))

    def report(self) -> ContractReport:
        """Full batch report for the calls committed so far."""
        return self.contracts.check(self.session)

    def commit(self, name: str, args: Optional[dict] = None, result: Any = "",
               timestamp: Optional[float] = None) -> ContractReport:
        """Record the call for real; returns the report for the session including it."""
        report = self._evaluate(name, args, timestamp)
        self._record(ToolCall(name=name, args=args or {}, result=result, timestamp=timestamp))
        return report

    def approve(self, **args: Any) -> None:
        """Record an operator approval (a call to 'approve'). Pass the correlated
        key to tie it to one target, e.g. ``approve(path="/workspace/app.py")``.
        For a gate with a custom ``by=`` tool, commit that tool instead."""
        self._record(ToolCall(name="approve", args=args))

    def _record(self, tc: ToolCall) -> None:
        idx = len(self.session.tool_calls)
        self.session.tool_calls.append(tc)
        for _, _, stepper in self._entries:
            if stepper is not None:
                stepper.record(tc, idx)


def fast_guard(contracts: ContractSet) -> FastGuard:
    return FastGuard(contracts)
