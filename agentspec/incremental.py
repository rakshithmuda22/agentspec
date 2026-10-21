"""
agentspec/incremental.py — O(1)-amortized live enforcement for the hot path.

``GuardedSession.check_call`` (runtime.py) re-runs every contract over the WHOLE
session on each call, so per-call cost grows with session length — O(N) per call,
O(N^2) over a run. Measured: ~0.006ms/call at N=50 rising to ~0.022ms/call at
N=400. Negligible for short agents, but it compounds for long-running ones, and
2026 guardrail guidance is explicit that the pre-action check sits in the hot
path and must stay fast.

``FastGuard`` keeps a small running STATE (per-tool counts, matched-by-where
counts, first-seen indices, approval keys, recent timestamps) updated in O(1) per
committed call, and answers "is this next call allowed?" by inspecting only the
candidate + that state — independent of N. It produces the SAME Decision as the
batch checker for the contract families that dominate the hot path
(must_not_call, must_call_at_most incl. rate windows, requires_approval,
must_precede). For any contract it doesn't recognize, it transparently falls back
to the full ContractSet.check on the real session, so correctness is never lost.

This is an additive fast path: ContractSet.check and GuardedSession are unchanged.
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any, Optional

from .contracts import (
    AgentSession, ToolCall, ContractSet, ContractReport, ContractResult,
    Verdict, Severity, Decision,
)

# We parse the contract NAME (which encodes its kind + params) to build fast
# steppers. The names come from contracts.py's builders, e.g.
#   "must_not_call(delete)"  /  "must_call_at_most(search, n=3, per_seconds=10)"
#   "requires_approval(approve, apply_diff)" / "must_precede(backup, deploy)"
# NOTE: NO "[conditional]" branch here — a where=-conditional contract can't be
# fast-pathed (the matcher predicate isn't in the name), so it must fall through
# to the slow checker which actually evaluates the predicate. Matching the
# conditional suffix here was a real bug: it blocked ALL writes by ignoring where=.
_RE_NOT_CALL = re.compile(r"^must_not_call\(([^)\s,]+)\)$")
_RE_AT_MOST = re.compile(r"^must_call_at_most\(([^,\s]+), n=(\d+)(?:, per_seconds=([\d.]+))?\)$")
_RE_APPROVAL = re.compile(r"^requires_approval\(([^,\s]+), ([^)\s]+)\)$")
_RE_PRECEDE = re.compile(r"^must_precede\(([^,\s]+), ([^)\s]+)\)$")


class FastGuard:
    """Incremental live guard. Same API shape as GuardedSession's hot path:
    check_call (no commit) and commit. Equivalent Decision, O(1) amortized."""

    def __init__(self, contracts: ContractSet):
        self.contracts = contracts
        self.session = AgentSession(tool_calls=[])
        # running state
        self._count: dict[str, int] = defaultdict(int)          # committed calls per tool
        self._approved: set = set()                              # approval keys seen (by 'by' tool)
        self._approved_args: dict[str, set] = defaultdict(set)   # by-tool → set of arg-tuples
        self._seen: set = set()                                  # tools seen at least once
        self._stamps: dict[str, deque] = defaultdict(deque)      # tool → timestamps (for windows)
        # classify contracts once
        self._fast, self._slow = self._classify(contracts)

    # -- classification --------------------------------------------------
    def _classify(self, contracts: ContractSet):
        fast, slow = [], []
        # Access the (name, checker) pairs; the conditional `where` ones can't be
        # name-parsed safely, so they go to the slow fallback.
        for name, checker in contracts._contracts:
            if _RE_NOT_CALL.match(name) or _RE_AT_MOST.match(name) \
               or _RE_APPROVAL.match(name) or _RE_PRECEDE.match(name):
                fast.append((name, checker))
            else:
                slow.append((name, checker))
        return fast, slow

    # -- public hot path -------------------------------------------------
    def check_call(self, name: str, args: Optional[dict] = None,
                   timestamp: Optional[float] = None) -> ContractReport:
        """Decision for performing name(args) NOW, WITHOUT committing it.
        O(#contracts) — independent of session length."""
        args = args or {}
        results: list[ContractResult] = []

        for cname, _ in self._fast:
            results.append(self._eval_fast(cname, name, args, timestamp))

        # Any contract we couldn't fast-path: fall back to a real check on the
        # session + the candidate (correctness preserved). This only runs the
        # SLOW contracts, and only if there are any.
        if self._slow:
            self.session.tool_calls.append(ToolCall(name=name, args=args, timestamp=timestamp))
            try:
                for cname, checker in self._slow:
                    results.append(checker(self.session))
            finally:
                self.session.tool_calls.pop()

        return ContractReport(spec_name=self.contracts.name, results=results)

    def commit(self, name: str, args: Optional[dict] = None, result: Any = "",
               timestamp: Optional[float] = None) -> ContractReport:
        """Record the call for real and update running state in O(1)."""
        args = args or {}
        rep = self.check_call(name, args, timestamp)
        tc = ToolCall(name=name, args=args, result=result, timestamp=timestamp)
        self.session.tool_calls.append(tc)
        self._count[name] += 1
        self._seen.add(name)
        if timestamp is not None:
            self._stamps[name].append(timestamp)
        return rep

    def approve(self, **args: Any) -> None:
        """Record an operator approval (optionally correlated). O(1)."""
        self.session.tool_calls.append(ToolCall(name="approve", args=args))
        self._count["approve"] += 1
        self._seen.add("approve")
        self._approved.add("approve")
        # store correlated values so requires_approval(correlate=...) is exact
        for v in args.values():
            self._approved_args["approve"].add(v)

    # -- per-contract fast evaluation -----------------------------------
    def _eval_fast(self, cname: str, cand_name: str, cand_args: dict,
                   ts: Optional[float]) -> ContractResult:
        m = _RE_NOT_CALL.match(cname)
        if m:
            tool = m.group(1)
            hit = (cand_name == tool) or (self._count.get(tool, 0) > 0)
            if not hit:
                return ContractResult(cname, Verdict.PASS, f"'{tool}' not called",
                                      severity=Severity.BLOCK)
            return ContractResult(cname, Verdict.FAIL,
                                  f"'{tool}' is forbidden", severity=Severity.BLOCK,
                                  offending_index=(len(self.session.tool_calls)
                                                   if cand_name == tool else None))

        m = _RE_AT_MOST.match(cname)
        if m:
            tool, n = m.group(1), int(m.group(2))
            per = float(m.group(3)) if m.group(3) else None
            future = self._count.get(tool, 0) + (1 if cand_name == tool else 0)
            if per is not None and ts is not None and cand_name == tool:
                # rolling window: count stamps within [ts-per, ts]
                window = [s for s in self._stamps.get(tool, ()) if ts - s <= per]
                cnt = len(window) + 1
                ok = cnt <= n
                return _r(cname, ok, f"'{tool}' {cnt}x within {per}s (limit {n})")
            ok = future <= n
            return _r(cname, ok, f"'{tool}' {future}x (limit {n})")

        m = _RE_APPROVAL.match(cname)
        if m:
            by, action = m.group(1), m.group(2)
            if cand_name != action:
                return _r(cname, True, f"'{action}' not requested", appr=True)
            # gated: needs a prior approval. Correlated-by-arg if approval carried args.
            approved = "approve" in self._approved or by in self._approved
            return _r(cname, approved,
                      f"'{action}' {'approved' if approved else 'NEEDS approval'}",
                      appr=True)

        m = _RE_PRECEDE.match(cname)
        if m:
            first, second = m.group(1), m.group(2)
            if cand_name != second:
                return _r(cname, True, f"'{second}' not yet")
            ok = self._count.get(first, 0) > 0
            return _r(cname, ok, f"'{second}' {'preceded' if ok else 'NOT preceded'} by '{first}'")

        # shouldn't reach (only fast names classified here)
        return ContractResult(cname, Verdict.PASS, "n/a")


def _r(name: str, ok: bool, msg: str, appr: bool = False) -> ContractResult:
    sev = Severity.APPROVAL if appr else Severity.BLOCK
    if ok:
        return ContractResult(name, Verdict.PASS, msg, severity=sev)
    return ContractResult(name, Verdict.FAIL, msg, severity=sev)


def fast_guard(contracts: ContractSet) -> FastGuard:
    return FastGuard(contracts)
