# AgentSpec — Architecture

## Core idea

An agent run is an ordered list of tool calls. AgentSpec checks rules about that
list — which tools, in what order, how many times, with which arguments, behind
which approvals — and returns a deterministic verdict. No model is involved in
checking, so the same trace always gets the same answer.

```
trace (Anthropic / OpenAI / OTel spans / dicts)
    │  agentspec.adapters
    ▼
AgentSession  (ordered list of ToolCall: name, args, result, timestamp)
    │
    ▼
ContractSet.check(session)        ← each contract is a function session -> ContractResult
    │
    ▼
ContractReport
    ├── per-contract verdict (PASS / FAIL / WARN), offending call index + args
    ├── overall: PASS / FAIL
    ├── decision: allow / block / require_approval   (from contract severities)
    └── assert_all_pass()  → AssertionError in pytest
```

## Design decisions

### 1. Contracts are Python method calls, not YAML
`spec.must_call_before("search", "summarize")` reads like the rule it encodes,
gets IDE completion, and can be computed (`n=budget // cost_per_call`).

### 2. Zero runtime dependencies
Only the standard library (dataclasses, enum, typing, logging, urllib.parse).
Adapters accept SDK objects *or* plain dicts, so they never import a provider
SDK and run against JSON fixtures in CI.

### 3. Severity → decision
Each contract has a severity: BLOCK and APPROVAL violations are hard FAILs,
WARN and AUDIT violations are reported as WARN and never fail a run. The report
folds them into one decision: any BLOCK → `block`, else any APPROVAL →
`require_approval`, else `allow`. That one value is what a live guard acts on.

### 4. Gates pass vacuously
`must_call_before(a, b)` requires both calls. Approval-style rules need the
opposite: "if `deploy` happens, an `approve` must come first; if it never
happens, fine". `must_precede` / `requires_approval` implement that, and
`correlate="path"` ties each approval to one target, so approving `/a` does not
unlock `/b`.

### 5. Two live guards with identical results
- `GuardedSession` appends the candidate call and re-runs `ContractSet.check`.
  Simple and obviously correct, but O(N) per call.
- `FastGuard` builds a small state machine per contract from the structured
  description every built-in contract records (`checker.spec`): match counts,
  first offending index, gate state, a sorted window of timestamps. A check reads
  that state plus the candidate; a commit updates it. Cost per check does not
  depend on session length (window rate limits use a binary search over the
  current window).

  Contracts without an incremental version (and custom `add()` checkers) are
  run on the real session, so results never diverge. Equivalence is enforced by
  a randomized differential test (`tests/test_incremental.py`): 400 random specs
  (where= predicates, correlated approvals, severities, rolling windows,
  out-of-order and missing timestamps), checked call by call against the batch
  checker for verdict, severity, message and offending index.

### 6. pytest integration
`report.assert_all_pass()` raises an AssertionError listing each failed contract
and the offending call index, so a contract suite is an ordinary pytest test.
The package also registers a pytest plugin (`contract_spec`, `agent_session`,
`assert_contracts` fixtures) via the `pytest11` entry point.

## What this is not

- Not an answer-quality grader (use DeepEval / RAGAS / an LLM judge for that).
- Not a content-safety classifier (PII, jailbreaks): it sees tool names and
  arguments, not meaning.
- Not a sandbox. A live guard decides whether a call *should* run; your code
  still has to honor the decision.
