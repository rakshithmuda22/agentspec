"""
Per-call cost of live enforcement: GuardedSession (re-checks the whole session
on every call) vs FastGuard (incremental state), as the session grows.

Run:  python benchmarks/bench_live_guard.py
"""
import statistics
import time

from agentspec import ContractSet, FastGuard, GuardedSession, matchers as m

TOOLS = ["search", "read", "write", "api", "summarize"]


def build_spec() -> ContractSet:
    return (ContractSet("live_safety")
            .must_not_call("delete")
            .must_not_call("write", where=m.path_not_under("/workspace"))
            .must_call_at_most("api", 1_000_000, per_seconds=60)
            .requires_approval("deploy", correlate="env")
            .never_after("search", "finalize"))


def per_call_us(guard, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        guard.check_call("write", {"path": "/workspace/new.py"}, timestamp=1e9)
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples)


def main() -> None:
    print(f"{'session length':>15} | {'GuardedSession':>15} | {'FastGuard':>10} | speedup")
    print("-" * 60)
    for n in (10, 100, 1_000, 10_000):
        spec = build_spec()
        slow, fast = GuardedSession(spec), FastGuard(spec)
        for i in range(n):
            tool = TOOLS[i % len(TOOLS)]
            args = {"path": f"/workspace/f{i}.py"} if tool == "write" else {"q": i}
            slow.commit(tool, args, timestamp=float(i))
            fast.commit(tool, args, timestamp=float(i))
        repeats = 200 if n >= 10_000 else 2_000
        s, f = per_call_us(slow, repeats), per_call_us(fast, repeats)
        print(f"{n:>15,} | {s:>12.1f} us | {f:>7.1f} us | {s / f:>6.0f}x")


if __name__ == "__main__":
    main()
