# Launch / sharing kit

Honest copy you can post to validate demand BEFORE building more. The goal of
posting is not applause — it's to learn whether anyone actually wants this. One
real "I'd use this for X" reply is worth more than 100 upvotes.

---

## Show HN / r/LLMDevs / r/AI_Agents title

> Show HN: AgentSpec — pytest-style behavioral contracts for LLM agents (checks
> tool-call order/count/gates deterministically, not with an LLM judge)

## The post (short, problem-first, no hype)

I kept hitting the same thing building agents: the final answer looks fine, so
output evals pass it — but the agent *misbehaved* on the way there. It issued a
refund without checking the policy. It called a delete tool it should never
touch. The output never reveals that.

LLM-as-judge evals can't see it (they grade the answer, not the steps) and
they're non-deterministic anyway. So I wrote AgentSpec: you declare behavioral
rules and it checks them as a deterministic fact.

```python
spec = (ContractSet("refund_agent")
        .must_precede("check_refund_policy", "process_refund")
        .must_not_call("delete_account")
        .must_call_at_most("expensive_api", n=3))

spec.check(session).assert_all_pass()   # pure python, microseconds, no API key
```

Works on OpenAI / Anthropic / OpenTelemetry traces (adapters included), zero
deps, 114 tests. There's a runnable demo where an answer passes an LLM judge but
AgentSpec catches the skipped policy check + the delete call.

It is NOT a content-safety tool (that's NeMo/Lakera) or an answer-quality grader
(that's DeepEval). It's the behavioral floor you run alongside those — the 2026
pattern of "let the cheap deterministic gate decide what's worth a judge's
tokens."

Repo: <link>   |   `pip install llm-agentspec`

**Honest question for you:** if you build agents — would you actually write these
contracts, or is the activation energy too high? What would make you use it (or
not)? I'd rather hear "I wouldn't" with a reason than ship into a void.

---

## The honest ask (this is the real point)

Post it, then watch for:
- Does anyone say "I have exactly this problem"? → signal to keep going.
- Does everyone say "I'd just write an assert"? → the lib needs a sharper wedge
  (probably runtime enforcement or a CLI on existing traces), or it's a feature
  not a product.
- Silence? → that's data too. Most tools die at discovery; that's not a quality
  verdict, it's the default. Decide if it's worth pushing or if it's done its job
  as your system's enforcement layer + a portfolio piece.

Don't add features to dodge this feedback. Ship the ask first.
