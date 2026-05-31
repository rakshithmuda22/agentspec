"""Framework adapters — convert provider-specific traces into AgentSession.

Get YOUR agent's real tool calls into AgentSpec, whatever stack you run:
  • Anthropic  — from_anthropic_response / from_anthropic_messages
  • OpenAI     — from_openai_response / from_openai_messages (+ Azure/Groq/etc.)
  • Generic    — from_dicts (any framework that logs {name, args, result})
  • OpenTelemetry / OpenInference — from_otel_spans (recorded production traces)

None import a provider SDK — they work on response objects OR plain recorded
dicts, so contracts run in CI against fixtures with zero extra deps.
"""
from agentspec.adapters.anthropic import from_anthropic_response, from_anthropic_messages
from agentspec.adapters.openai import from_openai_response, from_openai_messages
from agentspec.adapters.generic import from_dicts, from_otel_spans

__all__ = [
    "from_anthropic_response", "from_anthropic_messages",
    "from_openai_response", "from_openai_messages",
    "from_dicts", "from_otel_spans",
]
