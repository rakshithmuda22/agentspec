"""
agentspec/reporter.py — Human-readable report generation for contract check results.
No API calls. Pure formatting.
"""
from __future__ import annotations

import logging
from agentspec.contracts import ContractReport, Verdict

logger = logging.getLogger("agentspec")


def print_report(
    report: ContractReport,
    show_session_trace: bool = False,
    call_names: list[str] | None = None,
) -> str:
    """
    Format and log a contract report. Returns the formatted string.

    Uses the 'agentspec' logger at INFO level so users can control output
    via standard Python logging configuration.
    """
    output = format_report(report, show_session_trace, call_names)
    logger.info(output)
    return output


def format_report(
    report: ContractReport,
    show_session_trace: bool = False,
    call_names: list[str] | None = None,
) -> str:
    """Return the formatted multi-line report without logging it."""
    return "\n".join(_format_report(report, show_session_trace, call_names))


def _format_report(
    report: ContractReport,
    show_session_trace: bool = False,
    call_names: list[str] | None = None,
) -> list[str]:
    """Build the formatted report lines without side effects."""
    BORDER = "=" * 60
    THIN = "-" * 60

    lines = [
        "",
        BORDER,
        "  AgentSpec — Contract Report",
        f"  Spec: '{report.spec_name}'",
        THIN,
    ]

    if show_session_trace and call_names is not None:
        lines.append("  Tool call trace:")
        for i, name in enumerate(call_names):
            lines.append(f"    [{i}] {name}")
        lines.append(THIN)

    for result in report.results:
        icon = {Verdict.PASS: "\u2713", Verdict.FAIL: "\u2717"}.get(result.verdict, "!")
        loc = f" @call[{result.offending_index}]" if result.offending_index is not None else ""
        lines.append(f"  [{icon}] {result.contract_name}{loc}")
        lines.append(f"      {result.message}")

    lines.extend([
        THIN,
        f"  {report.passed} passed / {report.failed} failed"
        + (f" / {report.warned} warned" if report.warned else ""),
        f"  Overall verdict: {report.overall.value}",
        BORDER,
        "",
    ])
    return lines


def format_summary(report: ContractReport) -> str:
    """One-line summary suitable for CI output or logging."""
    return (
        f"AgentSpec '{report.spec_name}': "
        f"{report.passed} passed, {report.failed} failed"
        + (f", {report.warned} warned" if report.warned else "")
        + f" — {report.overall.value}"
    )
