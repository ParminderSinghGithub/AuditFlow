"""LangGraph state schema for AuditFlow."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict


class AuditFinding(TypedDict):
    """A single grounded compliance or security finding."""

    control_id: str
    severity: Literal["high", "medium", "low", "info"]
    title: str
    evidence_quote: str
    remediation: str


class NodeTrace(TypedDict):
    """Per-node token, cost, and latency record."""

    node: str
    model: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


class AuditState(TypedDict):
    """Main LangGraph state for a single compliance audit thread."""

    thread_id: str
    target_url: str
    raw_html_override: str | None
    headers_override: dict[str, str] | None
    evidence: dict[str, Any]
    retrieved_controls: list[dict[str, Any]]
    findings: list[AuditFinding]
    guardrail_passed: bool
    guardrail_errors: list[str]
    retry_count: int
    hitl_decision: Literal["approved", "re_audit", "rejected"] | None
    hitl_feedback: str | None
    report_path: str | None
    traces: Annotated[list[NodeTrace], add]
    status: Literal[
        "new",
        "evidence_collected",
        "awaiting_signoff",
        "approved",
        "rejected",
        "guardrail_failed",
    ]
