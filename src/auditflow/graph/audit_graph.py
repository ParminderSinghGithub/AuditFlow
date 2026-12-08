"""Compiled LangGraph cyclic audit workflow with persistent HITL checkpointing."""

from __future__ import annotations

from functools import partial
from typing import Literal

from langgraph.graph import END, START, StateGraph

from auditflow.config.settings import get_settings
from auditflow.graph.nodes import (
    analyze_findings_node,
    collect_evidence_node,
    generate_report_node,
    hitl_signoff_gate,
    retrieve_controls_node,
    verify_guardrail_node,
)
from auditflow.graph.state import AuditState
from auditflow.memory.store import AuditMemoryStore


def _route_after_verify(state: AuditState) -> Literal["analyze_findings", "hitl_signoff_gate"]:
    settings = get_settings()
    if not state.get("guardrail_passed", False) and state.get("retry_count", 0) < settings.max_verify_retries:
        return "analyze_findings"
    return "hitl_signoff_gate"


def _route_after_hitl(state: AuditState) -> Literal["analyze_findings", "generate_report"]:
    if state.get("hitl_decision") == "re_audit":
        return "analyze_findings"
    return "generate_report"


def build_audit_graph(checkpointer: object, store: AuditMemoryStore):
    """Build and compile the cyclic AuditFlow StateGraph."""
    builder = StateGraph(AuditState)

    builder.add_node("collect_evidence", partial(collect_evidence_node, store=store))
    builder.add_node("retrieve_controls", partial(retrieve_controls_node, store=store))
    builder.add_node("analyze_findings", partial(analyze_findings_node, store=store))
    builder.add_node("verify_guardrail", partial(verify_guardrail_node, store=store))
    builder.add_node("hitl_signoff_gate", hitl_signoff_gate)
    builder.add_node("generate_report", partial(generate_report_node, store=store))

    builder.add_edge(START, "collect_evidence")
    builder.add_edge("collect_evidence", "retrieve_controls")
    builder.add_edge("retrieve_controls", "analyze_findings")
    builder.add_edge("analyze_findings", "verify_guardrail")
    builder.add_conditional_edges("verify_guardrail", _route_after_verify)
    builder.add_conditional_edges("hitl_signoff_gate", _route_after_hitl)
    builder.add_edge("generate_report", END)

    return builder.compile(checkpointer=checkpointer)
