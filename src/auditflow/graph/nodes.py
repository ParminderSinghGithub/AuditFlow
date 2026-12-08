"""LangGraph nodes for evidence collection, pgvector/FTS5 RAG, LLM analysis, guardrail, and HITL."""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from auditflow.collector.browser_audit import collect_web_evidence
from auditflow.config.llm import get_chat_model
from auditflow.config.settings import get_settings
from auditflow.graph.guardrails import verify_evidence_guardrail
from auditflow.graph.state import AuditState
from auditflow.memory.store import DEFAULT_POLICY_CONTROLS, AuditMemoryStore
from auditflow.observability.tracer import trace_node


class FindingModel(BaseModel):
    """Structured compliance finding."""

    control_id: str = Field(description="Exact control_id from retrieved policy controls")
    severity: Literal["high", "medium", "low", "info"]
    title: str
    evidence_quote: str = Field(
        description="Verbatim header name/value, form attribute, or metric from the captured evidence."
    )
    remediation: str


class AuditAnalysisOutput(BaseModel):
    """Structured audit findings list."""

    findings: list[FindingModel] = Field(min_length=1, max_length=8)


async def collect_evidence_node(state: AuditState, store: AuditMemoryStore | None = None) -> dict[str, Any]:
    """Capture DOM, forms, cookies, and HTTP security headers via Playwright/httpx."""
    settings = get_settings()
    async with trace_node("collect_evidence", state["thread_id"], store=store) as span:
        shot_path = settings.data_dir / "screenshots" / f"{state['thread_id']}.png"
        ev = await collect_web_evidence(
            url=state["target_url"],
            screenshot_path=shot_path,
            raw_html_override=state.get("raw_html_override"),
            headers_override=state.get("headers_override"),
        )
    return {
        "evidence": ev.to_dict(),
        "status": "evidence_collected",
        "traces": [span.to_dict()],
    }


async def retrieve_controls_node(state: AuditState, store: AuditMemoryStore) -> dict[str, Any]:
    """Retrieve relevant compliance controls from pgvector / SQLite FTS5 memory."""
    async with trace_node("retrieve_controls", state["thread_id"], store=store) as span:
        ev = state["evidence"]
        query = (
            f"security headers {json.dumps(ev.get('security_headers', {}))} "
            f"forms {len(ev.get('forms', []))} cookies {len(ev.get('cookies', []))} "
            f"privacy {len(ev.get('privacy_links', []))} accessibility alt {ev.get('images_missing_alt', 0)}"
        )
        controls = store.search_controls(query, limit=5)
    return {"retrieved_controls": controls, "traces": [span.to_dict()]}


async def analyze_findings_node(state: AuditState, store: AuditMemoryStore | None = None) -> dict[str, Any]:
    """Analyze captured evidence against retrieved policy controls using structured LLM output."""
    settings = get_settings()
    retry_count = state.get("retry_count", 0) + (1 if state.get("guardrail_errors") else 0)
    prior_errors = state.get("guardrail_errors", [])
    feedback = state.get("hitl_feedback")

    extra_notes = ""
    if prior_errors:
        extra_notes += "\nFIX THESE GUARDRAIL ERRORS:\n- " + "\n- ".join(prior_errors)
    if feedback:
        extra_notes += f"\nHUMAN AUDITOR FEEDBACK:\n{feedback}"

    async with trace_node("analyze_findings", state["thread_id"], store=store) as span:
        llm = get_chat_model(temperature=0.0).with_structured_output(
            AuditAnalysisOutput, include_raw=True
        )
        messages = [
            SystemMessage(
                content=(
                    "You are an autonomous security & compliance auditor.\n"
                    "Rules:\n"
                    "1. Cite ONLY control_id values from the provided Retrieved Controls.\n"
                    "2. In evidence_quote, copy verbatim header names/values or counts from Captured Evidence.\n"
                    "3. Zero fabrication — never invent headers, URLs, or issues not present in the evidence."
                )
            ),
            HumanMessage(
                content=(
                    f"Retrieved Controls:\n{json.dumps(state['retrieved_controls'], indent=2)}\n\n"
                    f"Captured Evidence:\n{json.dumps(state['evidence'], indent=2)}\n"
                    f"{extra_notes}"
                )
            ),
        ]
        result = await llm.ainvoke(messages)
        span.record_llm_response(result["raw"], model=settings.llm_model)
        parsed: AuditAnalysisOutput = result["parsed"]

    return {
        "findings": [f.model_dump() for f in parsed.findings],
        "retry_count": retry_count,
        "hitl_feedback": None,
        "traces": [span.to_dict()],
    }


async def verify_guardrail_node(state: AuditState, store: AuditMemoryStore | None = None) -> dict[str, Any]:
    """Run deterministic zero-hallucination verification on all findings."""
    valid_ids = {c["control_id"] for c in DEFAULT_POLICY_CONTROLS}
    valid_ids.update(c["control_id"] for c in state.get("retrieved_controls", []))

    async with trace_node("verify_guardrail", state["thread_id"], store=store) as span:
        errors = verify_evidence_guardrail(
            findings=state.get("findings", []),
            evidence=state.get("evidence", {}),
            valid_control_ids=valid_ids,
        )
        passed = len(errors) == 0

    if store is not None:
        store.upsert_audit(
            thread_id=state["thread_id"],
            target_url=state["target_url"],
            status="awaiting_signoff" if passed else "guardrail_failed",
            findings=state.get("findings"),
            guardrail_passed=passed,
        )

    return {
        "guardrail_passed": passed,
        "guardrail_errors": errors,
        "status": "awaiting_signoff" if passed else "guardrail_failed",
        "traces": [span.to_dict()],
    }


async def hitl_signoff_gate(state: AuditState) -> dict[str, Any]:
    """Pause at LangGraph interrupt() for human auditor sign-off."""
    decision_payload = interrupt(
        {
            "thread_id": state["thread_id"],
            "target_url": state["target_url"],
            "findings": state.get("findings", []),
            "guardrail_passed": state.get("guardrail_passed", False),
        }
    )
    return {
        "hitl_decision": decision_payload.get("decision", "rejected"),
        "hitl_feedback": decision_payload.get("feedback"),
    }


async def generate_report_node(state: AuditState, store: AuditMemoryStore | None = None) -> dict[str, Any]:
    """Write final Markdown audit report and persist final decision."""
    settings = get_settings()
    decision = state.get("hitl_decision") or "rejected"
    final_status = "approved" if decision == "approved" else "rejected"

    report_path = settings.data_dir / "reports" / f"{state['thread_id']}.md"
    lines = [
        f"# AuditFlow Report — {state['target_url']}",
        f"- **Thread ID**: `{state['thread_id']}`",
        f"- **Status**: `{final_status}`",
        f"- **Guardrail Passed**: `{state.get('guardrail_passed', False)}`",
        "",
        "## Findings",
    ]
    for f in state.get("findings", []):
        lines.extend(
            [
                f"### [{f['severity'].upper()}] {f['title']} (`{f['control_id']}`)",
                f"- **Evidence**: `{f['evidence_quote']}`",
                f"- **Remediation**: {f['remediation']}",
                "",
            ]
        )
    report_md = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    if store is not None:
        store.upsert_audit(
            thread_id=state["thread_id"],
            target_url=state["target_url"],
            status=final_status,
            findings=state.get("findings"),
            guardrail_passed=bool(state.get("guardrail_passed")),
            hitl_decision=decision,
            hitl_feedback=state.get("hitl_feedback"),
            report_path=str(report_path),
            report_md=report_md,
        )

    return {"status": final_status, "report_path": str(report_path)}
