"""Compiled LangGraph application workflow with SQLite checkpointing."""

from __future__ import annotations

from functools import partial
from typing import Literal

from langgraph.graph import END, START, StateGraph

from job_applier.config.settings import get_settings
from job_applier.graph.nodes import (
    compile_and_verify_node,
    draft_answers_and_email,
    finalize_application,
    hitl_approval_gate,
    playwright_prefill_node,
    research_company_and_jd,
    tailor_resume,
)
from job_applier.graph.state import ApplicationState
from job_applier.memory.db import Database


def _route_after_verify(state: ApplicationState) -> Literal["tailor_resume", "draft_answers_and_email"]:
    settings = get_settings()
    tailoring = state.get("tailoring") or {}
    passed = tailoring.get("guardrail_passed", False)
    retries = tailoring.get("retry_count", 0)
    if not passed and retries < settings.max_tailor_retries:
        return "tailor_resume"
    return "draft_answers_and_email"


def _route_after_hitl(state: ApplicationState) -> Literal["tailor_resume", "finalize_application"]:
    if state.get("hitl_decision") == "edit_requested":
        return "tailor_resume"
    return "finalize_application"


def build_application_graph(checkpointer: object, db: Database | None = None):
    """Build and compile the Phase 1 HITL tailoring & approval StateGraph."""
    builder = StateGraph(ApplicationState)

    builder.add_node("research_company_and_jd", partial(research_company_and_jd, db=db))
    builder.add_node("tailor_resume", partial(tailor_resume, db=db))
    builder.add_node("compile_and_verify", partial(compile_and_verify_node, db=db))
    builder.add_node("draft_answers_and_email", partial(draft_answers_and_email, db=db))
    builder.add_node("playwright_prefill", partial(playwright_prefill_node, db=db))
    builder.add_node("hitl_approval_gate", hitl_approval_gate)
    builder.add_node("finalize_application", partial(finalize_application, db=db))

    builder.add_edge(START, "research_company_and_jd")
    builder.add_edge("research_company_and_jd", "tailor_resume")
    builder.add_edge("tailor_resume", "compile_and_verify")
    builder.add_conditional_edges("compile_and_verify", _route_after_verify)
    builder.add_edge("draft_answers_and_email", "playwright_prefill")
    builder.add_edge("playwright_prefill", "hitl_approval_gate")
    builder.add_conditional_edges("hitl_approval_gate", _route_after_hitl)
    builder.add_edge("finalize_application", END)

    return builder.compile(checkpointer=checkpointer)
