"""LangGraph Phase 4 referral enrichment, personalized outreach drafting, and HITL gate."""

from __future__ import annotations

import json
import re
import uuid
from functools import partial
from operator import add
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from job_applier.config.llm import get_chat_model
from job_applier.config.settings import get_settings
from job_applier.memory.db import Database
from job_applier.observability.tracer import trace_node
from job_applier.outreach.email_drafts import save_eml_draft
from job_applier.outreach.referral_finder import (
    CompanySize,
    ReferralCandidate,
    lookup_contact_via_contactout,
    prioritize_referral_candidates,
    remaining_daily_outreach_quota,
)


class OutreachDraftOutput(BaseModel):
    """Structured personalized referral outreach pack for a single contact."""

    cold_email_subject: str
    cold_email_body: str
    linkedin_connection_note: str = Field(max_length=300)
    linkedin_followup_dm: str


class OutreachState(TypedDict):
    """State for referral enrichment and 1-click HITL outreach approval."""

    thread_id: str
    job_id: str
    company: str
    role_title: str
    apply_url: str
    pdf_path: str | None
    company_size: CompanySize
    raw_candidates: list[dict[str, Any]]
    prioritized_contacts: list[dict[str, Any]]
    drafts: list[dict[str, Any]]
    hitl_decision: Literal["approved", "rejected"] | None
    traces: Annotated[list[dict[str, Any]], add]
    status: Literal["new", "rate_limited", "awaiting_approval", "approved", "rejected"]


async def prioritize_and_enrich_node(state: OutreachState, db: Database | None = None) -> dict[str, Any]:
    """Prioritize RGIPT alumni first, scale to company size, and enrich emails via ContactOut."""
    candidates = [
        ReferralCandidate(
            full_name=c["full_name"],
            role=c["role"],
            company=state["company"],
            linkedin_url=c["linkedin_url"],
            is_rgipt_alumni=bool(c.get("is_rgipt_alumni", False)),
            email=c.get("email"),
        )
        for c in state.get("raw_candidates", [])
    ]
    selected = prioritize_referral_candidates(candidates, company_size=state.get("company_size", "midsize"))

    if db is not None:
        quota = remaining_daily_outreach_quota(db)
        selected = selected[:quota]
        if not selected:
            return {"prioritized_contacts": [], "status": "rate_limited"}

    enriched: list[dict[str, Any]] = []
    for c in selected:
        email = c.email or await lookup_contact_via_contactout(c.linkedin_url)
        enriched.append(
            {
                "contact_id": uuid.uuid4().hex[:12],
                "full_name": c.full_name,
                "role": c.role,
                "company": c.company,
                "linkedin_url": c.linkedin_url,
                "is_rgipt_alumni": c.is_rgipt_alumni,
                "email": email,
            }
        )
    return {"prioritized_contacts": enriched}


async def draft_outreach_node(state: OutreachState, db: Database | None = None) -> dict[str, Any]:
    """Draft personalized cold email, <=300-char connection note, and follow-up DM per contact."""
    if state.get("status") == "rate_limited" or not state.get("prioritized_contacts"):
        return {"drafts": [], "status": "rate_limited"}

    settings = get_settings()
    drafts: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []

    async with trace_node("draft_outreach", state["thread_id"], db=db) as span:
        llm = get_chat_model(temperature=0.2).with_structured_output(
            OutreachDraftOutput, include_raw=True
        )
        for contact in state["prioritized_contacts"]:
            alumni_note = (
                "They are an RGIPT alumnus/alumna — mention shared RGIPT background naturally."
                if contact["is_rgipt_alumni"]
                else "Reference their engineering/AI work at the company."
            )
            messages = [
                SystemMessage(
                    content=(
                        "Write concise, respectful referral outreach for a B.Tech CSE (RGIPT) candidate. "
                        "Keep linkedin_connection_note strictly <= 300 characters. Zero hype or fluff."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Target Role: {state['role_title']} at {state['company']}\n"
                        f"Apply URL: {state['apply_url']}\n"
                        f"Contact: {contact['full_name']} ({contact['role']})\n"
                        f"{alumni_note}"
                    )
                ),
            ]
            result = await llm.ainvoke(messages)
            span.record_llm_response(result["raw"], model=settings.llm_model)
            parsed: OutreachDraftOutput = result["parsed"]
            safe_company = re.sub(r"[^A-Za-z0-9]+", "_", state["company"]).strip("_")
            safe_name = re.sub(r"[^A-Za-z0-9]+", "_", contact["full_name"]).strip("_")
            eml_path = settings.data_dir / "drafts" / "referrals" / f"{safe_company}_{safe_name}.eml"
            pdf_file = Path(state["pdf_path"]) if state.get("pdf_path") else None
            save_eml_draft(
                to_email=contact.get("email") or "",
                subject=parsed.cold_email_subject,
                body=parsed.cold_email_body,
                attachment_path=pdf_file,
                out_path=eml_path,
            )
            drafts.append(
                {
                    "contact": contact,
                    "cold_email_subject": parsed.cold_email_subject,
                    "cold_email_body": parsed.cold_email_body,
                    "linkedin_connection_note": parsed.linkedin_connection_note[:300],
                    "linkedin_followup_dm": parsed.linkedin_followup_dm,
                    "eml_draft_path": str(eml_path),
                }
            )
        traces.append(span.to_dict())

    return {"drafts": drafts, "traces": traces, "status": "awaiting_approval"}


async def hitl_outreach_gate(state: OutreachState) -> dict[str, Any]:
    """Pause at LangGraph interrupt() for 1-click human approval before any outreach is sent."""
    if state.get("status") == "rate_limited":
        return {"hitl_decision": "rejected"}

    decision_payload = interrupt(
        {
            "thread_id": state["thread_id"],
            "company": state["company"],
            "role_title": state["role_title"],
            "drafts": state["drafts"],
        }
    )
    return {"hitl_decision": decision_payload.get("decision", "rejected")}


async def persist_outreach_node(state: OutreachState, db: Database | None = None) -> dict[str, Any]:
    """Persist approved or rejected outreach drafts to SQLite."""
    decision = state.get("hitl_decision") or "rejected"
    final_status = "approved" if decision == "approved" else "rejected"

    if db is not None and state.get("drafts"):
        with db._connect() as conn:
            for item in state["drafts"]:
                c = item["contact"]
                conn.execute(
                    """
                    INSERT INTO contacts (id, company, full_name, role, is_rgipt_alumni, linkedin_url, email, lookup_source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(linkedin_url) DO UPDATE SET email = COALESCE(excluded.email, contacts.email)
                    """,
                    (
                        c["contact_id"],
                        c["company"],
                        c["full_name"],
                        c["role"],
                        int(c["is_rgipt_alumni"]),
                        c["linkedin_url"],
                        c.get("email"),
                        "contactout" if c.get("email") else "manual",
                    ),
                )
                msg_status = "approved" if decision == "approved" else "skipped"
                for channel, subj, body in (
                    ("email", item["cold_email_subject"], item["cold_email_body"]),
                    ("linkedin_connect", None, item["linkedin_connection_note"]),
                    ("linkedin_dm", None, item["linkedin_followup_dm"]),
                ):
                    conn.execute(
                        """
                        INSERT INTO outreach_messages (id, contact_id, job_id, channel, subject, body, status)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            uuid.uuid4().hex[:12],
                            c["contact_id"],
                            state.get("job_id"),
                            channel,
                            subj,
                            json.dumps(body) if not isinstance(body, str) else body,
                            msg_status,
                        ),
                    )
            conn.commit()

    return {"status": final_status}


def build_outreach_graph(checkpointer: object, db: Database | None = None):
    """Build and compile the Phase 4 HITL referral outreach StateGraph."""
    builder = StateGraph(OutreachState)
    builder.add_node("prioritize_and_enrich", partial(prioritize_and_enrich_node, db=db))
    builder.add_node("draft_outreach", partial(draft_outreach_node, db=db))
    builder.add_node("hitl_outreach_gate", hitl_outreach_gate)
    builder.add_node("persist_outreach", partial(persist_outreach_node, db=db))

    builder.add_edge(START, "prioritize_and_enrich")
    builder.add_edge("prioritize_and_enrich", "draft_outreach")
    builder.add_edge("draft_outreach", "hitl_outreach_gate")
    builder.add_edge("hitl_outreach_gate", "persist_outreach")
    builder.add_edge("persist_outreach", END)
    return builder.compile(checkpointer=checkpointer)
