"""LangGraph state schema for the Phase 1-2 Application pipeline."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict


class JobRecord(TypedDict):
    """Normalized job posting metadata."""

    job_id: str
    source: Literal["linkedin_job", "linkedin_post", "career_page", "job_board", "manual"]
    company: str
    title: str
    raw_url: str
    apply_url: str
    routing_type: Literal["official_ats", "google_form", "custom_form", "direct_email"]
    jd_text: str


class TailoringResult(TypedDict):
    """Output of resume tailoring and deterministic verification."""

    selected_project_ids: list[str]
    achievement_variant: Literal["unvibecode", "jee_advanced"]
    selection_rationale: str
    skills_tex_line: str
    tex_build_dir: str
    pdf_path: str
    extracted_pdf_text: str
    guardrail_passed: bool
    guardrail_errors: list[str]
    retry_count: int


class NodeTrace(TypedDict):
    """Per-node token, cost, and latency record."""

    node: str
    model: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


class PrefillResult(TypedDict):
    """Output of grounded form/email drafting and Playwright pre-fill."""

    status: Literal["ready_for_review", "blocked_login", "blocked_captcha", "manual_email", "error"]
    drafted_answers: dict[str, str]
    drafted_email_subject: str | None
    drafted_email_body: str | None
    eml_draft_path: str | None
    screenshot_path: str | None
    note: str


class ApplicationState(TypedDict):
    """Main LangGraph state for a single job application thread."""

    thread_id: str
    app_id: str
    job: JobRecord
    company_brief: dict[str, Any]
    tailoring: TailoringResult | None
    prefill: PrefillResult | None
    hitl_decision: Literal["approved", "rejected", "edit_requested"] | None
    hitl_feedback: str | None
    traces: Annotated[list[NodeTrace], add]
    status: Literal[
        "new",
        "tailored",
        "awaiting_approval",
        "approved",
        "rejected",
        "guardrail_failed",
    ]
