"""LangGraph nodes for JD research, LaTeX tailoring, verification, and HITL approval."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from job_applier.browser.session import prefill_application_form
from job_applier.config.llm import get_chat_model
from job_applier.config.settings import get_settings
from job_applier.graph.state import ApplicationState, PrefillResult, TailoringResult
from job_applier.latex.compiler import compile_and_verify
from job_applier.latex.parser import load_skills_whitelist, parse_projects_tex
from job_applier.latex.renderer import prepare_build_dir
from job_applier.memory.db import Database
from job_applier.memory.qa_store import QAMemoryStore
from job_applier.observability.tracer import trace_node
from job_applier.outreach.email_drafts import save_eml_draft


class JDBriefOutput(BaseModel):
    """Structured analysis of the target role and company."""

    role_category: str = Field(description="e.g., AI/ML Engineer, Applied AI, Backend, Full-Stack")
    must_have_skills: list[str] = Field(description="Core technical skills required by the JD")
    nice_to_have_skills: list[str] = Field(description="Secondary or bonus skills mentioned")
    key_themes: list[str] = Field(description="3-5 core engineering/product themes to highlight")
    requires_task: bool = Field(
        default=False,
        description="True if the posting asks for a take-home assignment, GitHub repo, or open-source PR.",
    )
    task_summary: str | None = Field(
        default=None,
        description="Short summary of the required assignment/repo/PR if requires_task is True.",
    )


class TailorSelectionOutput(BaseModel):
    """Structured selection of 3 projects, achievement variant, and skills.tex."""

    selected_project_ids: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly 3 project IDs ordered from most relevant to least relevant.",
    )
    achievement_variant: Literal["unvibecode", "jee_advanced"] = Field(
        default="unvibecode",
        description=(
            "Choose 'unvibecode' for startups, AI labs, or open-source-focused teams; "
            "choose 'jee_advanced' for traditional MNCs, large enterprises, or quant firms."
        ),
    )
    selection_rationale: str = Field(description="Concise reason why these 3 projects fit the JD.")
    skills_categories: list[str] = Field(
        min_length=5,
        max_length=5,
        description=(
            "Exactly 5 single-line LaTeX skill category lines, each with 7-10 verified skills "
            "filling the full horizontal width cleanly, e.g. "
            r'"\textbf{Languages}{: Python, C++, C, SQL, PL/pgSQL, TypeScript, JavaScript, HTML, CSS}"'
            ". Zero duplicates, zero generic filler, zero fabricated skills."
        ),
    )


_TASK_PATTERNS = (
    r"take[\s\-]?home\s+(?:assignment|task|project|challenge)",
    r"submit\s+(?:a\s+)?(?:github|git)\s+(?:repo|repository|link|pr|pull\s+request)",
    r"open[\s\-]?source\s+(?:contribution|pr|pull\s+request)",
    r"complete\s+(?:this|the)\s+(?:coding\s+)?(?:assignment|task)\s+(?:before|to)\s+apply",
)


def detect_required_task(jd_text: str) -> bool:
    """Deterministically detect if a JD requires a take-home repo, assignment, or PR."""
    return any(re.search(pat, jd_text, re.IGNORECASE) for pat in _TASK_PATTERNS)


async def research_company_and_jd(state: ApplicationState, db: Database | None = None) -> dict[str, Any]:
    """Analyze the JD and company to extract key themes and required skills."""
    settings = get_settings()
    job = state["job"]

    async with trace_node("research_company_and_jd", state["thread_id"], db=db) as span:
        llm = get_chat_model(temperature=0.1).with_structured_output(
            JDBriefOutput, include_raw=True
        )
        messages = [
            SystemMessage(
                content=(
                    "You are an expert technical recruiter and staff engineer. "
                    "Extract only factual requirements from the job description."
                )
            ),
            HumanMessage(
                content=(
                    f"Company: {job['company']}\n"
                    f"Title: {job['title']}\n"
                    f"JD:\n{job['jd_text']}"
                )
            ),
        ]
        result = await llm.ainvoke(messages)
        span.record_llm_response(result["raw"], model=settings.llm_model)
        parsed: JDBriefOutput = result["parsed"]
        brief = parsed.model_dump()
        if detect_required_task(job["jd_text"]) and not brief.get("requires_task"):
            brief["requires_task"] = True
            brief["task_summary"] = brief.get("task_summary") or "Take-home / repo / PR task mentioned in JD."

    return {
        "company_brief": brief,
        "traces": [span.to_dict()],
    }


async def tailor_resume(state: ApplicationState, db: Database | None = None) -> dict[str, Any]:
    """Select the optimal 3 projects and generate a single-line skills.tex."""
    settings = get_settings()
    master_dir = settings.master_latex_dir
    projects_file = master_dir / "src" / "projects.tex"
    if not projects_file.exists():
        projects_file = master_dir / "projects.tex"
    projects = parse_projects_tex(projects_file)
    whitelist = load_skills_whitelist(master_dir / "skills_whitelist.txt")

    prev_tailoring = state.get("tailoring")
    retry_count = (prev_tailoring["retry_count"] + 1) if prev_tailoring else 0
    prior_errors = prev_tailoring["guardrail_errors"] if prev_tailoring else []
    feedback = state.get("hitl_feedback")

    project_catalog = "\n".join(
        f"- ID: {p.project_id} | Title: {p.title} | Tags: {p.tags}\n  LaTeX: {p.raw_latex[:400]}"
        for p in projects
    )
    whitelist_str = ", ".join(sorted(whitelist)) if whitelist else "(No whitelist file found; use only skills present in master projects)"

    retry_notes = ""
    if prior_errors:
        retry_notes += "\nPREVIOUS GUARDRAIL ERRORS TO FIX:\n- " + "\n- ".join(prior_errors)
    if feedback:
        retry_notes += f"\nHUMAN REVIEWER FEEDBACK:\n{feedback}"

    async with trace_node("tailor_resume", state["thread_id"], db=db) as span:
        llm = get_chat_model(temperature=0.1).with_structured_output(
            TailorSelectionOutput, include_raw=True
        )
        messages = [
            SystemMessage(
                content=(
                    "You tailor a LaTeX resume with ZERO fabrication.\n"
                    "Rules:\n"
                    "1. Pick EXACTLY 3 project IDs from the provided catalog.\n"
                    "2. Pick achievement_variant: 'unvibecode' (startups/AI/OSS) or 'jee_advanced' (MNC/enterprise).\n"
                    "3. Write EXACTLY 5 single-line skill categories in skills_categories. Each line MUST contain "
                    "7 to 10 verified skills from the whitelist so it fills the full horizontal width cleanly on 1 line.\n"
                    "Example of the exact density and LaTeX syntax expected:\n"
                    r"\textbf{Languages}{: Python, C++, C, SQL, PL/pgSQL, TypeScript, JavaScript, HTML, CSS}" "\n"
                    r"\textbf{Backend \& APIs}{: FastAPI, Node.js, Express, Microservices, REST APIs, Webhooks, AsyncIO, JWT, Zod}" "\n"
                    r"\textbf{Databases \& Caching}{: PostgreSQL, Redis, SQLAlchemy, Alembic, MySQL, PySpark, pandas, NumPy}" "\n"
                    r"\textbf{Cloud, CI/CD \& Testing}{: Docker, Docker Compose, Kubernetes (AKS), GitHub Actions, Pytest, Linux, Git, Vercel}" "\n"
                    r"\textbf{Frontend \& Applied AI}{: React, Tailwind CSS, LightGBM, PyTorch, scikit-learn, Google Gemini API, MCP, RAG}" "\n"
                    "4. Zero duplicate skills across categories, zero generic soft-skill filler, zero fabricated skills.\n"
                    "5. Every skill MUST be in the allowed whitelist."
                )
            ),
            HumanMessage(
                content=(
                    f"Job Brief:\n{json.dumps(state['company_brief'], indent=2)}\n\n"
                    f"Project Catalog:\n{project_catalog}\n\n"
                    f"Allowed Skills Whitelist:\n{whitelist_str}\n"
                    f"{retry_notes}"
                )
            ),
        ]
        result = await llm.ainvoke(messages)
        span.record_llm_response(result["raw"], model=settings.llm_model)
        parsed: TailorSelectionOutput = result["parsed"]

    skills_lines = [line.replace("\n", " ").strip() for line in parsed.skills_categories]
    tailoring: TailoringResult = {
        "selected_project_ids": parsed.selected_project_ids,
        "achievement_variant": parsed.achievement_variant,
        "selection_rationale": parsed.selection_rationale,
        "skills_tex_line": "\n".join(skills_lines),
        "tex_build_dir": str(settings.data_dir / "builds" / state["job"]["job_id"]),
        "pdf_path": "",
        "extracted_pdf_text": "",
        "guardrail_passed": False,
        "guardrail_errors": [],
        "retry_count": retry_count,
    }
    return {
        "tailoring": tailoring,
        "hitl_feedback": None,
        "traces": [span.to_dict()],
    }


async def compile_and_verify_node(
    state: ApplicationState,
    db: Database | None = None,
    main_tex_name: str = "resume.tex",
) -> dict[str, Any]:
    """Render tailored LaTeX, run pdflatex, and execute pypdf zero-fabrication checks."""
    settings = get_settings()
    master_dir = settings.master_latex_dir
    tailoring = dict(state["tailoring"] or {})

    async with trace_node("compile_and_verify", state["thread_id"], db=db) as span:
        projects_file = master_dir / "src" / "projects.tex"
        if not projects_file.exists():
            projects_file = master_dir / "projects.tex"
        all_projects = {p.project_id: p for p in parse_projects_tex(projects_file)}
        whitelist = load_skills_whitelist(master_dir / "skills_whitelist.txt")

        selected_ids = tailoring.get("selected_project_ids", [])
        selected_blocks = [all_projects[pid] for pid in selected_ids if pid in all_projects]
        skills_categories = [
            line.strip()
            for line in (tailoring.get("skills_tex_line") or "").splitlines()
            if line.strip()
        ]

        if len(selected_blocks) != 3:
            tailoring["guardrail_passed"] = False
            tailoring["guardrail_errors"] = [
                f"Invalid project IDs selected: {selected_ids}. Available: {list(all_projects.keys())}"
            ]
        else:
            build_dir = Path(tailoring["tex_build_dir"])
            prepare_build_dir(
                master_dir=master_dir,
                build_dir=build_dir,
                selected_projects=selected_blocks,
                skills_categories=skills_categories,
                achievement_variant=tailoring.get("achievement_variant", "unvibecode"),
            )
            res = compile_and_verify(
                build_dir=build_dir,
                main_tex_name=main_tex_name,
                selected_projects=selected_blocks,
                skills_categories=skills_categories,
                whitelist=whitelist,
                pdflatex_bin=settings.pdflatex_bin,
            )
            saved_pdf_path = str(res.pdf_path) if res.pdf_path else ""
            if res.guardrail_passed and res.pdf_path and res.pdf_path.exists():
                safe_company = re.sub(r"[^A-Za-z0-9]+", "_", state["job"]["company"]).strip("_")
                safe_title = re.sub(r"[^A-Za-z0-9]+", "_", state["job"]["title"]).strip("_")
                dest_name = f"{safe_company}_{safe_title}_{state['job']['job_id']}.pdf"
                dest_path = settings.saved_resumes_dir / dest_name
                shutil.copy2(res.pdf_path, dest_path)
                saved_pdf_path = str(dest_path)

            tailoring["pdf_path"] = saved_pdf_path
            tailoring["extracted_pdf_text"] = res.extracted_text
            tailoring["guardrail_passed"] = res.guardrail_passed
            tailoring["guardrail_errors"] = res.errors

    if db is not None:
        await db.upsert_application(
            app_id=state["app_id"],
            job_id=state["job"]["job_id"],
            thread_id=state["thread_id"],
            selected_projects=tailoring.get("selected_project_ids"),
            skills_tex=tailoring.get("skills_tex_line"),
            pdf_path=tailoring.get("pdf_path"),
            guardrail_passed=bool(tailoring.get("guardrail_passed")),
        )

    status = "awaiting_approval" if tailoring["guardrail_passed"] else "guardrail_failed"
    return {
        "tailoring": tailoring,
        "status": status,
        "traces": [span.to_dict()],
    }


class DraftApplicationOutput(BaseModel):
    """Grounded form answers and optional direct-application email."""

    form_answers: dict[str, str] = Field(
        description="Standard fields (e.g., why_company, project_highlight, availability) grounded in memory."
    )
    email_subject: str | None = Field(default=None, description="Only if routing_type is direct_email.")
    email_body: str | None = Field(default=None, description="Only if routing_type is direct_email.")


async def draft_answers_and_email(
    state: ApplicationState,
    db: Database | None = None,
) -> dict[str, Any]:
    """Draft grounded form answers or direct email using QAMemoryStore."""
    settings = get_settings()
    job = state["job"]
    tailoring = state.get("tailoring") or {}

    memory_hits: list[dict[str, Any]] = []
    if db is not None:
        store = QAMemoryStore(db)
        memory_hits = store.search(f"{job['company']} {job['title']} {job['jd_text'][:200]}", limit=6)

    async with trace_node("draft_answers_and_email", state["thread_id"], db=db) as span:
        llm = get_chat_model(temperature=0.1).with_structured_output(
            DraftApplicationOutput, include_raw=True
        )
        messages = [
            SystemMessage(
                content=(
                    "Draft concise, grounded application answers using ONLY the candidate's verified "
                    "projects, resume text, and Q&A memory. Never invent metrics, dates, or credentials."
                )
            ),
            HumanMessage(
                content=(
                    f"Company: {job['company']} | Title: {job['title']} | Routing: {job['routing_type']}\n"
                    f"Selected Projects: {tailoring.get('selected_project_ids', [])}\n"
                    f"Past Q&A Memory:\n{json.dumps(memory_hits, indent=2)}\n\n"
                    f"Resume Extract:\n{(tailoring.get('extracted_pdf_text') or '')[:1500]}"
                )
            ),
        ]
        result = await llm.ainvoke(messages)
        span.record_llm_response(result["raw"], model=settings.llm_model)
        parsed: DraftApplicationOutput = result["parsed"]

    prefill: PrefillResult = {
        "status": "manual_email" if job["routing_type"] == "direct_email" else "ready_for_review",
        "drafted_answers": parsed.form_answers,
        "drafted_email_subject": parsed.email_subject,
        "drafted_email_body": parsed.email_body,
        "eml_draft_path": None,
        "screenshot_path": None,
        "note": "Drafted grounded answers.",
    }
    return {"prefill": prefill, "traces": [span.to_dict()]}


async def playwright_prefill_node(
    state: ApplicationState,
    db: Database | None = None,
) -> dict[str, Any]:
    """Pre-fill ATS/Google Form via Playwright and capture screenshot (never clicks Submit)."""
    settings = get_settings()
    job = state["job"]
    tailoring = state.get("tailoring") or {}
    prefill = dict(state.get("prefill") or {})

    async with trace_node("playwright_prefill", state["thread_id"], db=db) as span:
        pdf_path = Path(tailoring.get("pdf_path") or "")
        if job["routing_type"] == "direct_email":
            to_addr = job["apply_url"].removeprefix("mailto:")
            subj = prefill.get("drafted_email_subject") or f"Application for {job['title']} - {job['company']}"
            body = prefill.get("drafted_email_body") or ""
            eml_path = settings.data_dir / "drafts" / f"{job['job_id']}.eml"
            save_eml_draft(to_addr, subj, body, pdf_path if pdf_path.exists() else None, eml_path)
            prefill["status"] = "manual_email"
            prefill["eml_draft_path"] = str(eml_path)
            prefill["note"] = "Saved .eml draft with tailored PDF attached; ready for you to send."
        else:
            screenshot_path = settings.data_dir / "screenshots" / f"{job['job_id']}.png"
            outcome = await prefill_application_form(
                apply_url=job["apply_url"],
                answers=prefill.get("drafted_answers", {}),
                pdf_path=pdf_path,
                screenshot_path=screenshot_path,
                headless=True,
            )
            prefill["status"] = outcome.status
            prefill["screenshot_path"] = outcome.screenshot_path
            prefill["note"] = outcome.note

    if db is not None:
        await db.upsert_application(
            app_id=state["app_id"],
            job_id=job["job_id"],
            thread_id=state["thread_id"],
            form_answers=prefill.get("drafted_answers"),
            guardrail_passed=bool(tailoring.get("guardrail_passed")),
        )

    return {"prefill": prefill, "traces": [span.to_dict()]}


async def hitl_approval_gate(state: ApplicationState) -> dict[str, Any]:
    """Pause execution at a LangGraph interrupt() for 1-click human verification."""
    tailoring = state["tailoring"] or {}
    brief = state.get("company_brief") or {}
    payload = {
        "thread_id": state["thread_id"],
        "company": state["job"]["company"],
        "title": state["job"]["title"],
        "apply_url": state["job"]["apply_url"],
        "requires_task": bool(brief.get("requires_task", False)),
        "task_summary": brief.get("task_summary"),
        "selected_project_ids": tailoring.get("selected_project_ids", []),
        "achievement_variant": tailoring.get("achievement_variant", "unvibecode"),
        "skills_tex_line": tailoring.get("skills_tex_line", ""),
        "pdf_path": tailoring.get("pdf_path", ""),
        "guardrail_passed": tailoring.get("guardrail_passed", False),
        "guardrail_errors": tailoring.get("guardrail_errors", []),
    }
    decision_payload = interrupt(payload)
    decision = decision_payload.get("decision", "rejected")
    feedback = decision_payload.get("feedback")
    return {
        "hitl_decision": decision,
        "hitl_feedback": feedback,
    }


async def finalize_application(state: ApplicationState, db: Database | None = None) -> dict[str, Any]:
    """Persist the human decision to SQLite and mark the thread complete."""
    decision = state.get("hitl_decision") or "rejected"
    final_status = "approved" if decision == "approved" else "rejected"

    if db is not None:
        await db.upsert_application(
            app_id=state["app_id"],
            job_id=state["job"]["job_id"],
            thread_id=state["thread_id"],
            guardrail_passed=bool((state.get("tailoring") or {}).get("guardrail_passed")),
            hitl_decision=decision,
            hitl_feedback=state.get("hitl_feedback"),
        )

    return {"status": final_status}
