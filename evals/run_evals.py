"""Gold-dataset + LLM-as-judge evaluation suite for resume tailoring & zero-fabrication."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from langchain_core.exceptions import LangChainException
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from job_applier.config.llm import get_chat_model
from job_applier.config.settings import get_settings
from job_applier.graph.application_graph import build_application_graph
from job_applier.memory.db import Database


class JudgeScore(BaseModel):
    """Structured LLM-as-judge evaluation output."""

    project_relevance_score: int = Field(ge=1, le=5, description="1-5 fit of selected 3 projects to JD")
    skills_groundedness_score: int = Field(ge=1, le=5, description="1-5 zero-fabrication & JD alignment")
    rationale: str


def compute_precision_at_3(predicted: list[str], expected: list[str]) -> float:
    """Compute fraction of predicted 3 projects present in expected gold set."""
    if not predicted:
        return 0.0
    hits = sum(1 for p in predicted[:3] if p in set(expected))
    return round(hits / 3.0, 3)


async def judge_tailoring(jd_text: str, selected_projects: list[str], skills_tex: str) -> JudgeScore:
    """Run LLM-as-judge (JUDGE_MODEL) to score project relevance and groundedness."""
    settings = get_settings()
    messages = [
        SystemMessage(
            content=(
                "You are a strict technical hiring evaluator. Score project_relevance_score (1-5) "
                "and skills_groundedness_score (1-5) for the tailored resume output against the JD."
            )
        ),
        HumanMessage(
            content=(
                f"JD:\n{jd_text}\n\n"
                f"Selected Projects: {selected_projects}\n"
                f"Generated skills.tex:\n{skills_tex}"
            )
        ),
    ]
    try:
        llm = get_chat_model(model_override=settings.judge_model, temperature=0.0).with_structured_output(
            JudgeScore
        )
        return await llm.ainvoke(messages)
    except (LangChainException, RuntimeError, ValueError, OSError):
        fallback = get_chat_model(model_override=settings.llm_model, temperature=0.0).with_structured_output(
            JudgeScore
        )
        return await fallback.ainvoke(messages)


async def run_gold_eval(dataset_path: Path = Path("evals/gold_dataset.jsonl")) -> list[dict[str, Any]]:
    """Run the ApplicationGraph on all gold JDs and report precision, guardrails, judge scores, and cost."""
    settings = get_settings()
    db = Database(settings.database_path)
    await db.init()

    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    results: list[dict[str, Any]] = []
    async with AsyncSqliteSaver.from_conn_string(str(settings.database_path)) as cp:
        graph = build_application_graph(checkpointer=cp, db=db)
        for case in cases:
            job_id = f"eval_{case['id']}_{uuid.uuid4().hex[:6]}"
            tid = f"eval_thread_{uuid.uuid4().hex[:6]}"
            job = {
                "job_id": job_id,
                "source": "manual",
                "company": case["company"],
                "title": case["title"],
                "raw_url": "mailto:eval@example.com",
                "apply_url": "mailto:eval@example.com",
                "routing_type": "direct_email",
                "jd_text": case["jd_text"],
                "status": "new",
            }
            await db.upsert_job(job)
            out = await graph.ainvoke(
                {
                    "thread_id": tid,
                    "app_id": f"app_{tid}",
                    "job": job,
                    "company_brief": {},
                    "tailoring": None,
                    "prefill": None,
                    "hitl_decision": None,
                    "hitl_feedback": None,
                    "traces": [],
                    "status": "new",
                },
                config={"configurable": {"thread_id": tid}},
            )
            tailoring = out.get("tailoring") or {}
            pred = tailoring.get("selected_project_ids", [])
            p_at_3 = compute_precision_at_3(pred, case["expected_projects"])
            judge = await judge_tailoring(
                case["jd_text"], pred, tailoring.get("skills_tex_line", "")
            )
            trace_summary = await db.get_thread_trace_summary(tid)
            results.append(
                {
                    "id": case["id"],
                    "precision_at_3": p_at_3,
                    "guardrail_passed": tailoring.get("guardrail_passed", False),
                    "judge_relevance": judge.project_relevance_score,
                    "judge_groundedness": judge.skills_groundedness_score,
                    "cost_usd": trace_summary.get("total_cost_usd", 0.0),
                    "latency_ms": trace_summary.get("total_latency_ms", 0),
                }
            )

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    asyncio.run(run_gold_eval())
