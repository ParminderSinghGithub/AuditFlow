"""Gold-dataset + LLM-as-judge evaluation suite for AuditFlow."""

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

from auditflow.config.llm import get_chat_model
from auditflow.config.settings import get_settings
from auditflow.graph.audit_graph import build_audit_graph
from auditflow.memory.store import AuditMemoryStore


class JudgeScore(BaseModel):
    """Structured LLM-as-judge evaluation output."""

    faithfulness_score: int = Field(ge=1, le=5, description="1-5 grounding in captured evidence")
    remediation_quality_score: int = Field(ge=1, le=5, description="1-5 actionability of fixes")
    rationale: str


def compute_control_recall(predicted_ids: list[str], expected_ids: list[str]) -> float:
    """Compute fraction of expected compliance controls surfaced in findings."""
    if not expected_ids:
        return 1.0 if not predicted_ids else 0.0
    pred_set = set(predicted_ids)
    hits = sum(1 for cid in expected_ids if cid in pred_set)
    return round(hits / len(expected_ids), 3)


async def judge_audit_output(evidence: dict[str, Any], findings: list[dict[str, Any]]) -> JudgeScore:
    """Run LLM-as-judge to score evidence faithfulness and remediation quality."""
    settings = get_settings()
    messages = [
        SystemMessage(
            content=(
                "You are a strict security audit evaluator. Score faithfulness_score (1-5) "
                "and remediation_quality_score (1-5) for the findings against the captured evidence. "
                "If zero violations exist in the evidence, a grounded severity='info' compliance confirmation "
                "deserves 5/5."
            )
        ),
        HumanMessage(
            content=f"Evidence:\n{json.dumps(evidence, indent=2)}\n\nFindings:\n{json.dumps(findings, indent=2)}"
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


async def run_gold_eval(dataset_path: Path = Path("evals/gold_audit_cases.jsonl")) -> dict[str, Any]:
    """Run AuditFlow on all gold cases and report recall, false positives, guardrails, judge scores, and cost."""
    settings = get_settings()
    store = AuditMemoryStore(settings.sqlite_db_path, settings.database_url)
    store.init()

    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    results: list[dict[str, Any]] = []
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as cp:
        graph = build_audit_graph(checkpointer=cp, store=store)
        for case in cases:
            tid = f"eval_{case['id']}_{uuid.uuid4().hex[:6]}"
            out = await graph.ainvoke(
                {
                    "thread_id": tid,
                    "target_url": case["url"],
                    "raw_html_override": case["html"],
                    "headers_override": case["headers"],
                    "evidence": {},
                    "retrieved_controls": [],
                    "findings": [],
                    "guardrail_passed": False,
                    "guardrail_errors": [],
                    "retry_count": 0,
                    "hitl_decision": None,
                    "hitl_feedback": None,
                    "report_path": None,
                    "traces": [],
                    "status": "new",
                },
                config={"configurable": {"thread_id": tid}},
            )
            findings = out.get("findings", [])
            violated_ids = [f["control_id"] for f in findings if f.get("severity") != "info"]
            expected = case["expected_controls"]
            recall = compute_control_recall(violated_ids, expected)
            false_positives = len([cid for cid in set(violated_ids) if cid not in set(expected)])

            judge = await judge_audit_output(out.get("evidence", {}), findings)
            trace = store.get_thread_trace_summary(tid)
            results.append(
                {
                    "id": case["id"],
                    "control_recall": recall,
                    "false_positives": false_positives,
                    "guardrail_passed": out.get("guardrail_passed", False),
                    "judge_faithfulness": judge.faithfulness_score,
                    "judge_remediation": judge.remediation_quality_score,
                    "cost_usd": trace.get("total_cost_usd", 0.0),
                    "latency_ms": trace.get("total_latency_ms", 0),
                }
            )

    n = len(results)
    summary = {
        "total_cases": n,
        "mean_control_recall": round(sum(r["control_recall"] for r in results) / n, 3),
        "total_false_positives": sum(r["false_positives"] for r in results),
        "guardrail_pass_rate": round(sum(1 for r in results if r["guardrail_passed"]) / n, 3),
        "mean_faithfulness": round(sum(r["judge_faithfulness"] for r in results) / n, 2),
        "mean_remediation": round(sum(r["judge_remediation"] for r in results) / n, 2),
        "total_cost_usd": round(sum(r["cost_usd"] for r in results), 6),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 1),
    }
    output = {"summary": summary, "cases": results}
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    asyncio.run(run_gold_eval())
