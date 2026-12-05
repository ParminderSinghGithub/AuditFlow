"""Unit tests for SQLite DB, FTS5 schema, and node tracer."""

import asyncio
from pathlib import Path

import pytest

from job_applier.memory.db import Database, compute_job_hash
from job_applier.memory.qa_store import QAMemoryStore
from job_applier.observability.tracer import estimate_cost_usd, trace_node


def test_db_and_tracer(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(tmp_path / "test.db")
        await db.init()

        job = {
            "job_id": "job_1",
            "source": "manual",
            "company": "Acme AI",
            "title": "AI Engineer",
            "raw_url": "https://acme.ai/jobs/1",
            "apply_url": "https://acme.ai/jobs/1",
            "routing_type": "official_ats",
            "jd_text": "Build LangGraph agents.",
        }
        await db.upsert_job(job)

        async with trace_node("tailor_resume", "thread_1", db=db) as span:
            span.model = "gemini-2.5-flash"
            span.input_tokens = 1000
            span.output_tokens = 200

        summary = await db.get_thread_trace_summary("thread_1")
        assert summary["node_calls"] == 1
        assert summary["total_input_tokens"] == 1000
        assert summary["total_output_tokens"] == 200
        assert summary["total_cost_usd"] == pytest.approx(
            estimate_cost_usd("gemini-2.5-flash", 1000, 200)
        )
        assert compute_job_hash("Acme AI ", " ai engineer", "https://acme.ai/jobs/1") == compute_job_hash(
            "acme ai", "AI Engineer", "https://acme.ai/jobs/1"
        )

    asyncio.run(_run())


def test_qa_memory_fts_search(tmp_path: Path) -> None:
    db = Database(tmp_path / "qa.db")
    asyncio.run(db.init())
    store = QAMemoryStore(db)
    store.add_qa(
        "What is your graduation year and degree?",
        "B.Tech in Computer Science & Engineering, RGIPT, Class of 2026.",
        category="education",
    )
    store.add_qa(
        "Are you authorized to work in India?",
        "Yes, Indian citizen requiring no sponsorship.",
        category="work_auth",
    )
    hits = store.search("graduation degree RGIPT")
    assert len(hits) == 1
    assert "RGIPT" in hits[0]["answer_text"]
