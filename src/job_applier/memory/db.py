"""Async SQLite operational database and FTS5 Q&A memory store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    canonical_hash TEXT UNIQUE NOT NULL,
    source TEXT NOT NULL,
    company TEXT NOT NULL,
    title TEXT NOT NULL,
    raw_url TEXT NOT NULL,
    apply_url TEXT NOT NULL,
    routing_type TEXT NOT NULL,
    jd_text TEXT NOT NULL,
    company_brief_json TEXT,
    status TEXT NOT NULL DEFAULT 'new',
    discovered_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS applications (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    thread_id TEXT UNIQUE NOT NULL,
    selected_projects_json TEXT,
    skills_tex TEXT,
    pdf_path TEXT,
    guardrail_passed INTEGER NOT NULL DEFAULT 0,
    form_answers_json TEXT,
    hitl_decision TEXT,
    hitl_feedback TEXT,
    submitted_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS qa_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_text TEXT NOT NULL,
    question_category TEXT NOT NULL DEFAULT 'general',
    answer_text TEXT NOT NULL,
    source_application_id TEXT REFERENCES applications(id) ON DELETE SET NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS qa_memory_fts USING fts5(
    question_text,
    question_category,
    answer_text,
    content='qa_memory',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS qa_memory_ai AFTER INSERT ON qa_memory BEGIN
    INSERT INTO qa_memory_fts(rowid, question_text, question_category, answer_text)
    VALUES (new.id, new.question_text, new.question_category, new.answer_text);
END;

CREATE TRIGGER IF NOT EXISTS qa_memory_ad AFTER DELETE ON qa_memory BEGIN
    INSERT INTO qa_memory_fts(qa_memory_fts, rowid, question_text, question_category, answer_text)
    VALUES ('delete', old.id, old.question_text, old.question_category, old.answer_text);
END;

CREATE TABLE IF NOT EXISTS contacts (
    id TEXT PRIMARY KEY,
    company TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL,
    is_rgipt_alumni INTEGER NOT NULL DEFAULT 0,
    linkedin_url TEXT UNIQUE,
    email TEXT,
    lookup_source TEXT,
    discovered_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS outreach_messages (
    id TEXT PRIMARY KEY,
    contact_id TEXT NOT NULL REFERENCES contacts(id) ON DELETE CASCADE,
    job_id TEXT REFERENCES jobs(id) ON DELETE SET NULL,
    channel TEXT NOT NULL,
    subject TEXT,
    body TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    sent_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS node_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    node_name TEXT NOT NULL,
    model TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def compute_job_hash(company: str, title: str, apply_url: str) -> str:
    """Create a deterministic deduplication hash for a job posting."""
    normalized = f"{company.strip().lower()}|{title.strip().lower()}|{apply_url.strip().lower()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


class Database:
    """Async SQLite repository for jobs, applications, Q&A memory, and traces."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_sync(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA_SQL)

    async def init(self) -> None:
        """Initialize all tables and FTS5 triggers."""
        self._init_sync()

    def _upsert_job_sync(self, job: dict[str, Any]) -> str:
        canonical_hash = compute_job_hash(job["company"], job["title"], job["apply_url"])
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO jobs (id, canonical_hash, source, company, title, raw_url, apply_url, routing_type, jd_text, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_hash) DO UPDATE SET
                    jd_text = excluded.jd_text,
                    apply_url = excluded.apply_url,
                    routing_type = excluded.routing_type
                """,
                (
                    job["job_id"],
                    canonical_hash,
                    job["source"],
                    job["company"],
                    job["title"],
                    job["raw_url"],
                    job["apply_url"],
                    job["routing_type"],
                    job["jd_text"],
                    job.get("status", "new"),
                ),
            )
            db.commit()
        return job["job_id"]

    async def upsert_job(self, job: dict[str, Any]) -> str:
        """Insert or update a job record; returns the job ID."""
        return self._upsert_job_sync(job)

    def _upsert_application_sync(
        self,
        app_id: str,
        job_id: str,
        thread_id: str,
        selected_projects: list[str] | None,
        skills_tex: str | None,
        pdf_path: str | None,
        guardrail_passed: bool,
        form_answers: dict[str, str] | None,
        hitl_decision: str | None,
        hitl_feedback: str | None,
    ) -> None:
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO applications (
                    id, job_id, thread_id, selected_projects_json, skills_tex,
                    pdf_path, guardrail_passed, form_answers_json, hitl_decision, hitl_feedback
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    selected_projects_json = COALESCE(excluded.selected_projects_json, applications.selected_projects_json),
                    skills_tex = COALESCE(excluded.skills_tex, applications.skills_tex),
                    pdf_path = COALESCE(excluded.pdf_path, applications.pdf_path),
                    guardrail_passed = excluded.guardrail_passed,
                    form_answers_json = COALESCE(excluded.form_answers_json, applications.form_answers_json),
                    hitl_decision = COALESCE(excluded.hitl_decision, applications.hitl_decision),
                    hitl_feedback = COALESCE(excluded.hitl_feedback, applications.hitl_feedback)
                """,
                (
                    app_id,
                    job_id,
                    thread_id,
                    json.dumps(selected_projects) if selected_projects is not None else None,
                    skills_tex,
                    pdf_path,
                    int(guardrail_passed),
                    json.dumps(form_answers) if form_answers is not None else None,
                    hitl_decision,
                    hitl_feedback,
                ),
            )
            db.commit()

    async def upsert_application(
        self,
        app_id: str,
        job_id: str,
        thread_id: str,
        selected_projects: list[str] | None = None,
        skills_tex: str | None = None,
        pdf_path: str | None = None,
        guardrail_passed: bool = False,
        form_answers: dict[str, str] | None = None,
        hitl_decision: str | None = None,
        hitl_feedback: str | None = None,
    ) -> None:
        """Create or update an application record linked to a LangGraph thread."""
        self._upsert_application_sync(
            app_id,
            job_id,
            thread_id,
            selected_projects,
            skills_tex,
            pdf_path,
            guardrail_passed,
            form_answers,
            hitl_decision,
            hitl_feedback,
        )

    def _record_node_trace_sync(
        self,
        trace_id: str,
        thread_id: str,
        node_name: str,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        latency_ms: int,
        status: str,
    ) -> None:
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO node_traces (
                    trace_id, thread_id, node_name, model,
                    input_tokens, output_tokens, cost_usd, latency_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    thread_id,
                    node_name,
                    model,
                    input_tokens,
                    output_tokens,
                    cost_usd,
                    latency_ms,
                    status,
                ),
            )
            db.commit()

    async def record_node_trace(
        self,
        trace_id: str,
        thread_id: str,
        node_name: str,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        latency_ms: int,
        status: str = "ok",
    ) -> None:
        """Persist per-node execution metrics."""
        self._record_node_trace_sync(
            trace_id,
            thread_id,
            node_name,
            model,
            input_tokens,
            output_tokens,
            cost_usd,
            latency_ms,
            status,
        )

    def _list_pending_applications_sync(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT a.*, j.company, j.title, j.apply_url, j.routing_type, j.status AS job_status
                FROM applications a
                JOIN jobs j ON a.job_id = j.id
                ORDER BY a.created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    async def list_pending_applications(self) -> list[dict[str, Any]]:
        """List applications awaiting HITL review or recently processed."""
        return self._list_pending_applications_sync()

    def _get_thread_trace_summary_sync(self, thread_id: str) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT
                    COUNT(*) AS node_calls,
                    COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(latency_ms), 0) AS total_latency_ms
                FROM node_traces
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            return dict(row) if row else {}

    async def get_thread_trace_summary(self, thread_id: str) -> dict[str, Any]:
        """Aggregate token usage, cost, and latency for a given LangGraph thread."""
        return self._get_thread_trace_summary_sync(thread_id)
