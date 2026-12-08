"""AuditFlow persistent memory store supporting PostgreSQL+pgvector and SQLite+FTS5 fallback."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_POLICY_CONTROLS: list[dict[str, str]] = [
    {
        "control_id": "OWASP-A05-HEADERS",
        "framework": "OWASP Top 10",
        "title": "HTTP Security Headers",
        "description": (
            "Web applications must return Content-Security-Policy, Strict-Transport-Security, "
            "X-Content-Type-Options: nosniff, and X-Frame-Options or frame-ancestors."
        ),
    },
    {
        "control_id": "OWASP-A02-COOKIES",
        "framework": "OWASP Top 10",
        "title": "Cookie & Transport Security",
        "description": (
            "Session cookies must enforce Secure, HttpOnly, and SameSite attributes over HTTPS."
        ),
    },
    {
        "control_id": "OWASP-A01-FORMS",
        "framework": "OWASP Top 10",
        "title": "Form Action & Sensitive Input Hygiene",
        "description": (
            "Forms handling authentication or personal data must submit over HTTPS and avoid "
            "exposing sensitive tokens in URL query parameters."
        ),
    },
    {
        "control_id": "GDPR-01-PRIVACY",
        "framework": "GDPR / Privacy",
        "title": "Privacy Notice & Consent Transparency",
        "description": (
            "Public web properties collecting user inputs or analytics must link a clear privacy "
            "policy and disclose data-processing practices."
        ),
    },
    {
        "control_id": "A11Y-01-SEMANTICS",
        "framework": "WCAG 2.1",
        "title": "Accessible Form Labels & Image Alt Text",
        "description": (
            "Interactive form inputs should have accessible labels/placeholders and images should "
            "provide descriptive alt attributes."
        ),
    },
]

_SQLITE_SCHEMA = """
PRAGMA busy_timeout=15000;
CREATE TABLE IF NOT EXISTS policy_controls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    control_id TEXT UNIQUE NOT NULL,
    framework TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS policy_controls_fts USING fts5(
    control_id, framework, title, description,
    content='policy_controls', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS pc_ai AFTER INSERT ON policy_controls BEGIN
    INSERT INTO policy_controls_fts(rowid, control_id, framework, title, description)
    VALUES (new.id, new.control_id, new.framework, new.title, new.description);
END;

CREATE TABLE IF NOT EXISTS audits (
    thread_id TEXT PRIMARY KEY,
    target_url TEXT NOT NULL,
    status TEXT NOT NULL,
    findings_json TEXT,
    guardrail_passed INTEGER NOT NULL DEFAULT 0,
    hitl_decision TEXT,
    hitl_feedback TEXT,
    report_path TEXT,
    report_md TEXT,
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

_PGVECTOR_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS policy_controls (
    id SERIAL PRIMARY KEY,
    control_id TEXT UNIQUE NOT NULL,
    framework TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    embedding vector(128) NOT NULL
);
CREATE TABLE IF NOT EXISTS audits (
    thread_id TEXT PRIMARY KEY,
    target_url TEXT NOT NULL,
    status TEXT NOT NULL,
    findings_json TEXT,
    guardrail_passed BOOLEAN NOT NULL DEFAULT FALSE,
    hitl_decision TEXT,
    hitl_feedback TEXT,
    report_path TEXT,
    report_md TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS node_traces (
    id SERIAL PRIMARY KEY,
    trace_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    node_name TEXT NOT NULL,
    model TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def _deterministic_embedding(text: str, dim: int = 128) -> list[float]:
    """Lightweight hashed bag-of-ngrams embedding for zero-dependency pgvector indexing."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for tok in tokens:
        idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm > 0 else vec


class AuditMemoryStore:
    """Unified audit & policy memory store (PostgreSQL+pgvector or SQLite+FTS5)."""

    def __init__(self, sqlite_path: Path, database_url: str = "") -> None:
        self.sqlite_path = sqlite_path
        self.database_url = database_url.strip()
        self.use_postgres = bool(self.database_url)

    @contextmanager
    def _sqlite(self) -> Iterator[sqlite3.Connection]:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.sqlite_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _pg(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def init(self) -> None:
        """Initialize schema and seed default compliance controls."""
        if self.use_postgres:
            with self._pg() as conn:
                with conn.cursor() as cur:
                    cur.execute(_PGVECTOR_SCHEMA)
                    for ctrl in DEFAULT_POLICY_CONTROLS:
                        emb = _deterministic_embedding(f"{ctrl['title']} {ctrl['description']}")
                        cur.execute(
                            """
                            INSERT INTO policy_controls (control_id, framework, title, description, embedding)
                            VALUES (%s, %s, %s, %s, %s)
                            ON CONFLICT (control_id) DO NOTHING
                            """,
                            (ctrl["control_id"], ctrl["framework"], ctrl["title"], ctrl["description"], emb),
                        )
                conn.commit()
            return

        with self._sqlite() as conn:
            conn.executescript(_SQLITE_SCHEMA)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(audits)").fetchall()}
            if "report_md" not in cols:
                conn.execute("ALTER TABLE audits ADD COLUMN report_md TEXT")
            for ctrl in DEFAULT_POLICY_CONTROLS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO policy_controls (control_id, framework, title, description)
                    VALUES (?, ?, ?, ?)
                    """,
                    (ctrl["control_id"], ctrl["framework"], ctrl["title"], ctrl["description"]),
                )

    def search_controls(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Retrieve relevant compliance controls via pgvector cosine distance or SQLite FTS5."""
        if self.use_postgres:
            q_emb = _deterministic_embedding(query)
            with self._pg() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                        SELECT control_id, framework, title, description
                        FROM policy_controls
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                    (q_emb, limit),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

        tokens = list(dict.fromkeys(re.findall(r"[A-Za-z0-9]+", query)))
        if not tokens:
            with self._sqlite() as conn:
                return [
                    dict(r)
                    for r in conn.execute(
                        "SELECT control_id, framework, title, description FROM policy_controls LIMIT ?",
                        (limit,),
                    ).fetchall()
                ]
        fts_query = " OR ".join(tokens[:20])
        with self._sqlite() as conn:
            rows = conn.execute(
                """
                SELECT p.control_id, p.framework, p.title, p.description
                FROM policy_controls_fts f
                JOIN policy_controls p ON p.id = f.rowid
                WHERE policy_controls_fts MATCH ?
                ORDER BY bm25(policy_controls_fts)
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            if rows:
                return [dict(r) for r in rows]
            return [
                dict(r)
                for r in conn.execute(
                    "SELECT control_id, framework, title, description FROM policy_controls LIMIT ?",
                    (limit,),
                ).fetchall()
            ]

    def upsert_audit(
        self,
        thread_id: str,
        target_url: str,
        status: str,
        findings: list[dict[str, Any]] | None = None,
        guardrail_passed: bool = False,
        hitl_decision: str | None = None,
        hitl_feedback: str | None = None,
        report_path: str | None = None,
        report_md: str | None = None,
    ) -> None:
        """Persist or update an audit run."""
        findings_str = json.dumps(findings) if findings is not None else None
        if self.use_postgres:
            with self._pg() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO audits (thread_id, target_url, status, findings_json, guardrail_passed, hitl_decision, hitl_feedback, report_path, report_md)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (thread_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        findings_json = COALESCE(EXCLUDED.findings_json, audits.findings_json),
                        guardrail_passed = EXCLUDED.guardrail_passed,
                        hitl_decision = COALESCE(EXCLUDED.hitl_decision, audits.hitl_decision),
                        hitl_feedback = COALESCE(EXCLUDED.hitl_feedback, audits.hitl_feedback),
                        report_path = COALESCE(EXCLUDED.report_path, audits.report_path),
                        report_md = COALESCE(EXCLUDED.report_md, audits.report_md)
                    """,
                    (thread_id, target_url, status, findings_str, guardrail_passed, hitl_decision, hitl_feedback, report_path, report_md),
                )
                conn.commit()
            return

        with self._sqlite() as conn:
            conn.execute(
                """
                INSERT INTO audits (thread_id, target_url, status, findings_json, guardrail_passed, hitl_decision, hitl_feedback, report_path, report_md)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    status = excluded.status,
                    findings_json = COALESCE(excluded.findings_json, audits.findings_json),
                    guardrail_passed = excluded.guardrail_passed,
                    hitl_decision = COALESCE(excluded.hitl_decision, audits.hitl_decision),
                    hitl_feedback = COALESCE(excluded.hitl_feedback, audits.hitl_feedback),
                    report_path = COALESCE(excluded.report_path, audits.report_path),
                    report_md = COALESCE(excluded.report_md, audits.report_md)
                """,
                (thread_id, target_url, status, findings_str, int(guardrail_passed), hitl_decision, hitl_feedback, report_path, report_md),
            )

    def list_audits(self) -> list[dict[str, Any]]:
        """List audit runs ordered by newest first."""
        if self.use_postgres:
            with self._pg() as conn, conn.cursor() as cur:
                cur.execute("SELECT * FROM audits ORDER BY created_at DESC")
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

        with self._sqlite() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM audits ORDER BY created_at DESC").fetchall()]

    def record_node_trace(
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
        """Persist per-node telemetry."""
        if self.use_postgres:
            with self._pg() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO node_traces (trace_id, thread_id, node_name, model, input_tokens, output_tokens, cost_usd, latency_ms, status)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (trace_id, thread_id, node_name, model, input_tokens, output_tokens, cost_usd, latency_ms, status),
                    )
                conn.commit()
            return

        with self._sqlite() as conn:
            conn.execute(
                """
                INSERT INTO node_traces (trace_id, thread_id, node_name, model, input_tokens, output_tokens, cost_usd, latency_ms, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (trace_id, thread_id, node_name, model, input_tokens, output_tokens, cost_usd, latency_ms, status),
            )

    def get_thread_trace_summary(self, thread_id: str) -> dict[str, Any]:
        """Aggregate token usage, cost, and latency for a thread."""
        if self.use_postgres:
            with self._pg() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS node_calls,
                           COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                           COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                           COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                           COALESCE(SUM(latency_ms), 0) AS total_latency_ms
                    FROM node_traces WHERE thread_id = %s
                    """,
                    (thread_id,),
                )
                cols = [d[0] for d in cur.description]
                row = cur.fetchone()
                return dict(zip(cols, row, strict=True)) if row else {}

        with self._sqlite() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS node_calls,
                       COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                       COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                       COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                       COALESCE(SUM(latency_ms), 0) AS total_latency_ms
                FROM node_traces WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            return dict(row) if row else {}
