"""Persistent FTS5 Q&A memory store for grounded application answers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from job_applier.memory.db import Database


class QAMemoryStore:
    """Retrieves and stores grounded application Q&A pairs in SQLite FTS5."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def add_qa(
        self,
        question_text: str,
        answer_text: str,
        category: str = "general",
        source_application_id: str | None = None,
    ) -> None:
        """Insert a verified Q&A pair into qa_memory."""
        with self.db._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_memory (question_text, question_category, answer_text, source_application_id)
                VALUES (?, ?, ?, ?)
                """,
                (question_text.strip(), category.strip(), answer_text.strip(), source_application_id),
            )
            conn.commit()

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search past Q&A pairs using FTS5 BM25 ranking."""
        tokens = re.findall(r"[A-Za-z0-9]+", query)
        if not tokens:
            return []
        fts_query = " OR ".join(tokens[:8])
        with self.db._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.id, m.question_text, m.question_category, m.answer_text, m.updated_at
                FROM qa_memory_fts f
                JOIN qa_memory m ON m.id = f.rowid
                WHERE qa_memory_fts MATCH ?
                ORDER BY bm25(qa_memory_fts)
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def seed_from_json(self, profile_path: Path) -> int:
        """Seed qa_memory from a local master profile JSON file if not already seeded."""
        if not profile_path.exists():
            return 0
        data = json.loads(profile_path.read_text(encoding="utf-8"))
        entries = data.get("qa_pairs", [])
        inserted = 0
        with self.db._connect() as conn:
            existing = {
                row["question_text"].lower()
                for row in conn.execute("SELECT question_text FROM qa_memory").fetchall()
            }
            for item in entries:
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                cat = str(item.get("category", "general")).strip()
                if q and a and q.lower() not in existing:
                    conn.execute(
                        """
                        INSERT INTO qa_memory (question_text, question_category, answer_text)
                        VALUES (?, ?, ?)
                        """,
                        (q, cat, a),
                    )
                    inserted += 1
            conn.commit()
        return inserted
