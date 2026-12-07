"""Unit tests for Phase 4 referral prioritization/rate-limits and Phase 5 eval metrics."""

import asyncio
from pathlib import Path

from evals.run_evals import compute_precision_at_3
from job_applier.memory.db import Database
from job_applier.outreach.email_drafts import save_eml_draft
from job_applier.outreach.referral_finder import (
    ReferralCandidate,
    prioritize_referral_candidates,
    remaining_daily_outreach_quota,
)


def test_rgipt_alumni_priority_and_company_size_scaling() -> None:
    candidates = [
        ReferralCandidate("Alice", "SDE-1", "Acme", "https://linkedin.com/in/a", is_rgipt_alumni=False),
        ReferralCandidate("Bob", "Staff AI Engineer", "Acme", "https://linkedin.com/in/b", is_rgipt_alumni=False),
        ReferralCandidate("Charlie", "Backend Engineer", "Acme", "https://linkedin.com/in/c", is_rgipt_alumni=True),
        ReferralCandidate("Divya", "ML Lead", "Acme", "https://linkedin.com/in/d", is_rgipt_alumni=True),
    ]
    # Startup quota = 2: both RGIPT alumni should come first, ML Lead before Backend Engineer
    top_startup = prioritize_referral_candidates(candidates, company_size="startup")
    assert [c.full_name for c in top_startup] == ["Divya", "Charlie"]

    # Midsize quota = 4: alumni first, then Staff AI Engineer, then SDE-1
    top_mid = prioritize_referral_candidates(candidates, company_size="midsize")
    assert [c.full_name for c in top_mid] == ["Divya", "Charlie", "Bob", "Alice"]


def test_daily_outreach_rate_limit(tmp_path: Path) -> None:
    db = Database(tmp_path / "outreach.db")
    asyncio.run(db.init())
    initial_quota = remaining_daily_outreach_quota(db)
    assert initial_quota > 0

    with db._connect() as conn:
        conn.execute(
            "INSERT INTO contacts (id, company, full_name, role) VALUES ('c1', 'Acme', 'Bob', 'ML')"
        )
        conn.execute(
            "INSERT INTO outreach_messages (id, contact_id, channel, body, status) VALUES ('m1', 'c1', 'email', 'hi', 'approved')"
        )
        conn.commit()

    assert remaining_daily_outreach_quota(db) == initial_quota - 1


def test_precision_at_3_metric() -> None:
    assert compute_precision_at_3(["a", "b", "c"], ["a", "c", "d"]) == 0.667
    assert compute_precision_at_3(["a", "b", "c"], ["a", "b", "c"]) == 1.0


def test_save_eml_draft_with_pdf_attachment(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"%PDF-1.4 dummy")
    eml_path = tmp_path / "draft.eml"
    save_eml_draft("hiring@acme.ai", "AI Intern Application", "Hello team", pdf, eml_path)
    raw = eml_path.read_text(encoding="utf-8")
    assert "X-Unsent: 1" in raw
    assert "To: hiring@acme.ai" in raw
    assert "resume.pdf" in raw
