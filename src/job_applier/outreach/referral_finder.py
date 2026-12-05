"""Referral contact prioritization, ContactOut lookup, and rate-limit enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import httpx

from job_applier.config.settings import get_secret, get_settings
from job_applier.memory.db import Database

CompanySize = Literal["startup", "midsize", "enterprise"]


@dataclass(frozen=True)
class ReferralCandidate:
    """A potential referral contact at a target company."""

    full_name: str
    role: str
    company: str
    linkedin_url: str
    is_rgipt_alumni: bool = False
    email: str | None = None
    lookup_source: str = "manual"


def target_contact_quota(company_size: CompanySize) -> int:
    """Scale number of referral targets to company size."""
    return {"startup": 2, "midsize": 4, "enterprise": 6}[company_size]


def prioritize_referral_candidates(
    candidates: list[ReferralCandidate],
    company_size: CompanySize = "midsize",
) -> list[ReferralCandidate]:
    """Rank RGIPT alumni first, then AI/ML/Engineering/Hiring leads, capped by company size."""
    quota = target_contact_quota(company_size)

    def _score(c: ReferralCandidate) -> tuple[int, int]:
        alumni_score = 0 if c.is_rgipt_alumni else 1
        role_lower = c.role.lower()
        is_relevant_lead = any(
            kw in role_lower
            for kw in ("ai", "ml", "engineering manager", "staff", "principal", "tech lead", "recruiter", "talent")
        )
        role_score = 0 if is_relevant_lead else 1
        return (alumni_score, role_score)

    ranked = sorted(candidates, key=_score)
    return ranked[:quota]


async def lookup_contact_via_contactout(linkedin_url: str) -> str | None:
    """Look up verified email via user-authorized ContactOut API (returns None if unconfigured)."""
    api_key = get_secret("CONTACTOUT_API_KEY")
    if not api_key or not linkedin_url:
        return None

    headers = {"authorization": "basic", "token": api_key}
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(
            "https://api.contactout.com/v1/people/linkedin",
            params={"profile": linkedin_url},
            headers=headers,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
    emails = (data.get("profile") or {}).get("email") or []
    return emails[0] if emails else None


def remaining_daily_outreach_quota(db: Database) -> int:
    """Return how many outreach messages can still be queued/sent today."""
    limit = get_settings().daily_outreach_limit
    with db._connect() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM outreach_messages
            WHERE date(created_at) = date('now')
              AND status IN ('approved', 'sent', 'awaiting_approval')
            """
        ).fetchone()
        used = int(row["cnt"]) if row else 0
    return max(0, limit - used)
