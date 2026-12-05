"""Official career site router: resolves postings to official ATS unless form/email is explicit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

RoutingType = Literal["official_ats", "google_form", "custom_form", "direct_email"]

_GOOGLE_FORM_RE = re.compile(
    r"https?://(?:docs\.google\.com/forms|forms\.gle)/[^\s\"'<>]+", re.IGNORECASE
)
_CUSTOM_FORM_RE = re.compile(
    r"https?://(?:[a-z0-9\-]+\.)?(?:typeform\.com|tally\.so|airtable\.com/app[^\s/]+/shr|notion\.site)[^\s\"'<>]*",
    re.IGNORECASE,
)
_OFFICIAL_ATS_RE = re.compile(
    r"https?://(?:boards\.greenhouse\.io|job-boards\.greenhouse\.io|jobs\.lever\.co|jobs\.ashbyhq\.com|[^\s/]+\.myworkdayjobs\.com|careers\.[^\s/]+)[^\s\"'<>]*",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"(?:mailto:)?([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})")

_OFFICIAL_ATS_HOSTS = (
    "greenhouse.io",
    "lever.co",
    "ashbyhq.com",
    "myworkdayjobs.com",
    "smartrecruiters.com",
    "icims.com",
    "workable.com",
)


@dataclass(frozen=True)
class RoutedTarget:
    """Resolved application destination and routing classification."""

    apply_url: str
    routing_type: RoutingType
    reason: str


def route_application_target(raw_url: str, jd_text: str = "") -> RoutedTarget:
    """Route to official career site unless posting explicitly specifies a Google Form, custom form, or email."""
    combined = f"{raw_url}\n{jd_text}"

    # 1. Explicit Google Form
    if m := _GOOGLE_FORM_RE.search(combined):
        return RoutedTarget(
            apply_url=m.group(0),
            routing_type="google_form",
            reason="Posting explicitly specifies a Google Form.",
        )

    # 2. Explicit custom form (Typeform, Tally, Airtable, Notion form)
    if m := _CUSTOM_FORM_RE.search(combined):
        return RoutedTarget(
            apply_url=m.group(0),
            routing_type="custom_form",
            reason="Posting explicitly specifies a custom application form.",
        )

    # 3. Direct application email (when explicitly asked to email resume, and no ATS link is present)
    ats_match = _OFFICIAL_ATS_RE.search(combined)
    if ats_match:
        return RoutedTarget(
            apply_url=ats_match.group(0),
            routing_type="official_ats",
            reason="Resolved to official company ATS/career portal.",
        )

    if (
        "mailto:" in combined.lower()
        or re.search(r"(?:send|email|mail)\s+(?:your\s+)?(?:resume|cv)\s+to", jd_text, re.IGNORECASE)
    ) and (m := _EMAIL_RE.search(combined)):
        return RoutedTarget(
            apply_url=f"mailto:{m.group(1)}",
            routing_type="direct_email",
            reason="Posting explicitly requests direct email application.",
        )

    # 4. If raw_url itself is an official ATS or company career domain
    host = urlparse(raw_url).netloc.lower()
    if any(ats in host for ats in _OFFICIAL_ATS_HOSTS) or host.startswith("careers."):
        return RoutedTarget(
            apply_url=raw_url,
            routing_type="official_ats",
            reason="Source URL is already an official ATS/career portal.",
        )

    # Default: flag as official_ats with raw_url (caller/browser can follow "Apply on company site")
    return RoutedTarget(
        apply_url=raw_url,
        routing_type="official_ats",
        reason="Defaulting to official company career site routing.",
    )
