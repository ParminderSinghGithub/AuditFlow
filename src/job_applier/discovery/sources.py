"""Official ATS board fetchers and anti-scam / quality filters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import httpx

TARGET_ROLE_KEYWORDS = (
    "ai",
    "ml",
    "machine learning",
    "applied ai",
    "llm",
    "genai",
    "sde",
    "software engineer",
    "software developer",
    "backend",
    "full stack",
    "full-stack",
    "fullstack",
)

SCAM_OR_LOW_SIGNAL_PATTERNS = (
    r"registration\s+fee",
    r"training\s+fee",
    r"security\s+deposit",
    r"pay\s+to\s+apply",
    r"unpaid\s+internship",
    r"ai\s+tutor",
    r"ai\s+trainer",
    r"data\s+annotation",
    r"prompt\s+evaluator",
    r"t\.me/",
    r"whatsapp\.com",
)

DEFAULT_DISCOVERY_BOARDS: list[dict[str, str]] = [
    {"provider": "interndoor", "slug": "interndoor", "company": "InternDoor"},
    {"provider": "greenhouse", "slug": "razorpay", "company": "Razorpay"},
    {"provider": "greenhouse", "slug": "groww", "company": "Groww"},
    {"provider": "greenhouse", "slug": "postman", "company": "Postman"},
    {"provider": "greenhouse", "slug": "browserstack", "company": "BrowserStack"},
    {"provider": "greenhouse", "slug": "anthropic", "company": "Anthropic"},
    {"provider": "greenhouse", "slug": "scaleai", "company": "Scale AI"},
    {"provider": "lever", "slug": "cred", "company": "CRED"},
    {"provider": "lever", "slug": "meesho", "company": "Meesho"},
    {"provider": "ashby", "slug": "perplexity", "company": "Perplexity"},
    {"provider": "ashby", "slug": "sarvam", "company": "Sarvam AI"},
]


@dataclass(frozen=True)
class DiscoveredJob:
    """Raw job candidate returned by a discovery source."""

    source: Literal["linkedin_job", "linkedin_post", "career_page", "job_board", "manual"]
    company: str
    title: str
    location: str
    raw_url: str
    jd_text: str


_INTERN_KEYWORDS = ("intern", "internship", "co-op", "coop", "trainee", "apprentice")


def is_relevant_role(title: str, role_level: str = "intern") -> bool:
    """Return True if the job title matches target roles and requested level (intern/fulltime/all)."""
    lower = title.lower()
    matches_domain = any(kw in lower for kw in TARGET_ROLE_KEYWORDS)
    if not matches_domain:
        return False
    if role_level == "intern":
        return any(kw in lower for kw in _INTERN_KEYWORDS)
    if role_level == "fulltime":
        return not any(kw in lower for kw in _INTERN_KEYWORDS)
    return True


def is_genuine_posting(
    title: str,
    jd_text: str,
    url: str,
    source: str = "",
) -> tuple[bool, str]:
    """Filter out scams, unpaid/fee traps, AI-tutor gigs, and unverified Internshala listings."""
    combined = f"{title}\n{jd_text}\n{url}".lower()
    if "internshala.com" in url.lower() or source.lower() == "internshala":
        return False, "Internshala excluded by default due to high scam/unverified listing rate."

    for pat in SCAM_OR_LOW_SIGNAL_PATTERNS:
        if re.search(pat, combined):
            return False, f"Matched scam/low-signal pattern: {pat}"

    return True, "ok"


async def fetch_greenhouse_jobs(
    board_token: str, company_name: str, role_level: str = "intern"
) -> list[DiscoveredJob]:
    """Fetch open roles from a company's public Greenhouse JSON API."""
    url = f"https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true"
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        data = resp.json()

    jobs: list[DiscoveredJob] = []
    for item in data.get("jobs", []):
        title = item.get("title", "")
        if not is_relevant_role(title, role_level=role_level):
            continue
        loc = (item.get("location") or {}).get("name", "")
        jd = re.sub(r"<[^>]+>", " ", item.get("content") or "")
        jobs.append(
            DiscoveredJob(
                source="career_page",
                company=company_name,
                title=title,
                location=loc,
                raw_url=item.get("absolute_url", ""),
                jd_text=jd.strip(),
            )
        )
    return jobs


async def fetch_lever_jobs(
    company_slug: str, company_name: str, role_level: str = "intern"
) -> list[DiscoveredJob]:
    """Fetch open roles from a company's public Lever JSON API."""
    url = f"https://api.lever.co/v0/postings/{company_slug}?mode=json"
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        items = resp.json()

    jobs: list[DiscoveredJob] = []
    for item in items:
        title = item.get("text", "")
        if not is_relevant_role(title, role_level=role_level):
            continue
        loc = (item.get("categories") or {}).get("location", "")
        jd = item.get("descriptionPlain", "") or ""
        jobs.append(
            DiscoveredJob(
                source="career_page",
                company=company_name,
                title=title,
                location=loc,
                raw_url=item.get("hostedUrl", ""),
                jd_text=jd.strip(),
            )
        )
    return jobs


async def fetch_ashby_jobs(
    board_name: str, company_name: str, role_level: str = "intern"
) -> list[DiscoveredJob]:
    """Fetch open roles from a company's public Ashby posting API."""
    url = f"https://api.ashbyhq.com/posting-api/job-board/{board_name}"
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        data = resp.json()

    jobs: list[DiscoveredJob] = []
    for item in data.get("jobs", []):
        title = item.get("title", "")
        if not is_relevant_role(title, role_level=role_level):
            continue
        loc = item.get("location", "")
        jd = item.get("descriptionPlain", "") or ""
        jobs.append(
            DiscoveredJob(
                source="career_page",
                company=company_name,
                title=title,
                location=loc,
                raw_url=item.get("jobUrl", ""),
                jd_text=jd.strip(),
            )
        )
    return jobs


async def fetch_interndoor_jobs(
    base_url: str = "https://www.interndoor.in", role_level: str = "intern"
) -> list[DiscoveredJob]:
    """Fetch curated job/internship listings from InternDoor for official-site routing."""
    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        try:
            resp = await client.get(base_url)
        except httpx.HTTPError:
            return []
        if resp.status_code != 200:
            return []
        html = resp.text

    # Extract anchor links that point to job/internship postings
    jobs: list[DiscoveredJob] = []
    seen_urls: set[str] = set()
    for href, label in re.findall(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL):
        title = re.sub(r"<[^>]+>", " ", label).strip()
        if not title or len(title) < 4 or not is_relevant_role(title, role_level=role_level):
            continue
        full_url = href if href.startswith("http") else f"{base_url.rstrip('/')}/{href.lstrip('/')}"
        if full_url in seen_urls:
            continue
        seen_urls.add(full_url)
        jobs.append(
            DiscoveredJob(
                source="job_board",
                company="InternDoor Listing",
                title=title,
                location="India / Remote",
                raw_url=full_url,
                jd_text=title,
            )
        )
    return jobs
