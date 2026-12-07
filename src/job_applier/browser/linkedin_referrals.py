"""Playwright LinkedIn Company People finder with persistent profile (for ContactOut extension)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from job_applier.outreach.referral_finder import (
    CompanySize,
    ReferralCandidate,
    target_contact_quota,
)


@dataclass
class LinkedInDiscoveryOutcome:
    """Result of scanning a company's LinkedIn People tab."""

    status: Literal["ok", "blocked_login", "blocked_captcha", "error"]
    candidates: list[ReferralCandidate]
    note: str = ""


async def find_company_people_on_linkedin(
    company_name: str,
    company_slug: str,
    company_size: CompanySize = "midsize",
    user_data_dir: Path = Path("./data/browser_profile"),
    headless: bool = False,
) -> LinkedInDiscoveryOutcome:
    """Open LinkedIn company People tab in a persistent browser profile, prioritizing RGIPT alumni.

    Uses a persistent user_data_dir so the user's logged-in LinkedIn session and ContactOut
    browser extension remain available. Stops cleanly on login walls or CAPTCHAs.
    """
    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright
    except ImportError:
        return LinkedInDiscoveryOutcome(
            status="error",
            candidates=[],
            note="Playwright not installed. Run `uv sync --extra browser && playwright install chromium`.",
        )

    quota = target_contact_quota(company_size)
    user_data_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[ReferralCandidate] = []
    seen_urls: set[str] = set()

    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            headless=headless,
            viewport={"width": 1280, "height": 900},
        )
        page = context.pages[0] if context.pages else await context.new_page()
        try:
            for query, is_alumni_pass in (("RGIPT", True), ("Engineering", False)):
                if len(candidates) >= quota:
                    break
                url = f"https://www.linkedin.com/company/{company_slug}/people/?keywords={query}"
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await page.wait_for_timeout(2000)

                cur = page.url.lower()
                if "linkedin.com/login" in cur or "authwall" in cur or await page.locator("input[type='password']").count() > 0:
                    return LinkedInDiscoveryOutcome(
                        status="blocked_login",
                        candidates=candidates,
                        note="LinkedIn login required. Sign in once in the persistent browser profile and retry.",
                    )
                if await page.locator("iframe[src*='captcha'], #captcha-internal").count() > 0:
                    return LinkedInDiscoveryOutcome(
                        status="blocked_captcha",
                        candidates=candidates,
                        note="LinkedIn security check/CAPTCHA detected; paused for manual completion.",
                    )

                cards = page.locator("li.org-people-profile-card__profile-card-spacing")
                count = min(await cards.count(), quota * 2)
                for idx in range(count):
                    if len(candidates) >= quota:
                        break
                    card = cards.nth(idx)
                    link_loc = card.locator("a[href*='/in/']").first
                    if await link_loc.count() == 0:
                        continue
                    href = (await link_loc.get_attribute("href") or "").split("?")[0]
                    if not href or href in seen_urls:
                        continue
                    seen_urls.add(href)
                    text_lines = [
                        line.strip()
                        for line in (await card.inner_text()).splitlines()
                        if line.strip()
                    ]
                    name = text_lines[0] if text_lines else "Unknown"
                    role = text_lines[1] if len(text_lines) > 1 else "Engineer"

                    # If ContactOut extension injected an email on the page, capture it
                    email_match = re.search(
                        r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
                        await card.inner_text(),
                    )
                    candidates.append(
                        ReferralCandidate(
                            full_name=name,
                            role=role,
                            company=company_name,
                            linkedin_url=href if href.startswith("http") else f"https://www.linkedin.com{href}",
                            is_rgipt_alumni=is_alumni_pass,
                            email=email_match.group(0) if email_match else None,
                            lookup_source="contactout_extension" if email_match else "linkedin_people",
                        )
                    )
            return LinkedInDiscoveryOutcome(
                status="ok",
                candidates=candidates,
                note=f"Found {len(candidates)} referral target(s) for {company_name}.",
            )
        except (PlaywrightError, TimeoutError, OSError) as exc:
            return LinkedInDiscoveryOutcome(
                status="error",
                candidates=candidates,
                note=f"LinkedIn browser error: {exc}",
            )
        finally:
            await context.close()
