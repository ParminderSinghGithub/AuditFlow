"""Playwright LinkedIn Jobs & Hiring Posts searcher using persistent browser profile."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from job_applier.discovery.sources import DiscoveredJob, is_relevant_role


async def fetch_linkedin_internships(
    keywords: str = "AI OR ML OR SDE OR Backend OR Full Stack Intern",
    location: str = "India",
    user_data_dir: Path = Path("./data/browser_profile"),
    limit: int = 15,
    headless: bool = True,
) -> tuple[Literal["ok", "blocked_login", "blocked_captcha", "error"], list[DiscoveredJob], str]:
    """Search LinkedIn Jobs for internships using a persistent logged-in browser profile.

    Stops cleanly if LinkedIn presents a login wall or CAPTCHA (never bypasses).
    """
    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright
    except ImportError:
        return "error", [], "Playwright not installed."

    user_data_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[DiscoveredJob] = []

    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            headless=headless,
            viewport={"width": 1280, "height": 900},
        )
        page = context.pages[0] if context.pages else await context.new_page()
        try:
            search_url = (
                f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(keywords)}"
                f"&location={quote_plus(location)}&f_E=1&f_TPR=r604800"
            )
            await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2000)

            cur = page.url.lower()
            if "linkedin.com/login" in cur or "authwall" in cur or await page.locator("input[type='password']").count() > 0:
                return (
                    "blocked_login",
                    [],
                    "LinkedIn login required. Run `.venv\\Scripts\\job-applier.exe linkedin-login` once.",
                )
            if await page.locator("iframe[src*='captcha'], #captcha-internal").count() > 0:
                return "blocked_captcha", [], "LinkedIn CAPTCHA detected; paused for manual completion."

            cards = page.locator("div.job-card-container, li.jobs-search-results__list-item")
            count = min(await cards.count(), limit * 2)
            for idx in range(count):
                if len(jobs) >= limit:
                    break
                card = cards.nth(idx)
                link = card.locator("a.job-card-list__title, a[href*='/jobs/view/']").first
                if await link.count() == 0:
                    continue
                title = (await link.inner_text()).strip()
                if not is_relevant_role(title, role_level="intern"):
                    continue
                href = (await link.get_attribute("href") or "").split("?")[0]
                full_url = href if href.startswith("http") else f"https://www.linkedin.com{href}"
                comp_loc = card.locator(".job-card-container__primary-description, .artdeco-entity-lockup__subtitle").first
                company = (await comp_loc.inner_text()).strip() if await comp_loc.count() > 0 else "LinkedIn Company"

                await link.click()
                await page.wait_for_timeout(800)
                desc_loc = page.locator(".jobs-description__content, #job-details").first
                jd_text = (await desc_loc.inner_text()).strip() if await desc_loc.count() > 0 else title

                jobs.append(
                    DiscoveredJob(
                        source="linkedin_job",
                        company=company,
                        title=title,
                        location=location,
                        raw_url=full_url,
                        jd_text=jd_text,
                    )
                )
            return "ok", jobs, f"Fetched {len(jobs)} LinkedIn internships."
        except (PlaywrightError, TimeoutError, OSError) as exc:
            return "error", jobs, f"LinkedIn search error: {exc}"
        finally:
            await context.close()
