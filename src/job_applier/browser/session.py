"""Playwright form pre-filler with strict login/CAPTCHA stop gates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass
class PrefillOutcome:
    """Result of attempting to pre-fill an application form."""

    status: Literal["ready_for_review", "blocked_login", "blocked_captcha", "error"]
    filled_fields: dict[str, str]
    screenshot_path: str | None
    note: str = ""


_LOGIN_INDICATORS = (
    "sign in",
    "log in",
    "login",
    "accounts.google.com",
    "linkedin.com/login",
    "authwall",
)

_CAPTCHA_SELECTORS = (
    "iframe[src*='recaptcha']",
    "iframe[src*='hcaptcha']",
    "iframe[src*='turnstile']",
    ".g-recaptcha",
    "#cf-challenge-running",
)


async def prefill_application_form(
    apply_url: str,
    answers: dict[str, str],
    pdf_path: Path,
    screenshot_path: Path,
    headless: bool = True,
) -> PrefillOutcome:
    """Open apply_url, detect login/CAPTCHA, pre-fill fields, attach PDF, and screenshot without submitting."""
    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright
    except ImportError:
        return PrefillOutcome(
            status="error",
            filled_fields={},
            screenshot_path=None,
            note="Playwright is not installed. Run `uv sync --extra browser && playwright install chromium`.",
        )

    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    filled: dict[str, str] = {}

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        context = await browser.new_context(viewport={"width": 1280, "height": 900})
        page = await context.new_page()
        try:
            await page.goto(apply_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(1500)

            current_url = page.url.lower()
            body_text = (await page.inner_text("body")).lower()

            # Stop cleanly on CAPTCHA/anti-bot gates (never bypass)
            for sel in _CAPTCHA_SELECTORS:
                if await page.locator(sel).count() > 0:
                    await page.screenshot(path=str(screenshot_path), full_page=True)
                    return PrefillOutcome(
                        status="blocked_captcha",
                        filled_fields={},
                        screenshot_path=str(screenshot_path),
                        note="CAPTCHA detected; paused for manual completion.",
                    )

            # Stop cleanly on login walls
            has_password = await page.locator("input[type='password']").count() > 0
            if has_password or any(ind in current_url for ind in _LOGIN_INDICATORS):
                await page.screenshot(path=str(screenshot_path), full_page=True)
                return PrefillOutcome(
                    status="blocked_login",
                    filled_fields={},
                    screenshot_path=str(screenshot_path),
                    note=f"Login required at {page.url}; paused for manual sign-in.",
                )

            # Attach resume PDF if a file input exists
            file_inputs = page.locator("input[type='file']")
            if await file_inputs.count() > 0 and pdf_path.exists():
                await file_inputs.first.set_input_files(str(pdf_path))
                filled["resume_attachment"] = pdf_path.name

            # Match and fill text inputs & textareas by label, placeholder, or name
            for key, value in answers.items():
                if not value:
                    continue
                norm_key = key.lower().replace("_", " ")
                for selector in (
                    f"input[name*='{key}' i]",
                    f"input[placeholder*='{norm_key}' i]",
                    f"textarea[name*='{key}' i]",
                    f"textarea[placeholder*='{norm_key}' i]",
                ):
                    loc = page.locator(selector)
                    if await loc.count() > 0:
                        await loc.first.fill(value)
                        filled[key] = value
                        break

            await page.screenshot(path=str(screenshot_path), full_page=True)
            status_note = (
                "Pre-filled and awaiting 1-click HITL approval (Submit NOT clicked)."
                if not any(ind in body_text for ind in ("captcha",))
                else "Check screenshot before submitting."
            )
            return PrefillOutcome(
                status="ready_for_review",
                filled_fields=filled,
                screenshot_path=str(screenshot_path),
                note=status_note,
            )
        except (PlaywrightError, TimeoutError, OSError) as exc:
            return PrefillOutcome(
                status="error",
                filled_fields=filled,
                screenshot_path=str(screenshot_path) if screenshot_path.exists() else None,
                note=f"Playwright error: {exc}",
            )
        finally:
            await browser.close()
