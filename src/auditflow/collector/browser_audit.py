"""Collect live DOM, forms, cookies, privacy links, and HTTP security headers."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

SECURITY_HEADER_NAMES = (
    "content-security-policy",
    "strict-transport-security",
    "x-content-type-options",
    "x-frame-options",
    "referrer-policy",
    "permissions-policy",
)


@dataclass
class WebEvidence:
    """Grounded technical evidence captured from a target web page."""

    url: str
    final_url: str
    status_code: int
    security_headers: dict[str, str]
    cookies: list[dict[str, Any]]
    forms: list[dict[str, Any]]
    privacy_links: list[str]
    images_missing_alt: int
    page_title: str
    screenshot_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize evidence to a JSON-safe dict."""
        return asdict(self)


def parse_html_evidence(
    url: str,
    html: str,
    headers: dict[str, str] | None = None,
    status_code: int = 200,
) -> WebEvidence:
    """Deterministically extract forms, privacy links, and alt-text stats from HTML."""
    norm_headers = {k.lower(): v for k, v in (headers or {}).items()}
    sec_headers = {h: norm_headers.get(h, "MISSING") for h in SECURITY_HEADER_NAMES}

    title_m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    page_title = title_m.group(1).strip() if title_m else ""

    forms: list[dict[str, Any]] = []
    for fm in re.finditer(r"<form([^>]*)>(.*?)</form>", html, re.IGNORECASE | re.DOTALL):
        attrs, body = fm.group(1), fm.group(2)
        action_m = re.search(r'action=["\']([^"\']*)["\']', attrs, re.IGNORECASE)
        method_m = re.search(r'method=["\']([^"\']*)["\']', attrs, re.IGNORECASE)
        inputs = re.findall(r"<input[^>]+>", body, re.IGNORECASE)
        unlabeled = sum(
            1 for inp in inputs if "aria-label" not in inp.lower() and "placeholder" not in inp.lower()
        )
        forms.append(
            {
                "action": action_m.group(1) if action_m else "",
                "method": (method_m.group(1) if method_m else "GET").upper(),
                "input_count": len(inputs),
                "unlabeled_inputs": unlabeled,
            }
        )

    privacy_links = [
        href
        for href, label in re.findall(
            r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL
        )
        if any(kw in f"{href} {label}".lower() for kw in ("privacy", "terms", "cookie", "policy"))
    ]

    imgs = re.findall(r"<img[^>]*>", html, re.IGNORECASE)
    missing_alt = sum(1 for img in imgs if "alt=" not in img.lower() or 'alt=""' in img.lower())

    return WebEvidence(
        url=url,
        final_url=url,
        status_code=status_code,
        security_headers=sec_headers,
        cookies=[],
        forms=forms,
        privacy_links=privacy_links[:10],
        images_missing_alt=missing_alt,
        page_title=page_title,
    )


async def collect_web_evidence(
    url: str,
    screenshot_path: Path | None = None,
    raw_html_override: str | None = None,
    headers_override: dict[str, str] | None = None,
) -> WebEvidence:
    """Collect live evidence using Playwright + httpx (or offline HTML override for evals/tests)."""
    if raw_html_override is not None:
        return parse_html_evidence(url, raw_html_override, headers=headers_override)

    headers: dict[str, str] = {}
    status_code = 200
    final_url = url
    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        resp = await client.get(url)
        status_code = resp.status_code
        final_url = str(resp.url)
        headers = dict(resp.headers)
        html_fallback = resp.text

    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(viewport={"width": 1280, "height": 900})
            page = await context.new_page()
            try:
                await page.goto(final_url, wait_until="domcontentloaded", timeout=25000)
                await page.wait_for_timeout(1000)
                html = await page.content()
                cookies = [
                    {
                        "name": c.get("name", ""),
                        "secure": bool(c.get("secure")),
                        "httpOnly": bool(c.get("httpOnly")),
                        "sameSite": c.get("sameSite", ""),
                    }
                    for c in await context.cookies()
                ]
                shot_str: str | None = None
                if screenshot_path is not None:
                    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                    await page.screenshot(path=str(screenshot_path), full_page=True)
                    shot_str = str(screenshot_path)
                ev = parse_html_evidence(url, html, headers=headers, status_code=status_code)
                ev.final_url = final_url
                ev.cookies = cookies
                ev.screenshot_path = shot_str
                return ev
            finally:
                await browser.close()
    except (ImportError, PlaywrightError, TimeoutError, OSError):
        ev = parse_html_evidence(url, html_fallback, headers=headers, status_code=status_code)
        ev.final_url = final_url
        return ev
