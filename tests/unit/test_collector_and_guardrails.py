"""Unit tests for HTML/header evidence collection and zero-hallucination guardrails."""

from __future__ import annotations

import pytest

from auditflow.collector.browser_audit import SECURITY_HEADER_NAMES, parse_html_evidence
from auditflow.graph.guardrails import verify_evidence_guardrail
from auditflow.memory.store import DEFAULT_POLICY_CONTROLS

VALID_IDS = {c["control_id"] for c in DEFAULT_POLICY_CONTROLS}


@pytest.mark.parametrize(
    ("header_name", "header_val"),
    [
        ("Content-Security-Policy", "default-src 'self'"),
        ("Strict-Transport-Security", "max-age=31536000"),
        ("X-Content-Type-Options", "nosniff"),
        ("X-Frame-Options", "DENY"),
        ("Referrer-Policy", "no-referrer"),
        ("Permissions-Policy", "geolocation=()"),
    ],
)
def test_parse_html_evidence_normalizes_security_headers(header_name: str, header_val: str) -> None:
    ev = parse_html_evidence("https://example.com", "<html></html>", headers={header_name: header_val})
    assert ev.security_headers[header_name.lower()] == header_val
    for other in SECURITY_HEADER_NAMES:
        if other != header_name.lower():
            assert ev.security_headers[other] == "MISSING"


def test_parse_html_evidence_extracts_title_forms_and_unlabeled_inputs() -> None:
    html = """
    <html>
      <head><title>  Checkout Portal  </title></head>
      <body>
        <form action="/pay" method="post">
          <input name="card" />
          <input name="cvv" placeholder="CVV" />
          <input name="zip" aria-label="Postal Code" />
        </form>
        <form action="/search"></form>
      </body>
    </html>
    """
    ev = parse_html_evidence("https://shop.example.com", html)
    assert ev.page_title == "Checkout Portal"
    assert len(ev.forms) == 2
    assert ev.forms[0] == {"action": "/pay", "method": "POST", "input_count": 3, "unlabeled_inputs": 1}
    assert ev.forms[1] == {"action": "", "method": "GET", "input_count": 0, "unlabeled_inputs": 0} or ev.forms[1]["action"] == "/search"


@pytest.mark.parametrize(
    ("html", "expected_links"),
    [
        ('<a href="/privacy-policy">Privacy</a>', 1),
        ('<a href="/terms">Terms of Service</a><a href="/cookies">Cookie Notice</a>', 2),
        ('<a href="/about">About Us</a><a href="/pricing">Pricing</a>', 0),
    ],
)
def test_parse_html_evidence_privacy_link_detection(html: str, expected_links: int) -> None:
    ev = parse_html_evidence("https://example.com", html)
    assert len(ev.privacy_links) == expected_links


@pytest.mark.parametrize(
    ("html", "expected_missing"),
    [
        ('<img src="a.png"><img src="b.png" alt="">', 2),
        ('<img src="a.png" alt="Company Logo"><img src="b.png" alt="Icon">', 0),
        ('<img src="a.png" alt="Banner"><img src="b.png">', 1),
    ],
)
def test_parse_html_evidence_missing_alt_count(html: str, expected_missing: int) -> None:
    ev = parse_html_evidence("https://example.com", html)
    assert ev.images_missing_alt == expected_missing


def test_guardrail_rejects_empty_findings() -> None:
    ev = parse_html_evidence("https://example.com", "<html></html>").to_dict()
    errs = verify_evidence_guardrail([], ev, VALID_IDS)
    assert len(errs) == 1
    assert "At least 1" in errs[0]


def test_guardrail_rejects_unknown_control_id() -> None:
    ev = parse_html_evidence("https://example.com", "<html></html>").to_dict()
    findings = [
        {
            "control_id": "FAKE-CVE-9999",
            "severity": "high",
            "title": "Fake issue",
            "evidence_quote": "content-security-policy: MISSING",
            "remediation": "N/A",
        }
    ]
    errs = verify_evidence_guardrail(findings, ev, VALID_IDS)
    assert len(errs) == 1
    assert "unknown control_id" in errs[0]


def test_guardrail_rejects_short_or_missing_evidence_quote() -> None:
    ev = parse_html_evidence("https://example.com", "<html></html>").to_dict()
    findings = [
        {
            "control_id": "OWASP-A05-HEADERS",
            "severity": "high",
            "title": "Missing CSP",
            "evidence_quote": "no",
            "remediation": "Add CSP",
        }
    ]
    errs = verify_evidence_guardrail(findings, ev, VALID_IDS)
    assert len(errs) == 1
    assert "missing a concrete evidence_quote" in errs[0]


def test_guardrail_rejects_fabricated_evidence_quote() -> None:
    ev = parse_html_evidence("https://example.com", "<html></html>").to_dict()
    findings = [
        {
            "control_id": "OWASP-A05-HEADERS",
            "severity": "high",
            "title": "Invented leak",
            "evidence_quote": "x-fabricated-secret-token=hunter2_leaked",
            "remediation": "Remove header",
        }
    ]
    errs = verify_evidence_guardrail(findings, ev, VALID_IDS)
    assert len(errs) == 1
    assert "could not be grounded" in errs[0]


def test_guardrail_accepts_grounded_multi_control_findings() -> None:
    html = '<form action="/login" method="POST"><input name="u"></form><img src="x.png">'
    ev = parse_html_evidence("http://app.example.com", html, headers={}).to_dict()
    findings = [
        {
            "control_id": "OWASP-A05-HEADERS",
            "severity": "high",
            "title": "Missing security headers",
            "evidence_quote": "content-security-policy: MISSING",
            "remediation": "Add CSP",
        },
        {
            "control_id": "A11Y-01-SEMANTICS",
            "severity": "low",
            "title": "Missing image alt and unlabeled input",
            "evidence_quote": "images_missing_alt: 1, unlabeled_inputs: 1",
            "remediation": "Add alt and aria-label",
        },
    ]
    assert verify_evidence_guardrail(findings, ev, VALID_IDS) == []
