"""Unit tests for AuditFlow memory store, evidence collector, guardrails, and eval metrics."""

from pathlib import Path

from auditflow.collector.browser_audit import parse_html_evidence
from auditflow.graph.guardrails import verify_evidence_guardrail
from auditflow.memory.store import DEFAULT_POLICY_CONTROLS, AuditMemoryStore
from evals.run_evals import compute_control_recall


def test_memory_store_and_tracer(tmp_path: Path) -> None:
    store = AuditMemoryStore(tmp_path / "audit.db")
    store.init()
    hits = store.search_controls("security headers content-security-policy")
    assert len(hits) >= 1
    assert any(h["control_id"] == "OWASP-A05-HEADERS" for h in hits)

    store.record_node_trace("t1", "thread_1", "collect_evidence", "gemini-2.5-flash", 500, 100, 0.0001, 42)
    summary = store.get_thread_trace_summary("thread_1")
    assert summary["node_calls"] == 1
    assert summary["total_input_tokens"] == 500


def test_html_evidence_and_zero_hallucination_guardrail() -> None:
    html = "<title>Demo</title><form action='/login'><input name='u'/></form><img src='a.png'/>"
    ev = parse_html_evidence("http://demo.local", html, headers={}).to_dict()
    assert ev["security_headers"]["content-security-policy"] == "MISSING"
    assert ev["images_missing_alt"] == 1

    valid_ids = {c["control_id"] for c in DEFAULT_POLICY_CONTROLS}
    ok_findings = [
        {
            "control_id": "OWASP-A05-HEADERS",
            "severity": "high",
            "title": "Missing CSP",
            "evidence_quote": "content-security-policy: MISSING",
            "remediation": "Add CSP header",
        }
    ]
    assert verify_evidence_guardrail(ok_findings, ev, valid_ids) == []

    bad_findings = [
        {
            "control_id": "FAKE-CTRL-999",
            "severity": "high",
            "title": "Invented",
            "evidence_quote": "xyzzy_nonexistent_token_12345",
            "remediation": "None",
        }
    ]
    errs = verify_evidence_guardrail(bad_findings, ev, valid_ids)
    assert len(errs) == 2


def test_eval_control_recall() -> None:
    assert compute_control_recall(["OWASP-A05-HEADERS", "GDPR-01-PRIVACY"], ["OWASP-A05-HEADERS", "GDPR-01-PRIVACY"]) == 1.0
    assert compute_control_recall(["OWASP-A05-HEADERS"], ["OWASP-A05-HEADERS", "GDPR-01-PRIVACY"]) == 0.5
