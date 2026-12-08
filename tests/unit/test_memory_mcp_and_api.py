"""Unit and integration tests for AuditMemoryStore, tracer, FastMCP tools, and FastAPI endpoints."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from auditflow.api import app as api_module
from auditflow.config.settings import redact_secrets
from auditflow.mcp.server import fetch_security_headers, search_policy_memory
from auditflow.memory.store import AuditMemoryStore
from auditflow.observability.tracer import estimate_cost_usd, extract_token_usage, trace_node
from evals.run_evals import compute_control_recall


def test_memory_store_seeds_and_searches_controls(tmp_path: Path) -> None:
    store = AuditMemoryStore(tmp_path / "audit.db")
    store.init()
    hits = store.search_controls("security headers content-security-policy")
    assert any(h["control_id"] == "OWASP-A05-HEADERS" for h in hits)

    privacy_hits = store.search_controls("GDPR privacy consent")
    assert any(h["control_id"] == "GDPR-01-PRIVACY" for h in privacy_hits)

    fallback_hits = store.search_controls("", limit=3)
    assert len(fallback_hits) == 3


def test_memory_store_upsert_audit_and_traces(tmp_path: Path) -> None:
    store = AuditMemoryStore(tmp_path / "audit.db")
    store.init()
    store.upsert_audit(
        thread_id="t1",
        target_url="https://example.com",
        status="awaiting_signoff",
        findings=[{"control_id": "OWASP-A05-HEADERS"}],
        guardrail_passed=True,
    )
    store.upsert_audit(
        thread_id="t1",
        target_url="https://example.com",
        status="approved",
        guardrail_passed=True,
        hitl_decision="approved",
        report_md="# Report",
    )
    rows = store.list_audits()
    assert len(rows) == 1
    assert rows[0]["status"] == "approved"
    assert rows[0]["report_md"] == "# Report"

    store.record_node_trace("tr1", "t1", "analyze_findings", "gemini-2.5-flash", 1000, 200, 0.00027, 50)
    summary = store.get_thread_trace_summary("t1")
    assert summary["node_calls"] == 1
    assert summary["total_input_tokens"] == 1000
    assert summary["total_output_tokens"] == 200


@pytest.mark.parametrize(
    ("model", "in_tok", "out_tok", "expected"),
    [
        (None, 1000, 500, 0.0),
        ("gemini-2.5-flash", 1_000_000, 0, 0.15),
        ("gemini-2.5-flash", 0, 1_000_000, 0.60),
        ("unknown-model", 1_000_000, 1_000_000, 2.00),
    ],
)
def test_estimate_cost_usd(model: str | None, in_tok: int, out_tok: int, expected: float) -> None:
    assert estimate_cost_usd(model, in_tok, out_tok) == pytest.approx(expected)


def test_extract_token_usage_and_trace_node_error(tmp_path: Path) -> None:
    assert extract_token_usage(SimpleNamespace(usage_metadata={"input_tokens": 12, "output_tokens": 8})) == (12, 8)
    assert extract_token_usage(object()) == (0, 0)

    store = AuditMemoryStore(tmp_path / "trace.db")
    store.init()

    async def _boom() -> None:
        with pytest.raises(RuntimeError):
            async with trace_node("bad_node", "t_err", store=store):
                raise RuntimeError("boom")

    asyncio.run(_boom())
    with store._sqlite() as conn:
        row = conn.execute("SELECT status FROM node_traces WHERE thread_id='t_err'").fetchone()
        assert row["status"] == "error"


def test_redact_secrets_masks_bearer_token() -> None:
    assert redact_secrets("Authorization: Bearer abcdef123456") == "Authorization: Bearer ***"


def test_mcp_search_policy_memory_tool(tmp_path: Path) -> None:
    with patch("auditflow.mcp.server.get_settings") as mock_s:
        mock_s.return_value.sqlite_db_path = tmp_path / "mcp.db"
        mock_s.return_value.database_url = ""
        raw = search_policy_memory("cookie secure httponly", limit=3)
        parsed = json.loads(raw)
        assert any(item["control_id"] == "OWASP-A02-COOKIES" for item in parsed)


def test_mcp_fetch_security_headers_tool() -> None:
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"Content-Security-Policy": "default-src 'self'", "X-Frame-Options": "DENY"},
        )
    )
    orig_client = httpx.AsyncClient

    def _patched_client(*args, **kwargs):
        return orig_client(*args, transport=transport, **kwargs)

    with patch("auditflow.mcp.server.httpx.AsyncClient", side_effect=_patched_client):
        raw = asyncio.run(fetch_security_headers("https://example.com"))
        data = json.loads(raw)
        assert data["status_code"] == 200
        assert data["headers"]["content-security-policy"] == "default-src 'self'"
        assert data["headers"]["strict-transport-security"] == "MISSING"


def test_fastapi_endpoints_and_stateless_report_fallback(tmp_path: Path) -> None:
    with patch("auditflow.api.app.get_settings") as mock_s:
        mock_s.return_value.sqlite_db_path = tmp_path / "api.db"
        mock_s.return_value.checkpoint_db_path = tmp_path / "api_cp.db"
        mock_s.return_value.database_url = ""
        mock_s.return_value.data_dir = tmp_path

        with TestClient(api_module.app) as client:
            assert client.get("/health").json() == {"status": "ok"}
            assert client.get("/").status_code == 200
            assert client.get("/audits").json() == []
            assert client.get("/audits/missing_id/report").status_code == 404

            # Seed an audit with report_md only (no disk file) to verify stateless fallback
            assert api_module._store is not None
            api_module._store.upsert_audit(
                thread_id="t_stateless",
                target_url="https://example.com",
                status="approved",
                guardrail_passed=True,
                report_path=str(tmp_path / "deleted.md"),
                report_md="# Stateless Report\nVerified.",
            )
            rep = client.get("/audits/t_stateless/report")
            assert rep.status_code == 200
            assert "Stateless Report" in rep.text
            assert client.post("/audits/start", json={}).status_code == 422


@pytest.mark.parametrize(
    ("pred", "exp", "expected_recall"),
    [
        (["A", "B"], ["A", "B"], 1.0),
        (["A"], ["A", "B"], 0.5),
        ([], ["A", "B"], 0.0),
        ([], [], 1.0),
        (["A"], [], 0.0),
    ],
)
def test_eval_control_recall_cases(pred: list[str], exp: list[str], expected_recall: float) -> None:
    assert compute_control_recall(pred, exp) == expected_recall
