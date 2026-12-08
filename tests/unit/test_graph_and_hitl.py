"""Integration tests for LangGraph routing, cyclic guardrail retries, and HITL interrupt/resume."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from auditflow.graph.audit_graph import (
    _route_after_hitl,
    _route_after_verify,
    build_audit_graph,
)
from auditflow.graph.nodes import AuditAnalysisOutput, FindingModel
from auditflow.memory.store import AuditMemoryStore


@pytest.mark.parametrize(
    ("passed", "retry_count", "expected_next"),
    [
        (True, 0, "hitl_signoff_gate"),
        (False, 0, "analyze_findings"),
        (False, 1, "analyze_findings"),
        (False, 2, "hitl_signoff_gate"),
        (False, 3, "hitl_signoff_gate"),
    ],
)
def test_route_after_verify_respects_max_retries(
    passed: bool, retry_count: int, expected_next: str
) -> None:
    state = {"guardrail_passed": passed, "retry_count": retry_count}
    assert _route_after_verify(state) == expected_next  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("decision", "expected_next"),
    [
        ("approved", "generate_report"),
        ("rejected", "generate_report"),
        ("re_audit", "analyze_findings"),
        (None, "generate_report"),
    ],
)
def test_route_after_hitl(decision: str | None, expected_next: str) -> None:
    state = {"hitl_decision": decision}
    assert _route_after_hitl(state) == expected_next  # type: ignore[arg-type]


class _FakeStructuredLLM:
    """Deterministic fake structured LLM returning queued AuditAnalysisOutput responses."""

    def __init__(self, outputs: list[AuditAnalysisOutput]) -> None:
        self._outputs = list(outputs)
        self.calls = 0

    async def ainvoke(self, messages: object) -> dict[str, object]:
        out = self._outputs[min(self.calls, len(self._outputs) - 1)]
        self.calls += 1
        raw = SimpleNamespace(usage_metadata={"input_tokens": 120, "output_tokens": 45})
        return {"raw": raw, "parsed": out}


class _FakeChatModel:
    def __init__(self, structured: _FakeStructuredLLM) -> None:
        self._structured = structured

    def with_structured_output(self, schema: object, include_raw: bool = False) -> _FakeStructuredLLM:
        return self._structured


def _base_state(thread_id: str) -> dict[str, object]:
    return {
        "thread_id": thread_id,
        "target_url": "http://test.local/login",
        "raw_html_override": "<form action='/login'><input name='u'/></form><img src='a.png'/>",
        "headers_override": {},
        "evidence": {},
        "retrieved_controls": [],
        "findings": [],
        "guardrail_passed": False,
        "guardrail_errors": [],
        "retry_count": 0,
        "hitl_decision": None,
        "hitl_feedback": None,
        "report_path": None,
        "traces": [],
        "status": "new",
    }


def _grounded_output(title: str = "Missing CSP header") -> AuditAnalysisOutput:
    return AuditAnalysisOutput(
        findings=[
            FindingModel(
                control_id="OWASP-A05-HEADERS",
                severity="high",
                title=title,
                evidence_quote="content-security-policy: MISSING",
                remediation="Add Content-Security-Policy header.",
            )
        ]
    )


def _hallucinated_output() -> AuditAnalysisOutput:
    return AuditAnalysisOutput(
        findings=[
            FindingModel(
                control_id="NONEXISTENT-CTRL",
                severity="high",
                title="Hallucinated finding",
                evidence_quote="completely_invented_token_xyz",
                remediation="None",
            )
        ]
    )


def test_graph_guardrail_retry_recovers_before_hitl(tmp_path: Path) -> None:
    async def _run() -> None:
        store = AuditMemoryStore(tmp_path / "audit.db")
        store.init()
        fake_llm = _FakeStructuredLLM([_hallucinated_output(), _grounded_output()])

        with patch("auditflow.graph.nodes.get_chat_model", return_value=_FakeChatModel(fake_llm)):
            async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.db")) as cp:
                graph = build_audit_graph(cp, store)
                res = await graph.ainvoke(
                    _base_state("t_retry"), config={"configurable": {"thread_id": "t_retry"}}
                )
                assert res["status"] == "awaiting_signoff"
                assert res["guardrail_passed"] is True
                assert res["retry_count"] == 1
                assert fake_llm.calls == 2

    asyncio.run(_run())


def test_graph_hitl_approved_writes_report_and_persists_db(tmp_path: Path) -> None:
    async def _run() -> None:
        store = AuditMemoryStore(tmp_path / "audit.db")
        store.init()
        fake_llm = _FakeStructuredLLM([_grounded_output()])

        with (
            patch("auditflow.graph.nodes.get_chat_model", return_value=_FakeChatModel(fake_llm)),
            patch("auditflow.graph.nodes.get_settings") as mock_settings,
        ):
            mock_settings.return_value.data_dir = tmp_path
            mock_settings.return_value.llm_model = "gemini-2.5-flash"
            mock_settings.return_value.max_verify_retries = 2

            async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.db")) as cp:
                graph = build_audit_graph(cp, store)
                cfg = {"configurable": {"thread_id": "t_approve"}}
                paused = await graph.ainvoke(_base_state("t_approve"), config=cfg)
                assert paused["status"] == "awaiting_signoff"

                final = await graph.ainvoke(Command(resume={"decision": "approved"}), config=cfg)
                assert final["status"] == "approved"
                assert Path(final["report_path"]).exists()
                audits = store.list_audits()
                assert audits[0]["status"] == "approved"
                assert "Missing CSP header" in audits[0]["report_md"]

    asyncio.run(_run())


def test_graph_hitl_re_audit_then_reject(tmp_path: Path) -> None:
    async def _run() -> None:
        store = AuditMemoryStore(tmp_path / "audit.db")
        store.init()
        fake_llm = _FakeStructuredLLM(
            [_grounded_output("Initial finding"), _grounded_output("Updated finding")]
        )

        with (
            patch("auditflow.graph.nodes.get_chat_model", return_value=_FakeChatModel(fake_llm)),
            patch("auditflow.graph.nodes.get_settings") as mock_settings,
        ):
            mock_settings.return_value.data_dir = tmp_path
            mock_settings.return_value.llm_model = "gemini-2.5-flash"
            mock_settings.return_value.max_verify_retries = 2

            async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.db")) as cp:
                graph = build_audit_graph(cp, store)
                cfg = {"configurable": {"thread_id": "t_reaudit"}}
                await graph.ainvoke(_base_state("t_reaudit"), config=cfg)

                re_paused = await graph.ainvoke(
                    Command(resume={"decision": "re_audit", "feedback": "Check forms too"}),
                    config=cfg,
                )
                assert re_paused["status"] == "awaiting_signoff"
                assert re_paused["findings"][0]["title"] == "Updated finding"

                final = await graph.ainvoke(Command(resume={"decision": "rejected"}), config=cfg)
                assert final["status"] == "rejected"

    asyncio.run(_run())
