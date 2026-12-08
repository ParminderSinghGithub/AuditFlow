"""FastAPI server for AuditFlow compliance audits and HITL sign-off."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel

from auditflow.config.settings import get_settings
from auditflow.graph.audit_graph import build_audit_graph
from auditflow.graph.state import AuditState
from auditflow.memory.store import AuditMemoryStore


class StartAuditRequest(BaseModel):
    """Payload to start a compliance audit on a target URL."""

    target_url: str


class DecisionRequest(BaseModel):
    """HITL auditor sign-off decision."""

    decision: Literal["approved", "re_audit", "rejected"]
    feedback: str | None = None


_store: AuditMemoryStore | None = None
_graph: Any = None
_saver_cm: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize AuditMemoryStore (pgvector/SQLite) and AsyncSqliteSaver on startup."""
    global _store, _graph, _saver_cm
    settings = get_settings()
    _store = AuditMemoryStore(settings.sqlite_db_path, settings.database_url)
    _store.init()

    _saver_cm = AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db_path))
    checkpointer = await _saver_cm.__aenter__()
    _graph = build_audit_graph(checkpointer=checkpointer, store=_store)
    try:
        yield
    finally:
        await _saver_cm.__aexit__(None, None, None)


app = FastAPI(title="AuditFlow HITL", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/audits")
async def list_audits() -> list[dict[str, Any]]:
    """List audit runs with per-thread cost/latency telemetry."""
    assert _store is not None
    rows = _store.list_audits()
    for row in rows:
        row["trace_summary"] = _store.get_thread_trace_summary(row["thread_id"])
    return rows


@app.post("/audits/start")
async def start_audit(req: StartAuditRequest) -> dict[str, Any]:
    """Run AuditFlow on target_url until it pauses at hitl_signoff_gate."""
    assert _graph is not None
    tid = f"audit_{uuid.uuid4().hex[:10]}"
    initial_state: AuditState = {
        "thread_id": tid,
        "target_url": req.target_url,
        "raw_html_override": None,
        "headers_override": None,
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
    res = await _graph.ainvoke(initial_state, config={"configurable": {"thread_id": tid}})
    return {
        "thread_id": tid,
        "status": res.get("status"),
        "guardrail_passed": res.get("guardrail_passed"),
        "findings": res.get("findings", []),
    }


@app.post("/audits/{thread_id}/decision")
async def submit_decision(thread_id: str, req: DecisionRequest) -> dict[str, Any]:
    """Resume a paused AuditFlow thread with a human auditor decision."""
    assert _graph is not None
    res = await _graph.ainvoke(
        Command(resume={"decision": req.decision, "feedback": req.feedback}),
        config={"configurable": {"thread_id": thread_id}},
    )
    return {"thread_id": thread_id, "status": res.get("status"), "report_path": res.get("report_path")}


@app.get("/audits/{thread_id}/report")
async def download_report(thread_id: str):
    """Download the generated Markdown compliance report (disk or DB fallback)."""
    assert _store is not None
    rows = _store.list_audits()
    match = next((r for r in rows if r["thread_id"] == thread_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Audit not found.")
    if match.get("report_path"):
        path = Path(match["report_path"])
        if path.exists():
            return FileResponse(
                path,
                media_type="text/markdown",
                filename=path.name,
                content_disposition_type="attachment",
            )
    if match.get("report_md"):
        return Response(
            content=match["report_md"],
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{thread_id}.md"'},
        )
    raise HTTPException(status_code=404, detail="Report not generated yet.")


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    """Clean, light-themed AuditFlow HITL workspace."""
    return r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AuditFlow — Autonomous Compliance Audit</title>
  <style>
    :root { --bg:#f8fafc; --panel:#ffffff; --card:#f1f5f9; --border:#e2e8f0; --text:#0f172a; --muted:#64748b; --accent:#2563eb; --green:#059669; --amber:#d97706; --red:#dc2626; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
    header { display: flex; align-items: center; justify-content: space-between; padding: 0.75rem 1.25rem; background: var(--panel); border-bottom: 1px solid var(--border); gap: 1rem; }
    header h1 { font-size: 1rem; margin: 0; font-weight: 700; white-space: nowrap; }
    .url-bar { display: flex; gap: 0.5rem; flex: 1; max-width: 560px; }
    input { flex: 1; border: 1px solid var(--border); border-radius: 6px; padding: 0.45rem 0.75rem; font-size: 0.85rem; }
    .layout { display: grid; grid-template-columns: 320px 1fr; flex: 1; min-height: 0; }
    .sidebar { background: var(--panel); border-right: 1px solid var(--border); overflow-y: auto; padding: 0.75rem; }
    .q-item { border: 1px solid var(--border); border-radius: 8px; padding: 0.7rem; margin-bottom: 0.5rem; cursor: pointer; }
    .q-item:hover, .q-item.active { border-color: var(--accent); background: #eff6ff; }
    .main { padding: 1.25rem; overflow-y: auto; }
    .pane { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; max-width: 860px; }
    .finding { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 0.75rem; margin-bottom: 0.6rem; }
    .badge { font-size: 0.7rem; padding: 0.16rem 0.5rem; border-radius: 999px; font-weight: 700; text-transform: uppercase; }
    .high { background: #fee2e2; color: #991b1b; }
    .medium { background: #fef3c7; color: #92400e; }
    .low, .info { background: #dbeafe; color: #1e40af; }
    .approved { background: #d1fae5; color: #065f46; }
    button, .btn-link { border: none; border-radius: 6px; padding: 0.48rem 0.85rem; font-weight: 600; font-size: 0.82rem; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; }
    .btn-primary { background: var(--accent); color: #fff; }
    .btn-approve { background: var(--green); color: #fff; }
    .btn-edit { background: var(--amber); color: #fff; }
    .btn-reject { background: var(--red); color: #fff; }
    .btn-ghost { background: var(--panel); color: var(--text); border: 1px solid var(--border); }
  </style>
</head>
<body>
  <header>
    <h1>AuditFlow</h1>
    <div class="url-bar">
      <input id="targetUrl" placeholder="https://example.com" value="https://example.com" />
      <button class="btn-primary" id="runBtn" onclick="startAudit()">Run Audit</button>
    </div>
    <button class="btn-ghost" id="refreshBtn" onclick="load(true)">Refresh</button>
  </header>
  <div id="statusBar" style="display:none;padding:0.45rem 1.25rem;font-size:0.8rem;border-bottom:1px solid var(--border);background:#eff6ff;color:#1e40af;"></div>

  <div class="layout">
    <aside class="sidebar" id="queue"></aside>
    <main class="main" id="detail">
      <div class="pane" style="color:var(--muted);">Enter a URL above and click <strong>Run Audit</strong> to inspect security headers, forms, cookies, and compliance posture.</div>
    </main>
  </div>

  <script>
    let audits = [];
    let selected = null;

    function showStatus(msg, isErr=false) {
      const bar = document.getElementById('statusBar');
      bar.style.display = 'block';
      bar.style.background = isErr ? '#fee2e2' : '#eff6ff';
      bar.style.color = isErr ? '#991b1b' : '#1e40af';
      bar.textContent = msg;
    }

    async function load(manual=false) {
      const btn = document.getElementById('refreshBtn');
      if (manual) { btn.disabled = true; btn.textContent = 'Refreshing...'; }
      try {
        const res = await fetch('/audits', { cache: 'no-store' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        audits = await res.json();
        const q = document.getElementById('queue');
        if (!audits.length) {
          q.innerHTML = '<p style="color:var(--muted);font-size:0.85rem;">No audits yet.</p>';
          if (manual) showStatus('Queue refreshed (0 audits).');
          return;
        }
        if (!selected || !audits.some(a => a.thread_id === selected)) selected = audits[0].thread_id;
        q.innerHTML = audits.map(a => `
          <div class="q-item ${a.thread_id === selected ? 'active' : ''}" onclick="selected='${a.thread_id}';load()">
            <div style="font-weight:600;font-size:0.86rem;word-break:break-all;">${a.target_url}</div>
            <div style="font-size:0.74rem;color:var(--muted);margin-top:0.3rem;display:flex;justify-content:space-between;">
              <span class="badge ${a.status === 'approved' ? 'approved' : 'medium'}">${a.status}</span>
              <span>$${(a.trace_summary.total_cost_usd || 0).toFixed(4)}</span>
            </div>
          </div>
        `).join('');
        renderDetail();
        if (manual) showStatus(`Refreshed ${audits.length} audit(s).`);
      } catch (err) {
        showStatus(`Failed to load audits: ${err.message}`, true);
      } finally {
        if (manual) { btn.disabled = false; btn.textContent = 'Refresh'; }
      }
    }

    function renderDetail() {
      const a = audits.find(x => x.thread_id === selected);
      if (!a) return;
      const findings = JSON.parse(a.findings_json || '[]');
      document.getElementById('detail').innerHTML = `
        <div class="pane">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h2 style="margin:0;font-size:1.05rem;">${a.target_url}</h2>
            <span class="badge ${a.status === 'approved' ? 'approved' : 'medium'}">${a.status}</span>
          </div>
          <div style="font-size:0.78rem;color:var(--muted);margin:0.4rem 0 1rem;">
            Guardrail: <strong>${a.guardrail_passed ? 'PASSED (0% fabrication)' : 'FAILED'}</strong> ·
            ${a.trace_summary.node_calls || 0} nodes · $${(a.trace_summary.total_cost_usd || 0).toFixed(5)} · ${a.trace_summary.total_latency_ms || 0} ms
          </div>

          ${findings.map(f => `
            <div class="finding">
              <div style="display:flex;justify-content:space-between;">
                <strong>${f.title}</strong>
                <span class="badge ${f.severity}">${f.severity} · ${f.control_id}</span>
              </div>
              <div style="font-size:0.8rem;margin-top:0.35rem;"><strong>Evidence:</strong> <code>${f.evidence_quote}</code></div>
              <div style="font-size:0.82rem;color:var(--muted);margin-top:0.25rem;">${f.remediation}</div>
            </div>
          `).join('')}

          <div style="display:flex;gap:0.5rem;margin-top:1rem;flex-wrap:wrap;">
            <button class="btn-approve" onclick="decide('${a.thread_id}', 'approved')">Approve &amp; Export Report</button>
            <button class="btn-edit" onclick="reAudit('${a.thread_id}')">Request Re-Audit</button>
            <button class="btn-reject" onclick="decide('${a.thread_id}', 'rejected')">Reject</button>
            ${(a.report_path || a.report_md) ? `<a class="btn-link btn-ghost" href="/audits/${a.thread_id}/report" download>Download Markdown Report</a>` : ''}
          </div>
        </div>
      `;
    }

    async function startAudit() {
      const btn = document.getElementById('runBtn');
      let url = document.getElementById('targetUrl').value.trim();
      if (!url) { showStatus('Please enter a target URL.', true); return; }
      if (!/^https?:\/\//i.test(url)) url = 'https://' + url;
      document.getElementById('targetUrl').value = url;

      btn.disabled = true; btn.textContent = 'Auditing...';
      showStatus(`Running compliance audit on ${url}...`);
      try {
        const res = await fetch('/audits/start', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({target_url: url})
        });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || `HTTP ${res.status}`);
        selected = d.thread_id;
        showStatus(`Audit complete (${d.status}). Review findings and sign off.`);
        await load();
      } catch (err) {
        showStatus(`Audit failed: ${err.message}`, true);
      } finally {
        btn.disabled = false; btn.textContent = 'Run Audit';
      }
    }

    async function decide(tid, decision, feedback=null) {
      showStatus(`Submitting decision (${decision})...`);
      try {
        const res = await fetch(`/audits/${tid}/decision`, {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({decision, feedback})
        });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || `HTTP ${res.status}`);
        showStatus(`Decision saved: ${d.status}.`);
        await load();
      } catch (err) {
        showStatus(`Decision failed: ${err.message}`, true);
      }
    }

    function reAudit(tid) {
      const fb = prompt('Auditor feedback:');
      if (fb) decide(tid, 're_audit', fb);
    }

    load();
  </script>
</body>
</html>"""
