"""FastAPI server for 1-click HITL resume & application review."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel

from job_applier.config.settings import get_settings
from job_applier.graph.application_graph import build_application_graph
from job_applier.graph.state import ApplicationState
from job_applier.memory.db import Database


class StartApplicationRequest(BaseModel):
    """Payload to start a tailoring + HITL review thread."""

    company: str
    title: str
    apply_url: str
    jd_text: str
    source: Literal["linkedin_job", "linkedin_post", "career_page", "job_board", "manual"] = "manual"
    routing_type: Literal["official_ats", "google_form", "custom_form", "direct_email"] = "official_ats"


class DecisionRequest(BaseModel):
    """1-click human decision payload to resume a paused LangGraph thread."""

    decision: Literal["approved", "rejected", "edit_requested"]
    feedback: str | None = None


_db: Database | None = None
_graph: Any = None
_saver_cm: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite DB and separate AsyncSqliteSaver checkpointer DB on startup."""
    global _db, _graph, _saver_cm
    settings = get_settings()
    _db = Database(settings.database_path)
    await _db.init()

    _saver_cm = AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db_path))
    checkpointer = await _saver_cm.__aenter__()
    _graph = build_application_graph(checkpointer=checkpointer, db=_db)
    try:
        yield
    finally:
        await _saver_cm.__aexit__(None, None, None)


app = FastAPI(title="Job Applier HITL Review", version="0.2.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/applications")
async def list_applications() -> list[dict[str, Any]]:
    """List all applications and their per-thread trace summaries."""
    assert _db is not None
    apps = await _db.list_pending_applications()
    for item in apps:
        item["trace_summary"] = await _db.get_thread_trace_summary(item["thread_id"])
    return apps


@app.post("/applications/clear-evals")
async def clear_eval_rows() -> dict[str, int]:
    """Remove eval_* test rows from the queue so only real applications remain."""
    assert _db is not None
    with _db._connect() as conn:
        cur = conn.execute("DELETE FROM applications WHERE thread_id LIKE 'eval_%'")
        conn.execute("DELETE FROM jobs WHERE id LIKE 'eval_%'")
        conn.commit()
        return {"deleted": cur.rowcount}


@app.post("/applications/start")
async def start_application(req: StartApplicationRequest) -> dict[str, Any]:
    """Start a new LangGraph application thread until it hits the HITL interrupt()."""
    assert _db is not None and _graph is not None
    job_id = uuid.uuid4().hex[:12]
    app_id = uuid.uuid4().hex[:12]
    thread_id = f"thread_{uuid.uuid4().hex[:12]}"

    job_record = {
        "job_id": job_id,
        "source": req.source,
        "company": req.company,
        "title": req.title,
        "raw_url": req.apply_url,
        "apply_url": req.apply_url,
        "routing_type": req.routing_type,
        "jd_text": req.jd_text,
        "status": "new",
    }
    await _db.upsert_job(job_record)

    initial_state: ApplicationState = {
        "thread_id": thread_id,
        "app_id": app_id,
        "job": job_record,  # type: ignore[typeddict-item]
        "company_brief": {},
        "tailoring": None,
        "prefill": None,
        "hitl_decision": None,
        "hitl_feedback": None,
        "traces": [],
        "status": "new",
    }
    config = {"configurable": {"thread_id": thread_id}}
    result = await _graph.ainvoke(initial_state, config=config)
    return {
        "thread_id": thread_id,
        "app_id": app_id,
        "status": result.get("status"),
        "company_brief": result.get("company_brief"),
        "tailoring": result.get("tailoring"),
    }


@app.post("/applications/{thread_id}/decision")
async def submit_decision(thread_id: str, req: DecisionRequest) -> dict[str, Any]:
    """Resume a paused LangGraph thread with a 1-click human decision."""
    assert _graph is not None
    config = {"configurable": {"thread_id": thread_id}}
    result = await _graph.ainvoke(
        Command(resume={"decision": req.decision, "feedback": req.feedback}),
        config=config,
    )
    return {"thread_id": thread_id, "status": result.get("status")}


@app.get("/applications/{thread_id}/pdf")
async def get_pdf(thread_id: str):
    """Download the compiled PDF for a given thread."""
    assert _db is not None
    apps = await _db.list_pending_applications()
    match = next((a for a in apps if a["thread_id"] == thread_id), None)
    if not match or not match.get("pdf_path"):
        raise HTTPException(status_code=404, detail="PDF not found for thread.")
    pdf_path = Path(match["pdf_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF file missing on disk.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=pdf_path.name,
        content_disposition_type="attachment",
    )


@app.get("/applications/{thread_id}/eml")
async def get_eml_draft(thread_id: str):
    """Download the ready-to-send .eml draft (with tailored PDF attached) if present."""
    assert _db is not None
    apps = await _db.list_pending_applications()
    match = next((a for a in apps if a["thread_id"] == thread_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Application not found.")
    eml_path = get_settings().data_dir / "drafts" / f"{match['job_id']}.eml"
    if not eml_path.exists():
        raise HTTPException(status_code=404, detail="No .eml draft for this application.")
    return FileResponse(
        eml_path,
        media_type="message/rfc822",
        filename=f"{match['company']}_{match['title']}.eml".replace(" ", "_"),
        content_disposition_type="attachment",
    )


@app.get("/applications/{thread_id}/screenshot")
async def get_screenshot(thread_id: str):
    """Serve the Playwright pre-fill screenshot for a given thread."""
    assert _db is not None
    apps = await _db.list_pending_applications()
    match = next((a for a in apps if a["thread_id"] == thread_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Application not found.")
    shot = get_settings().data_dir / "screenshots" / f"{match['job_id']}.png"
    if not shot.exists():
        raise HTTPException(status_code=404, detail="Screenshot not found.")
    return FileResponse(shot, media_type="image/png", filename=shot.name)


@app.get("/referrals")
async def list_referrals() -> list[dict[str, Any]]:
    """List referral contacts and drafted outreach messages."""
    assert _db is not None
    with _db._connect() as conn:
        rows = conn.execute(
            """
            SELECT m.id, m.channel, m.subject, m.body, m.status, m.created_at,
                   c.company, c.full_name, c.role, c.is_rgipt_alumni, c.linkedin_url, c.email
            FROM outreach_messages m
            JOIN contacts c ON m.contact_id = c.id
            ORDER BY m.created_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    """Simple, light-themed Draft-and-Handoff HITL workspace."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Job Applier — Draft & Handoff</title>
  <style>
    :root { --bg:#f8fafc; --panel:#ffffff; --card:#f1f5f9; --border:#e2e8f0; --text:#0f172a; --muted:#64748b; --accent:#2563eb; --green:#059669; --amber:#d97706; --red:#dc2626; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
    header { display: flex; align-items: center; justify-content: space-between; padding: 0.75rem 1.25rem; background: var(--panel); border-bottom: 1px solid var(--border); }
    header h1 { font-size: 1rem; margin: 0; font-weight: 700; display: flex; align-items: center; gap: 0.5rem; }
    .badge { font-size: 0.7rem; padding: 0.18rem 0.5rem; border-radius: 999px; font-weight: 600; text-transform: uppercase; }
    .b-wait { background: #fef3c7; color: #92400e; }
    .b-ok { background: #d1fae5; color: #065f46; }
    .b-rej { background: #fee2e2; color: #991b1b; }
    .b-intern { background: #dbeafe; color: #1e40af; }
    .layout { display: grid; grid-template-columns: 340px 1fr; flex: 1; min-height: 0; }
    .sidebar { background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }
    .sidebar-top { padding: 0.75rem 1rem; border-bottom: 1px solid var(--border); font-size: 0.8rem; color: var(--muted); }
    .queue { overflow-y: auto; padding: 0.75rem; flex: 1; }
    .q-item { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 0.7rem; margin-bottom: 0.5rem; cursor: pointer; }
    .q-item:hover, .q-item.active { border-color: var(--accent); background: #eff6ff; }
    .q-title { font-weight: 600; font-size: 0.9rem; }
    .q-meta { font-size: 0.76rem; color: var(--muted); display: flex; justify-content: space-between; align-items: center; margin-top: 0.35rem; }
    .main { padding: 1.25rem; overflow-y: auto; min-height: 0; }
    .pane { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; max-width: 820px; }
    .handoff-bar { display: flex; gap: 0.6rem; flex-wrap: wrap; margin: 1rem 0; padding: 0.85rem; background: var(--card); border: 1px solid var(--border); border-radius: 8px; }
    .btn-link, button { border: none; border-radius: 6px; padding: 0.48rem 0.85rem; font-weight: 600; font-size: 0.82rem; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; }
    .btn-primary { background: var(--accent); color: #fff; }
    .btn-ghost { background: var(--panel); color: var(--text); border: 1px solid var(--border); }
    .btn-approve { background: var(--green); color: #fff; }
    .btn-edit { background: var(--amber); color: #fff; }
    .btn-reject { background: var(--red); color: #fff; }
    .actions { display: flex; gap: 0.5rem; margin-top: 1rem; flex-wrap: wrap; }
    pre { background: var(--card); border: 1px solid var(--border); padding: 0.75rem; border-radius: 6px; font-size: 0.78rem; overflow-x: auto; white-space: pre-wrap; color: var(--text); }
    .pill { display: inline-block; background: var(--card); border: 1px solid var(--border); padding: 0.2rem 0.55rem; border-radius: 6px; font-size: 0.78rem; margin: 0 0.35rem 0.35rem 0; }
    .qa-row { display: flex; justify-content: space-between; gap: 0.75rem; align-items: start; background: var(--card); border: 1px solid var(--border); padding: 0.6rem 0.75rem; border-radius: 6px; margin-bottom: 0.45rem; }
    .qa-key { font-size: 0.72rem; color: var(--accent); font-weight: 700; text-transform: uppercase; }
    .qa-val { font-size: 0.84rem; margin-top: 0.15rem; white-space: pre-wrap; }
    dialog { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; width: min(540px, 92vw); }
    dialog::backdrop { background: rgba(15,23,42,0.45); }
    input, textarea, select { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 0.5rem; margin: 0.2rem 0 0.7rem; font-family: inherit; }
    label { font-size: 0.8rem; color: var(--muted); font-weight: 600; }
  </style>
</head>
<body>
  <header>
    <h1>Job Applier <span class="badge b-intern">Intern Mode</span></h1>
    <div style="display:flex; gap:0.5rem;">
      <button class="btn-primary" onclick="document.getElementById('newModal').showModal()">+ Tailor Internship</button>
      <button class="btn-ghost" onclick="clearEvals()">Clear Eval Rows</button>
      <button class="btn-ghost" onclick="load()">Refresh</button>
    </div>
  </header>

  <div class="layout">
    <aside class="sidebar">
      <div class="sidebar-top" id="countLabel">Loading...</div>
      <div class="queue" id="queue"></div>
    </aside>
    <main class="main" id="detail">
      <div class="pane" style="color:var(--muted);">Select an application on the left or click "+ Tailor Internship".</div>
    </main>
  </div>

  <dialog id="newModal">
    <h3 style="margin-top:0;">Tailor Resume for Internship</h3>
    <label>Company</label><input id="fCompany" placeholder="e.g., Sarvam AI" />
    <label>Role Title</label><input id="fTitle" placeholder="e.g., Applied AI Intern" />
    <label>Official Apply URL (or mailto:)</label><input id="fUrl" placeholder="https://boards.greenhouse.io/..." />
    <label>Routing Type</label>
    <select id="fRoute">
      <option value="official_ats">Official ATS / Career Site</option>
      <option value="google_form">Google Form</option>
      <option value="custom_form">Custom Form</option>
      <option value="direct_email">Direct Email</option>
    </select>
    <label>Job Description</label><textarea id="fJd" rows="6" placeholder="Paste full JD text..."></textarea>
    <div style="display:flex; justify-content:flex-end; gap:0.5rem;">
      <button class="btn-ghost" onclick="document.getElementById('newModal').close()">Cancel</button>
      <button class="btn-primary" id="startBtn" onclick="startApp()">Tailor & Prepare Draft</button>
    </div>
  </dialog>

  <script>
    let apps = [];
    let selectedThread = null;

    function badgeClass(dec) {
      if (dec === 'approved') return 'b-ok';
      if (dec === 'rejected') return 'b-rej';
      return 'b-wait';
    }

    function copyText(text, btn) {
      navigator.clipboard.writeText(text);
      const old = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => btn.textContent = old, 1200);
    }

    async function load() {
      const res = await fetch('/applications');
      apps = await res.json();
      document.getElementById('countLabel').textContent = `${apps.length} application(s)`;
      const q = document.getElementById('queue');
      if (!apps.length) { q.innerHTML = '<p style="color:var(--muted);font-size:0.85rem;">Queue is empty.</p>'; return; }
      if (!selectedThread || !apps.some(a => a.thread_id === selectedThread)) selectedThread = apps[0].thread_id;
      q.innerHTML = apps.map(a => `
        <div class="q-item ${a.thread_id === selectedThread ? 'active' : ''}" onclick="selectApp('${a.thread_id}')">
          <div class="q-title">${a.company} — ${a.title}</div>
          <div class="q-meta">
            <span class="badge ${badgeClass(a.hitl_decision)}">${a.hitl_decision === 'approved' ? 'submitted' : (a.hitl_decision || 'ready')}</span>
            <span>$${(a.trace_summary.total_cost_usd || 0).toFixed(4)}</span>
          </div>
        </div>
      `).join('');
      renderDetail();
    }

    function selectApp(tid) { selectedThread = tid; load(); }

    function renderDetail() {
      const a = apps.find(x => x.thread_id === selectedThread);
      if (!a) return;
      const projs = JSON.parse(a.selected_projects_json || '[]');
      const answers = JSON.parse(a.form_answers_json || '{}');
      const isEmail = a.routing_type === 'direct_email';
      const statusLabel = a.hitl_decision === 'approved' ? 'submitted' : (a.hitl_decision || 'ready_for_handoff');
      const answerHtml = Object.entries(answers).map(([k, v]) => `
        <div class="qa-row">
          <div><div class="qa-key">${k}</div><div class="qa-val">${String(v)}</div></div>
          <button class="btn-ghost" onclick="copyText(${JSON.stringify(String(v))}, this)">Copy</button>
        </div>
      `).join('');

      document.getElementById('detail').innerHTML = `
        <div class="pane">
          <div style="display:flex; justify-content:space-between; align-items:start;">
            <div>
              <h2 style="margin:0 0 0.2rem 0; font-size:1.1rem;">${a.company} — ${a.title}</h2>
              <div style="font-size:0.8rem; color:var(--muted);">Routing: <code>${a.routing_type}</code> · Thread: <code>${a.thread_id}</code></div>
            </div>
            <span class="badge ${badgeClass(a.hitl_decision)}">${statusLabel}</span>
          </div>

          <div class="handoff-bar">
            <a class="btn-link btn-primary" href="/applications/${a.thread_id}/pdf" download>1. Download Tailored PDF</a>
            ${isEmail
              ? `<a class="btn-link btn-ghost" href="/applications/${a.thread_id}/eml" download>2. Download .eml Email Draft</a>
                 <a class="btn-link btn-ghost" href="${a.apply_url}">Open Mail Client</a>`
              : `<a class="btn-link btn-ghost" href="${a.apply_url}" target="_blank">2. Open Form &amp; Submit Yourself &rarr;</a>`
            }
          </div>

          <h4 style="margin:0.75rem 0 0.4rem;">Selected 3 Projects</h4>
          <div>${projs.map(p => `<span class="pill">${p}</span>`).join('')}</div>

          <h4 style="margin:0.8rem 0 0.4rem;">Generated skills.tex</h4>
          <pre>${a.skills_tex || ''}</pre>

          <h4 style="margin:0.8rem 0 0.4rem;">Drafted Form / Email Answers</h4>
          ${answerHtml || '<p style="color:var(--muted);font-size:0.82rem;">No extra form answers drafted.</p>'}

          <div style="font-size:0.78rem; color:var(--muted); margin-top:0.75rem;">
            ${a.trace_summary.node_calls || 0} nodes · ${a.trace_summary.total_input_tokens || 0} in / ${a.trace_summary.total_output_tokens || 0} out · $${(a.trace_summary.total_cost_usd || 0).toFixed(5)} · ${a.trace_summary.total_latency_ms || 0} ms
          </div>

          <div class="actions">
            <button class="btn-approve" onclick="decide('${a.thread_id}', 'approved')">Mark Submitted</button>
            <button class="btn-edit" onclick="editReq('${a.thread_id}')">Request Re-Tailor</button>
            <button class="btn-reject" onclick="decide('${a.thread_id}', 'rejected')">Skip / Archive</button>
          </div>
        </div>
      `;
    }

    async function decide(threadId, decision, feedback=null) {
      await fetch(`/applications/${threadId}/decision`, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({decision, feedback})
      });
      load();
    }

    function editReq(threadId) {
      const fb = prompt('Enter tailoring feedback:');
      if (fb) decide(threadId, 'edit_requested', fb);
    }

    async function clearEvals() {
      await fetch('/applications/clear-evals', {method: 'POST'});
      selectedThread = null;
      load();
    }

    async function startApp() {
      const btn = document.getElementById('startBtn');
      btn.disabled = true; btn.textContent = 'Running...';
      try {
        const res = await fetch('/applications/start', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            company: document.getElementById('fCompany').value,
            title: document.getElementById('fTitle').value,
            apply_url: document.getElementById('fUrl').value,
            routing_type: document.getElementById('fRoute').value,
            jd_text: document.getElementById('fJd').value
          })
        });
        const data = await res.json();
        selectedThread = data.thread_id;
        document.getElementById('newModal').close();
        load();
      } finally {
        btn.disabled = false; btn.textContent = 'Tailor & Prepare Draft';
      }
    }

    load();
  </script>
</body>
</html>"""
