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
    """Payload to start a Phase 1 tailoring + HITL review thread."""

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
    """Initialize SQLite DB and AsyncSqliteSaver checkpointer on startup."""
    global _db, _graph, _saver_cm
    settings = get_settings()
    _db = Database(settings.database_path)
    await _db.init()

    _saver_cm = AsyncSqliteSaver.from_conn_string(str(settings.database_path))
    checkpointer = await _saver_cm.__aenter__()
    _graph = build_application_graph(checkpointer=checkpointer, db=_db)
    try:
        yield
    finally:
        await _saver_cm.__aexit__(None, None, None)


app = FastAPI(title="Job Applier HITL Review", version="0.1.0", lifespan=lifespan)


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
    """Serve the compiled PDF for a given thread."""
    assert _db is not None
    apps = await _db.list_pending_applications()
    match = next((a for a in apps if a["thread_id"] == thread_id), None)
    if not match or not match.get("pdf_path"):
        raise HTTPException(status_code=404, detail="PDF not found for thread.")
    pdf_path = Path(match["pdf_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF file missing on disk.")
    return FileResponse(pdf_path, media_type="application/pdf", filename=pdf_path.name)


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


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    """Minimal 1-click HITL review dashboard."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Job Applier — 1-Click HITL Review</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; background: #0f172a; color: #e2e8f0; }
    .card { background: #1e293b; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; border: 1px solid #334155; }
    button { padding: 0.5rem 1rem; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; margin-right: 0.5rem; }
    .approve { background: #10b981; color: #052e16; }
    .reject { background: #ef4444; color: #fff; }
    .edit { background: #f59e0b; color: #1c1917; }
    code { background: #0f172a; padding: 0.2rem 0.4rem; border-radius: 4px; font-size: 0.85rem; }
    a { color: #38bdf8; }
  </style>
</head>
<body>
  <h1>Job Applier — HITL Review Queue</h1>
  <div id="queue">Loading...</div>
  <script>
    async function load() {
      const res = await fetch('/applications');
      const apps = await res.json();
      const el = document.getElementById('queue');
      if (!apps.length) { el.innerHTML = '<p>No applications in queue yet.</p>'; return; }
      el.innerHTML = apps.map(a => `
        <div class="card">
          <h3>${a.company} — ${a.title}</h3>
          <p><strong>Thread:</strong> <code>${a.thread_id}</code> | <strong>Decision:</strong> ${a.hitl_decision || 'awaiting_approval'}</p>
          <p><strong>Projects:</strong> <code>${a.selected_projects_json || '[]'}</code></p>
          <p><strong>Skills line:</strong> <code>${a.skills_tex || ''}</code></p>
          <p><strong>Traces:</strong> ${a.trace_summary.node_calls || 0} calls | ${a.trace_summary.total_input_tokens || 0} in / ${a.trace_summary.total_output_tokens || 0} out | $${(a.trace_summary.total_cost_usd || 0).toFixed(5)} | ${a.trace_summary.total_latency_ms || 0} ms</p>
          <p><a href="/applications/${a.thread_id}/pdf" target="_blank">Preview Compiled PDF</a> | <a href="${a.apply_url}" target="_blank">Official Apply URL</a></p>
          <div>
            <button class="approve" onclick="decide('${a.thread_id}', 'approved')">1-Click Approve</button>
            <button class="edit" onclick="editReq('${a.thread_id}')">Request Edit</button>
            <button class="reject" onclick="decide('${a.thread_id}', 'rejected')">Reject</button>
          </div>
        </div>
      `).join('');
    }
    async function decide(threadId, decision, feedback=null) {
      await fetch(`/applications/${threadId}/decision`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({decision, feedback})
      });
      load();
    }
    function editReq(threadId) {
      const fb = prompt('Enter tailoring feedback:');
      if (fb) decide(threadId, 'edit_requested', fb);
    }
    load();
  </script>
</body>
</html>"""
