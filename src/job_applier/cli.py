"""Typer CLI for managing secrets, database, and HITL review server."""

from __future__ import annotations

import asyncio

import typer
import uvicorn

from job_applier.config.settings import get_settings, set_secret
from job_applier.latex.parser import build_whitelist_from_master
from job_applier.memory.db import Database

app = typer.Typer(help="Job Applier HITL Agent CLI")


@app.command()
def init_db() -> None:
    """Initialize SQLite tables and FTS5 Q&A memory index."""
    settings = get_settings()
    asyncio.run(Database(settings.database_path).init())
    typer.echo(f"Initialized database at {settings.database_path}")


@app.command()
def set_api_secret(
    name: str = typer.Argument(..., help="Secret name, e.g. GEMINI_API_KEY"),
    value: str = typer.Option(..., prompt=True, hide_input=True, help="Secret value"),
) -> None:
    """Store an API key or token in the OS keyring."""
    set_secret(name, value)
    typer.echo(f"Stored '{name}' securely in OS keyring.")


@app.command()
def build_whitelist() -> None:
    """Generate data/master_latex/skills_whitelist.txt from master LaTeX files."""
    settings = get_settings()
    skills = build_whitelist_from_master(settings.master_latex_dir)
    out_path = settings.master_latex_dir / "skills_whitelist.txt"
    out_path.write_text("\n".join(skills) + "\n", encoding="utf-8")
    typer.echo(f"Wrote {len(skills)} verified skills to {out_path}")


@app.command()
def linkedin_login() -> None:
    """Open a persistent Chromium window to sign into LinkedIn + ContactOut once."""
    from playwright.sync_api import sync_playwright

    profile_dir = get_settings().data_dir / "browser_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    typer.echo("Opening Chromium. Sign into LinkedIn (and ContactOut), then close the browser window.")
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(user_data_dir=str(profile_dir), headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto("https://www.linkedin.com/login")
        ctx.wait_for_event("close", timeout=0)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launch the FastAPI 1-click HITL review server."""
    uvicorn.run("job_applier.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
