"""Typer CLI for AuditFlow DB init, secrets, MCP server, and HITL dashboard."""

from __future__ import annotations

import typer
import uvicorn

from auditflow.config.settings import get_settings, set_secret
from auditflow.memory.store import AuditMemoryStore

app = typer.Typer(help="AuditFlow Compliance Audit Agent CLI")


@app.command()
def init_db() -> None:
    """Initialize PostgreSQL+pgvector or SQLite schema and seed policy controls."""
    settings = get_settings()
    store = AuditMemoryStore(settings.sqlite_db_path, settings.database_url)
    store.init()
    backend = "PostgreSQL+pgvector" if store.use_postgres else f"SQLite ({settings.sqlite_db_path})"
    typer.echo(f"Initialized AuditFlow store on {backend}")


@app.command()
def set_api_secret(
    name: str = typer.Argument(..., help="Secret name, e.g. GEMINI_API_KEY"),
    value: str = typer.Option(..., prompt=True, hide_input=True, help="Secret value"),
) -> None:
    """Store an API key securely in the OS keyring."""
    set_secret(name, value)
    typer.echo(f"Stored '{name}' securely in OS keyring.")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Launch the AuditFlow FastAPI HITL dashboard."""
    uvicorn.run("auditflow.api.app:app", host=host, port=port, reload=False)


@app.command()
def mcp() -> None:
    """Run the AuditFlow FastMCP stdio server."""
    from auditflow.mcp.server import mcp as mcp_server

    mcp_server.run()


if __name__ == "__main__":
    app()
