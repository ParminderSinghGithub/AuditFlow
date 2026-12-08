"""FastMCP server exposing Playwright DOM inspection, security header checks, and policy memory."""

from __future__ import annotations

import json

import httpx
from mcp.server.mcpserver import MCPServer

from auditflow.config.settings import get_settings
from auditflow.memory.store import AuditMemoryStore

mcp = MCPServer("auditflow-tools")


@mcp.tool()
async def fetch_security_headers(url: str) -> str:
    """Inspect HTTP response status and security headers for a target URL."""
    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        resp = await client.head(url)
        if resp.status_code >= 400:
            resp = await client.get(url)
    wanted = (
        "content-security-policy",
        "strict-transport-security",
        "x-content-type-options",
        "x-frame-options",
        "referrer-policy",
        "permissions-policy",
    )
    headers = {k: resp.headers.get(k, "MISSING") for k in wanted}
    return json.dumps({"url": str(resp.url), "status_code": resp.status_code, "headers": headers}, indent=2)


@mcp.tool()
def search_policy_memory(query: str, limit: int = 5) -> str:
    """Search OWASP/GDPR/WCAG compliance controls in pgvector / SQLite memory."""
    settings = get_settings()
    store = AuditMemoryStore(settings.sqlite_db_path, settings.database_url)
    store.init()
    return json.dumps(store.search_controls(query, limit=limit), indent=2)


if __name__ == "__main__":
    mcp.run()
