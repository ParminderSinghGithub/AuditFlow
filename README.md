# AuditFlow

**Autonomous Web & Policy Compliance Audit Agent** built with **LangGraph**, **LangChain**, **LangSmith**, **PostgreSQL + pgvector**, **Playwright**, **MCP**, and **Human-in-the-Loop (HITL) `interrupt()`** checkpointing.

## Architecture
- **Evidence Collector (Playwright + MCP)**: Exposes `inspect_url_dom`, `fetch_security_headers`, and `search_policy_memory` as Model Context Protocol (MCP) tools to capture live DOM posture, HTTP security headers, cookie flags, and screenshots.
- **Persistent Vector Memory (`pgvector` + SQLite fallback)**: Stores OWASP / security / privacy control rules and past audit findings for grounded RAG retrieval.
- **Stateful Cyclic LangGraph + Deterministic Guardrail**: `collect_evidence` -> `retrieve_controls` -> `analyze_findings` -> `verify_evidence_guardrail` (auto-retries up to 2x if any cited header/URL/selector is fabricated) -> `hitl_signoff_gate` (`interrupt()`) -> `generate_report`.
- **Observability & Evals**: Per-node token, cost (USD), and latency tracing + LangSmith integration, plus a gold-dataset + LLM-as-judge evaluation suite measuring finding precision and 0% hallucination.

## Quickstart
```bash
uv sync --extra dev
cp .env.example .env
# Optional: start PostgreSQL + pgvector
docker compose up -d
# Run unit tests
uv run pytest -v
# Start the AuditFlow HITL UI
uv run auditflow serve
```
