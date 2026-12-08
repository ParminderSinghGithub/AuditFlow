# AuditFlow

**Autonomous Web & Policy Compliance Audit Agent** built with **LangGraph**, **LangChain**, **LangSmith**, **PostgreSQL + pgvector**, **Playwright**, **MCP**, and **Human-in-the-Loop (HITL) `interrupt()`** checkpointing.

- **Live Demo (Railway Serverless):** https://auditflow-production-febcd3ad.up.railway.app
- **Repository:** https://github.com/ParminderSinghGithub/AuditFlow

---

## Architecture

```mermaid
flowchart TD
    A["collect_evidence<br/>(Playwright + httpx)"] --> B["retrieve_controls<br/>(pgvector / SQLite FTS5)"]
    B --> C["analyze_findings<br/>(LangChain Structured Output)"]
    C --> D["verify_guardrail<br/>(Zero-Hallucination Check)"]
    D -->|"Fail & retries < 2"| C
    D -->|"Pass"| E(["hitl_signoff_gate<br/>LangGraph interrupt()"])
    E -->|"re_audit"| C
    E -->|"approved / rejected"| F["generate_report<br/>(Markdown + DB Persistence)"]
```

### Core Components
- **Stateful Cyclic LangGraph (`src/auditflow/graph/`)**: Orchestrates evidence collection, policy RAG retrieval, structured LLM analysis, deterministic zero-hallucination verification (`guardrails.py` — every cited `control_id` and `evidence_quote` must exist in retrieved controls and captured evidence, retrying up to `MAX_VERIFY_RETRIES=2`), and an `interrupt()` HITL sign-off gate persisted via `AsyncSqliteSaver`.
- **Hybrid Memory (`src/auditflow/memory/store.py`)**: Supports **PostgreSQL + `pgvector`** (`docker-compose.yml` using `pgvector/pgvector:pg16`, cosine distance `<=>` over `vector(128)` embeddings) when `DATABASE_URL` is set, with automatic **SQLite + FTS5** BM25 fallback for zero-setup local and stateless deployments. Seeded with 5 OWASP Top 10, GDPR, and WCAG 2.1 controls.
- **Playwright Collector & MCP Server (`src/auditflow/collector/`, `src/auditflow/mcp/`)**: Captures HTTP security headers, cookie flags, form attributes, privacy links, and missing `alt` attributes (`browser_audit.py`). Exposes `fetch_security_headers` and `search_policy_memory` via `FastMCP` (`server.py`).
- **Observability (`src/auditflow/observability/tracer.py`)**: Tracks per-node token usage, estimated cost (USD), and latency (ms) in `node_traces`, with native **LangSmith** environment wiring (`LANGSMITH_TRACING=true`).
- **Stateless HITL Web UI (`src/auditflow/api/app.py`)**: Light-themed FastAPI dashboard with `POST /audits/start`, `POST /audits/{thread_id}/decision`, `GET /audits/{thread_id}/report` (with DB-backed `report_md` fallback for ephemeral containers), and `GET /health`.

---

## Verified Benchmarks & Checks

| Check | Scope | Observed Result |
| :--- | :--- | :--- |
| **Unit Tests** (`pytest -v`) | Memory store, FTS5, HTML parser, guardrails, recall metric | **3 passed** |
| **Linter** (`ruff check src tests evals`) | `src/`, `tests/`, `evals/` | **All checks passed** |
| **Gold + LLM-as-Judge Evals** (`python -m evals.run_evals`) | `case_missing_headers_http_form` | `guardrail_passed: true`, Faithfulness `5/5`, Remediation `5/5`, Recall `0.333`, `$0.000216`, `5431 ms` |
| **Gold + LLM-as-Judge Evals** (`python -m evals.run_evals`) | `case_secure_headers_privacy` | `guardrail_passed: true`, Faithfulness `5/5`, Remediation `5/5`, Recall `0.5`, `$0.000139`, `1816 ms` |
| **Live E2E API Flow** (`https://example.com`) | `start` -> `decision(approved)` -> stateless `report` | `200 awaiting_signoff` -> `200 approved` -> `200` (`808` bytes Markdown) |

---

## Quickstart (Local)

```bash
# 1. Install dependencies
uv sync --extra dev

# 2. Configure environment
cp .env.example .env
# Set GEMINI_API_KEY (or store via `uv run auditflow set-api-secret GEMINI_API_KEY`)

# 3. Initialize database
uv run auditflow init-db

# 4. Run tests & linter
uv run pytest -v
uv run ruff check src tests evals

# 5. Start the HITL dashboard (http://127.0.0.1:8000)
uv run auditflow serve
```

### Optional: PostgreSQL + `pgvector`
```bash
docker compose up -d
# Set DATABASE_URL=postgresql://auditflow:auditflow_dev_password@localhost:5432/auditflow in .env
uv run auditflow init-db
```

### Optional: MCP Server & Gold Evals
```bash
# Run FastMCP stdio tool server
uv run auditflow mcp

# Run gold-dataset + LLM-as-judge evaluation suite
uv run python -m evals.run_evals
```

---

## Deployment (Railway Serverless)

Configured via `Dockerfile` (`python:3.12-slim` + `libatomic1` + Playwright Chromium) and `railway.json` (`sleepApplication: true` for scale-to-sleep when idle).

```bash
railway login
railway up --service auditflow
```

> **Note:** When `DATABASE_URL` is unset, Railway runs in stateless mode using ephemeral SQLite. Add a PostgreSQL (`pgvector`) service and set `DATABASE_URL` to persist audit history across container sleeps and redeploys.
