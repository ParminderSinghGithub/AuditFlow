# Job Applier Agent

Production-grade, Human-in-the-Loop (HITL) Job Discovery, LaTeX Resume Tailoring & Referral Automation Agent built with **LangGraph**.

## Core Capabilities
- **Official-First Job Routing**: Routes applications to official company career sites unless a posting explicitly specifies a Google Form, custom form, or direct email.
- **Deterministic LaTeX Resume Tailoring**: Selects the optimal 3-project combination from master `projects.tex`, generates a single-line `skills.tex`, compiles with `pdflatex`, and runs `pypdf` zero-fabrication + 1-page guardrails.
- **1-Click HITL Approval**: Pauses at LangGraph `interrupt()` checkpoints (persisted in SQLite) for human verification before any submission or outreach.
- **Observability & Evals**: Per-node token, cost, and latency tracing, plus a gold-dataset + LLM-as-judge evaluation suite.

## Quickstart (Phase 1 MVP)
```bash
uv sync --extra dev
cp .env.example .env
uv run pytest
```
