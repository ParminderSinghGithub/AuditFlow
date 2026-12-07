"""Unit tests for LaTeX parser and zero-fabrication skills guardrails."""

from pathlib import Path

from job_applier.latex.parser import load_skills_whitelist, parse_projects_tex
from job_applier.latex.renderer import render_achievements_tex, validate_skills_line


def test_parse_swap_projects_including_commented(tmp_path: Path) -> None:
    tex = """
\\section{Projects}
\\resumeSubHeadingListStart

% % ---- SpectralReader (SWAP: Production RAG / GenAI) ----
% \\resumeProjectHeading
% {\\textbf{SpectralReader} $|$ GitHub}{}

% ---- PaymentFlow (SWAP: Agentic AI / Backend) ----
\\resumeProjectHeading
{\\textbf{PaymentFlow} $|$ GitHub}{}

\\resumeSubHeadingListEnd
"""
    p = tmp_path / "projects.tex"
    p.write_text(tex, encoding="utf-8")

    blocks = parse_projects_tex(p)
    assert [b.project_id for b in blocks] == ["spectralreader", "paymentflow"]
    assert blocks[0].tags == "Production RAG / GenAI"
    assert "\\resumeProjectHeading" in blocks[0].raw_latex
    assert not blocks[0].raw_latex.startswith("%")


def test_parse_projects_with_markers(tmp_path: Path) -> None:
    tex = """
% PROJECT_ID: agent_rag
\\resumeProjectHeading{\\textbf{Agentic RAG}}{2025}

% PROJECT_ID: distributed_kv
\\resumeProjectHeading{\\textbf{Distributed KV Store}}{2024}
"""
    p = tmp_path / "projects.tex"
    p.write_text(tex, encoding="utf-8")

    blocks = parse_projects_tex(p)
    assert [b.project_id for b in blocks] == ["agent_rag", "distributed_kv"]
    assert "Agentic RAG" in blocks[0].title


def test_validate_skills_line_zero_fabrication(tmp_path: Path) -> None:
    wl_path = tmp_path / "skills_whitelist.txt"
    wl_path.write_text("Python\nLangGraph\nFastAPI\nSQLite\n", encoding="utf-8")
    whitelist = load_skills_whitelist(wl_path)

    valid_line = r"\textbf{Stack}: Python, LangGraph, FastAPI, SQLite"
    assert validate_skills_line(valid_line, whitelist=whitelist) == []

    # Rejects multiline
    assert any("single line" in e for e in validate_skills_line("Python,\nFastAPI", whitelist))
    # Rejects duplicates
    assert any("Duplicate" in e for e in validate_skills_line("Python, FastAPI, python", whitelist))
    # Rejects generic filler
    assert any("Generic filler" in e for e in validate_skills_line("Python, Teamwork", whitelist))
    # Rejects fabricated skill not in whitelist
    assert any("Unverified/fabricated" in e for e in validate_skills_line("Python, Rust", whitelist))


def test_render_achievements_switch() -> None:
    unvibe = render_achievements_tex("unvibecode")
    assert "NASA Space Apps Challenge 2025" in unvibe
    assert "GATE 2026" in unvibe
    assert "UnvibeCode Engineering Challenge 2026" in unvibe
    assert "JEE Advanced 2022" not in unvibe
    assert unvibe.index("UnvibeCode") < unvibe.index("GATE 2026")

    jee = render_achievements_tex("jee_advanced")
    assert "NASA Space Apps Challenge 2025" in jee
    assert "GATE 2026" in jee
    assert "JEE Advanced 2022" in jee
    assert "UnvibeCode Engineering Challenge 2026" not in jee
    assert jee.index("JEE Advanced 2022") < jee.index("GATE 2026")
