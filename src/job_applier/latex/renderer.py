"""Render tailored projects.tex and single-line skills.tex into an isolated build directory."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from job_applier.latex.parser import ProjectBlock

BANNED_FILLER_SKILLS = {
    "problem solving",
    "communication",
    "teamwork",
    "team player",
    "leadership",
    "hardworking",
    "fast learner",
    "self-motivated",
    "time management",
    "critical thinking",
    "adaptability",
    "detail-oriented",
}


def validate_skills_line(
    skills_line: str,
    whitelist: set[str] | None = None,
) -> list[str]:
    """Validate that skills.tex is single-line, duplicate-free, filler-free, and grounded."""
    errors: list[str] = []
    if not skills_line or not skills_line.strip():
        return ["skills.tex is empty."]
    if "\n" in skills_line.strip() or "\r" in skills_line.strip():
        errors.append("skills.tex must be a single line (no newlines).")

    # Extract individual skill tokens from LaTeX line (strip commands like \textbf{...}:)
    cleaned = re.sub(r"\\[A-Za-z]+\*?\{([^}]*)\}", r"\1", skills_line)
    cleaned = re.sub(r"\\[A-Za-z]+\*?", " ", cleaned)
    tokens = [
        tok.strip(" .:;{}|")
        for tok in re.split(r"[,|•/]", cleaned)
        if tok.strip(" .:;{}|")
    ]

    seen: set[str] = set()
    for tok in tokens:
        norm = tok.lower()
        # Skip category labels like "Languages" or "Frameworks" if followed by colon in original
        if f"{tok}:" in skills_line or f"{tok}}}" in skills_line and ":" in skills_line:
            continue
        if norm in seen:
            errors.append(f"Duplicate skill detected: '{tok}'.")
        seen.add(norm)
        if norm in BANNED_FILLER_SKILLS:
            errors.append(f"Generic filler skill banned: '{tok}'.")
        if whitelist and norm not in whitelist:
            errors.append(f"Unverified/fabricated skill not in whitelist: '{tok}'.")

    return errors


def prepare_build_dir(
    master_dir: Path,
    build_dir: Path,
    selected_projects: list[ProjectBlock],
    skills_line: str,
) -> Path:
    """Copy master LaTeX project to build_dir and write tailored projects.tex & skills.tex."""
    if len(selected_projects) != 3:
        raise ValueError(f"Expected exactly 3 selected projects, got {len(selected_projects)}.")

    if build_dir.exists():
        shutil.rmtree(build_dir)
    shutil.copytree(master_dir, build_dir)

    projects_content = "\n\n".join(p.raw_latex for p in selected_projects) + "\n"
    (build_dir / "projects.tex").write_text(projects_content, encoding="utf-8")
    (build_dir / "skills.tex").write_text(skills_line.strip() + "\n", encoding="utf-8")
    return build_dir
