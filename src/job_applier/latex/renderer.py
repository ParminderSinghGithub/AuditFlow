"""Render tailored src/projects.tex and src/skills.tex into an isolated build directory."""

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


def validate_skills_block(
    skills_categories: list[str],
    whitelist: set[str] | None = None,
) -> list[str]:
    """Validate skills category lines: each line single-line, zero duplicates, zero filler, zero fabrication."""
    errors: list[str] = []
    if not skills_categories:
        return ["skills.tex has no skill category lines."]

    seen: set[str] = set()
    for idx, raw_line in enumerate(skills_categories, start=1):
        line = raw_line.strip()
        if not line:
            errors.append(f"Skill category line {idx} is empty.")
            continue
        if "\n" in line or "\r" in line:
            errors.append(f"Skill category line {idx} must be a single line (no newlines).")

        # Extract skill list after ':'
        if ":" in line:
            _, rhs = line.split(":", 1)
        else:
            rhs = line

        cleaned = re.sub(r"\\[A-Za-z]+\*?\{([^}]*)\}", r"\1", rhs)
        cleaned = re.sub(r"\\[A-Za-z]+\*?", " ", cleaned)
        tokens = [tok.strip(" .:;{}|\\") for tok in re.split(r"[,|•;]", cleaned)]
        tokens = [t for t in tokens if t]

        for tok in tokens:
            norm = tok.lower()
            if norm in seen:
                errors.append(f"Duplicate skill detected: '{tok}'.")
            seen.add(norm)
            if norm in BANNED_FILLER_SKILLS:
                errors.append(f"Generic filler skill banned: '{tok}'.")
            if whitelist and norm not in whitelist:
                errors.append(f"Unverified/fabricated skill not in whitelist: '{tok}'.")

    return errors


def validate_skills_line(skills_line: str, whitelist: set[str] | None = None) -> list[str]:
    """Backward-compatible single-line validator."""
    if "\n" in skills_line.strip() or "\r" in skills_line.strip():
        return ["skills.tex must be a single line (no newlines)."]
    return validate_skills_block([skills_line], whitelist=whitelist)


def render_skills_tex(skills_categories: list[str]) -> str:
    """Wrap category lines into the master src/skills.tex LaTeX section."""
    formatted_lines = []
    for line in skills_categories:
        stripped = line.strip()
        if not stripped.endswith(r"\\"):
            stripped += r" \\"
        formatted_lines.append(stripped)

    body = "\n\n".join(formatted_lines)
    return (
        "\\section{Technical Skills}\n"
        "\\begin{itemize}[leftmargin=0.15in, label={}]\n"
        "\\small{\\item{\n\n"
        f"{body}\n\n"
        "}}\n"
        "\\end{itemize}\n"
    )


def render_projects_tex(selected_projects: list[ProjectBlock]) -> str:
    """Wrap 3 selected ProjectBlocks into the master src/projects.tex LaTeX section."""
    body = "\n\n".join(
        f"% ---- {p.title} (SWAP: {p.tags}) ----\n{p.raw_latex}"
        for p in selected_projects
    )
    return (
        "%-----------PROJECTS-----------%\n"
        "\\section{Projects}\n"
        "\\resumeSubHeadingListStart\n\n"
        f"{body}\n\n"
        "\\resumeSubHeadingListEnd\n"
    )


def prepare_build_dir(
    master_dir: Path,
    build_dir: Path,
    selected_projects: list[ProjectBlock],
    skills_categories: list[str],
) -> Path:
    """Copy master LaTeX project to build_dir and write tailored src/projects.tex & src/skills.tex."""
    if len(selected_projects) != 3:
        raise ValueError(f"Expected exactly 3 selected projects, got {len(selected_projects)}.")

    if build_dir.exists():
        shutil.rmtree(build_dir)
    shutil.copytree(master_dir, build_dir)

    src_dir = build_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "projects.tex").write_text(render_projects_tex(selected_projects), encoding="utf-8")
    (src_dir / "skills.tex").write_text(render_skills_tex(skills_categories), encoding="utf-8")
    return build_dir
