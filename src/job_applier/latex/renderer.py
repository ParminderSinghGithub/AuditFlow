"""Render tailored src/projects.tex and src/skills.tex into an isolated build directory."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Literal

from job_applier.latex.parser import ProjectBlock

AchievementVariant = Literal["unvibecode", "jee_advanced"]

_NASA_ACHIEVEMENT = (
    r"\resumeItem{\textbf{NASA Space Apps Challenge 2025 – Global Nominee:} "
    r"Built \textbf{WeatherScope}, selected among 1,290+ Global Nominees from 11,500+ submissions worldwide. | "
    r"\href{https://github.com/ParminderSinghGithub/WeatherScope-CloudCommanders}{Github}}"
)
_GATE_ACHIEVEMENT = (
    r"\resumeItem{\textbf{GATE 2026 (Data Science \& Artificial Intelligence):} "
    r"Secured All India Rank (AIR) 348.}"
)
_UNVIBECODE_ACHIEVEMENT = (
    r"\resumeItem{\textbf{UnvibeCode Engineering Challenge 2026 – Top 100 Merit Recognition:} "
    r"Secured \textbf{Overall Rank 63} in Cohort 3 for technical investigation and open-source feedback.}"
)
_JEE_ACHIEVEMENT = (
    r"\resumeItem{\textbf{JEE Advanced 2022:} "
    r"Qualified India's national-level engineering entrance examination.}"
)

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
    min_skills_per_line: int = 5,
) -> list[str]:
    """Validate skills category lines: each line single-line, dense enough, zero duplicates/filler/fabrication."""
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

        if len(tokens) < min_skills_per_line:
            errors.append(
                f"Skill category line {idx} has only {len(tokens)} skills; include at least {min_skills_per_line} verified skills to fill horizontal width."
            )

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
    return validate_skills_block([skills_line], whitelist=whitelist, min_skills_per_line=1)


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


def render_achievements_tex(variant: AchievementVariant = "unvibecode") -> str:
    """Render src/achievements.tex keeping NASA & GATE fixed and switching UnvibeCode vs JEE Advanced."""
    third = _UNVIBECODE_ACHIEVEMENT if variant == "unvibecode" else _JEE_ACHIEVEMENT
    return (
        "%-----------ACHIEVEMENTS-----------%\n"
        "\\section{Achievements}\n\n"
        "\\resumeItemListStart\n\n"
        f"{_NASA_ACHIEVEMENT}\n"
        f"{third}\n"
        f"{_GATE_ACHIEVEMENT}\n\n"
        "\\resumeItemListEnd\n"
    )


def prepare_build_dir(
    master_dir: Path,
    build_dir: Path,
    selected_projects: list[ProjectBlock],
    skills_categories: list[str],
    achievement_variant: AchievementVariant = "unvibecode",
) -> Path:
    """Copy master LaTeX project to build_dir and write tailored projects.tex, skills.tex & achievements.tex."""
    if len(selected_projects) != 3:
        raise ValueError(f"Expected exactly 3 selected projects, got {len(selected_projects)}.")

    if build_dir.exists():
        shutil.rmtree(build_dir)
    shutil.copytree(master_dir, build_dir)

    src_dir = build_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "projects.tex").write_text(render_projects_tex(selected_projects), encoding="utf-8")
    (src_dir / "skills.tex").write_text(render_skills_tex(skills_categories), encoding="utf-8")
    (src_dir / "achievements.tex").write_text(
        render_achievements_tex(achievement_variant), encoding="utf-8"
    )
    return build_dir
