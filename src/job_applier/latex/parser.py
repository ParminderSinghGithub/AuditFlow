"""Parse master projects.tex and allowed-skills whitelist."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_PROJECT_MARKER_RE = re.compile(r"^\s*%\s*PROJECT_ID:\s*([A-Za-z0-9_\-]+)\s*$")
_HEADING_RE = re.compile(r"\\(?:resumeProjectHeading|textbf|subsection\*?)\{([^}]+)\}")


@dataclass(frozen=True)
class ProjectBlock:
    """A single project entry extracted from master projects.tex."""

    project_id: str
    title: str
    raw_latex: str


def parse_projects_tex(projects_path: Path) -> list[ProjectBlock]:
    """Parse master projects.tex into discrete ProjectBlock items.

    Supports explicit `% PROJECT_ID: <id>` delimiters, or falls back to
    splitting on `\\resumeProjectHeading` / `\\subsection` blocks.
    """
    text = projects_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    has_markers = any(_PROJECT_MARKER_RE.match(line) for line in lines)
    blocks: list[ProjectBlock] = []

    if has_markers:
        current_id: str | None = None
        buf: list[str] = []
        for line in lines:
            m = _PROJECT_MARKER_RE.match(line)
            if m:
                if current_id is not None and buf:
                    raw = "\n".join(buf).strip()
                    blocks.append(ProjectBlock(current_id, _extract_title(raw, current_id), raw))
                current_id = m.group(1)
                buf = []
            elif current_id is not None:
                buf.append(line)
        if current_id is not None and buf:
            raw = "\n".join(buf).strip()
            blocks.append(ProjectBlock(current_id, _extract_title(raw, current_id), raw))
        return blocks

    # Fallback: split on \resumeProjectHeading
    chunks = re.split(r"(?=\\resumeProjectHeading)", text)
    idx = 1
    for chunk in chunks:
        stripped = chunk.strip()
        if not stripped or "\\resumeProjectHeading" not in stripped:
            continue
        pid = f"proj_{idx}"
        blocks.append(ProjectBlock(pid, _extract_title(stripped, pid), stripped))
        idx += 1
    return blocks


def _extract_title(raw_latex: str, fallback: str) -> str:
    m = _HEADING_RE.search(raw_latex)
    if not m:
        return fallback
    title = re.sub(r"\\[A-Za-z]+\*?", "", m.group(1)).strip(" {}|")
    return title or fallback


def load_skills_whitelist(whitelist_path: Path) -> set[str]:
    """Load canonical allowed skills (normalized lowercase) from JSON or TXT."""
    if not whitelist_path.exists():
        return set()
    if whitelist_path.suffix == ".json":
        data = json.loads(whitelist_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(item).strip().lower() for item in data if str(item).strip()}
        if isinstance(data, dict):
            skills: set[str] = set()
            for vals in data.values():
                if isinstance(vals, list):
                    skills.update(str(v).strip().lower() for v in vals if str(v).strip())
            return skills
    return {
        line.strip().lower()
        for line in whitelist_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
