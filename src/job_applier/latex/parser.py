"""Parse master src/projects.tex (including commented SWAP blocks) and build skills whitelist."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_SWAP_HEADER_RE = re.compile(r"^\s*%\s*(?:%\s*)?----\s*(.+?)\s*\(SWAP:\s*(.+?)\)\s*----\s*$")
_PROJECT_MARKER_RE = re.compile(r"^\s*%\s*PROJECT_ID:\s*([A-Za-z0-9_\-]+)\s*$")
_HEADING_RE = re.compile(r"\\textbf\{([^}]+)\}")


@dataclass(frozen=True)
class ProjectBlock:
    """A single project entry extracted from master src/projects.tex."""

    project_id: str
    title: str
    tags: str
    raw_latex: str


def _uncomment_project_lines(lines: list[str]) -> str:
    """Strip single leading '% ' from commented-out project blocks."""
    cleaned: list[str] = []
    for line in lines:
        if line.startswith("% "):
            cleaned.append(line[2:])
        elif line == "%":
            cleaned.append("")
        else:
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def parse_projects_tex(projects_path: Path) -> list[ProjectBlock]:
    """Parse master projects.tex into discrete ProjectBlock items.

    Supports both:
    - `% ---- ProjectName (SWAP: tags) ----` (commented or uncommented)
    - `% PROJECT_ID: <id>` delimiters
    """
    text = projects_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    if any(_SWAP_HEADER_RE.match(line) for line in lines):
        blocks: list[ProjectBlock] = []
        current_name: str | None = None
        current_tags: str = ""
        buf: list[str] = []

        for line in lines:
            stripped = line.strip()
            if stripped in (r"\resumeSubHeadingListEnd", r"\end{document}"):
                break
            m = _SWAP_HEADER_RE.match(line)
            if m:
                if current_name is not None and buf:
                    raw = _uncomment_project_lines(buf)
                    blocks.append(
                        ProjectBlock(
                            project_id=_slugify(current_name),
                            title=current_name,
                            tags=current_tags,
                            raw_latex=raw,
                        )
                    )
                current_name = m.group(1).strip()
                current_tags = m.group(2).strip()
                buf = []
            elif current_name is not None:
                buf.append(line)

        if current_name is not None and buf:
            raw = _uncomment_project_lines(buf)
            blocks.append(
                ProjectBlock(
                    project_id=_slugify(current_name),
                    title=current_name,
                    tags=current_tags,
                    raw_latex=raw,
                )
            )
        return blocks

    if any(_PROJECT_MARKER_RE.match(line) for line in lines):
        blocks = []
        current_id: str | None = None
        buf = []
        for line in lines:
            m = _PROJECT_MARKER_RE.match(line)
            if m:
                if current_id is not None and buf:
                    raw = "\n".join(buf).strip()
                    blocks.append(ProjectBlock(current_id, _extract_title(raw, current_id), "", raw))
                current_id = m.group(1)
                buf = []
            elif current_id is not None:
                buf.append(line)
        if current_id is not None and buf:
            raw = "\n".join(buf).strip()
            blocks.append(ProjectBlock(current_id, _extract_title(raw, current_id), "", raw))
        return blocks

    return []


def _extract_title(raw_latex: str, fallback: str) -> str:
    m = _HEADING_RE.search(raw_latex)
    return m.group(1).strip() if m else fallback


def load_skills_whitelist(whitelist_path: Path) -> set[str]:
    """Load canonical allowed skills (normalized lowercase) from JSON or TXT."""
    if not whitelist_path.exists():
        return set()
    if whitelist_path.suffix == ".json":
        data = json.loads(whitelist_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(item).strip().lower() for item in data if str(item).strip()}
    return {
        line.strip().lower()
        for line in whitelist_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def build_whitelist_from_master(master_dir: Path) -> list[str]:
    """Extract canonical allowed skills from master src/skills.tex and src/projects.tex."""
    found: dict[str, str] = {}

    skills_tex = master_dir / "src" / "skills.tex"
    if skills_tex.exists():
        for raw_line in skills_tex.read_text(encoding="utf-8").splitlines():
            line = raw_line.lstrip("% ").strip()
            if not line.startswith(r"\textbf{") or ":" not in line:
                continue
            _, rhs = line.split(":", 1)
            cleaned = re.sub(r"\\[A-Za-z]+\*?\{([^}]*)\}", r"\1", rhs)
            cleaned = re.sub(r"\\[A-Za-z]+\*?", " ", cleaned)
            for tok in re.split(r"[,|•;]", cleaned):
                tok = tok.strip(" .:;{}|\\")
                if tok:
                    found.setdefault(tok.lower(), tok)

    projects_tex = master_dir / "src" / "projects.tex"
    if projects_tex.exists():
        for block in parse_projects_tex(projects_tex):
            m = re.search(r"\\resumeItem\{([^}]+)\}", block.raw_latex)
            if m:
                for tok in re.split(r"[,|•;]", m.group(1)):
                    tok = tok.strip(" .:;{}|\\")
                    if tok and len(tok) < 40:
                        found.setdefault(tok.lower(), tok)

    return sorted(found.values(), key=str.lower)
