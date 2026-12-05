"""Compile LaTeX resume with pdflatex and run pypdf zero-fabrication guardrails."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from job_applier.latex.parser import ProjectBlock
from job_applier.latex.renderer import validate_skills_block


@dataclass
class CompileGuardrailResult:
    """Outcome of pdflatex compilation and pypdf verification."""

    pdf_path: Path | None
    extracted_text: str
    page_count: int
    guardrail_passed: bool
    errors: list[str]


def compile_and_verify(
    build_dir: Path,
    main_tex_name: str,
    selected_projects: list[ProjectBlock],
    skills_categories: list[str],
    whitelist: set[str] | None = None,
    pdflatex_bin: str = "pdflatex",
) -> CompileGuardrailResult:
    """Run pdflatex and verify 1-page limit, project presence, and zero skill fabrication."""
    errors = validate_skills_block(skills_categories, whitelist=whitelist)
    main_tex = build_dir / main_tex_name
    if not main_tex.exists():
        errors.append(f"Master template not found: {main_tex}")
        return CompileGuardrailResult(None, "", 0, False, errors)

    env = os.environ.copy()
    pdflatex_parent = str(Path(pdflatex_bin).parent)
    path_parts = [
        p for p in env.get("PATH", "").split(os.pathsep) if p and Path(p).is_dir()
    ]
    if pdflatex_parent and Path(pdflatex_parent).is_dir() and pdflatex_parent not in path_parts:
        path_parts.insert(0, pdflatex_parent)
    env["PATH"] = os.pathsep.join(path_parts)

    cmd = [
        pdflatex_bin,
        "-interaction=nonstopmode",
        "-halt-on-error",
        main_tex_name,
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=build_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except FileNotFoundError:
        errors.append(f"pdflatex binary not found: '{pdflatex_bin}'.")
        return CompileGuardrailResult(None, "", 0, False, errors)
    except subprocess.TimeoutExpired:
        errors.append("pdflatex timed out after 45s.")
        return CompileGuardrailResult(None, "", 0, False, errors)

    pdf_path = build_dir / f"{main_tex.stem}.pdf"
    if proc.returncode != 0 or not pdf_path.exists():
        tail = (proc.stdout or proc.stderr or "")[-600:]
        errors.append(f"pdflatex failed (code {proc.returncode}): {tail}")
        return CompileGuardrailResult(None, "", 0, False, errors)

    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    if page_count != 1:
        errors.append(f"Resume must be exactly 1 page, got {page_count} pages.")

    lower_text = extracted_text.lower()
    for proj in selected_projects:
        # Check first 4 significant words of project title appear in PDF
        words = [w for w in proj.title.lower().split() if len(w) > 2][:4]
        if words and not all(w in lower_text for w in words):
            errors.append(f"Selected project '{proj.title}' missing from compiled PDF text.")

    return CompileGuardrailResult(
        pdf_path=pdf_path,
        extracted_text=extracted_text,
        page_count=page_count,
        guardrail_passed=len(errors) == 0,
        errors=errors,
    )
