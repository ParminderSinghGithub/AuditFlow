"""RFC-2822 .eml email draft generator with tailored PDF attachment."""

from __future__ import annotations

from email.message import EmailMessage
from pathlib import Path


def save_eml_draft(
    to_email: str,
    subject: str,
    body: str,
    attachment_path: Path | None,
    out_path: Path,
) -> Path:
    """Write a ready-to-send .eml draft (with PDF attached if present) to out_path."""
    msg = EmailMessage()
    msg["To"] = to_email
    msg["Subject"] = subject
    msg["X-Unsent"] = "1"
    msg.set_content(body)

    if attachment_path and attachment_path.exists():
        msg.add_attachment(
            attachment_path.read_bytes(),
            maintype="application",
            subtype="pdf",
            filename=attachment_path.name,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(msg.as_bytes())
    return out_path
