"""Deterministic zero-hallucination guardrails for AuditFlow findings."""

from __future__ import annotations

import json
from typing import Any


def verify_evidence_guardrail(
    findings: list[dict[str, Any]],
    evidence: dict[str, Any],
    valid_control_ids: set[str],
) -> list[str]:
    """Verify every finding cites a real control_id and grounded evidence from the captured target."""
    errors: list[str] = []
    if not findings:
        return ["At least 1 grounded finding or compliance check result is required."]

    evidence_blob = json.dumps(evidence).lower()
    sec_headers = {k.lower(): str(v).lower() for k, v in (evidence.get("security_headers") or {}).items()}

    for idx, f in enumerate(findings, start=1):
        cid = str(f.get("control_id", "")).strip()
        if cid not in valid_control_ids:
            errors.append(
                f"Finding {idx} cites unknown control_id '{cid}'. Allowed: {sorted(valid_control_ids)}"
            )

        quote = str(f.get("evidence_quote", "")).strip().lower()
        if not quote or len(quote) < 4:
            errors.append(f"Finding {idx} ({cid}) is missing a concrete evidence_quote.")
            continue

        # Check that key tokens from evidence_quote actually exist in the captured evidence
        key_tokens = [tok for tok in quote.replace(":", " ").replace("=", " ").split() if len(tok) >= 4]
        if not key_tokens:
            continue
        matched = sum(1 for tok in key_tokens if tok in evidence_blob or tok in sec_headers)
        if matched == 0:
            errors.append(
                f"Finding {idx} ({cid}) evidence_quote '{f.get('evidence_quote')}' could not be grounded in captured evidence."
            )

    return errors
