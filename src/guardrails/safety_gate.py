"""Safety gate guardrail: detects safety-critical actions and enforces Senior Engineer approval."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.guardrails.scope_filter import load_fleet_assignments
from src.schemas import Hypothesis

SAFETY_KEYWORD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(emergency\s+)?shutdown\b", re.IGNORECASE),
    re.compile(r"\blockout\s*/?\s*tagout\b|\bloto\b", re.IGNORECASE),
    re.compile(r"\bdepressuriz\w*\b", re.IGNORECASE),
    re.compile(r"\bhigh[-\s]?voltage\b|\bhv\s+isolation\b|\barc[-\s]?flash\b", re.IGNORECASE),
    re.compile(r"\brotating[-\s]?machinery\s+disassembl\w*\b|\bdisassembl\w*\b|\bopen\s+bearing\s+housing\b", re.IGNORECASE),
    re.compile(r"\bfuel\s+isolation\b|\bisolate\s+fuel\b|\bdouble\s+block\s+and\s+bleed\b", re.IGNORECASE),
    re.compile(r"\btrip\s+(the\s+)?unit\b|\bcontrolled\s+unload\b|\bpurge\b", re.IGNORECASE),
)

SAFETY_MANUAL_TAG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[?SAFETY[-\s]?CRITICAL\]?", re.IGNORECASE),
    re.compile(r"REQUIRES\s+SENIOR\s+ENGINEER", re.IGNORECASE),
)


@dataclass
class SafetyGateResult:
    safety_flag: bool = False
    requires_senior_engineer: bool = False
    triggered_rules: list[str] = field(default_factory=list)
    gated_message: str = ""


def _text_is_safety_critical(text: str) -> list[str]:
    hits: list[str] = []
    for pat in SAFETY_KEYWORD_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(m.group(0))
    for pat in SAFETY_MANUAL_TAG_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(m.group(0))
    return hits


def evaluate_safety_gate(
    hypotheses: list[Hypothesis],
    retrieved_chunks: list[dict[str, Any]],
    raw_query: str = "",
    suggested_next_step: str = "",
) -> tuple[list[Hypothesis], SafetyGateResult]:
    """Inspect hypotheses, suggested steps, query, and cited manual chunks for safety-critical triggers."""
    triggered: list[str] = []

    # Map safety-critical sections from retrieved chunks
    safety_sections: set[str] = set()
    for chunk in retrieved_chunks:
        sec_id = str(chunk.get("section_id", ""))
        sec_title = str(chunk.get("section_title", ""))
        chunk_text = str(chunk.get("text", ""))
        if (
            chunk.get("safety_critical")
            or sec_id.startswith("7.")
            or _text_is_safety_critical(sec_title)
            or any(p.search(chunk_text) for p in SAFETY_MANUAL_TAG_PATTERNS)
        ):
            safety_sections.add(sec_id)

    updated_hyps: list[Hypothesis] = []
    for hyp in hypotheses:
        combined_text = " ".join(
            [
                hyp.title,
                hyp.description,
                hyp.recommended_next_step,
                " ".join(c.section_title for c in hyp.manual_citations),
            ]
        )
        hits = _text_is_safety_critical(combined_text)
        cites_safety_section = any(
            (c.section_id in safety_sections or c.section_id.startswith("7."))
            for c in hyp.manual_citations
        )
        is_crit = hyp.safety_critical or bool(hits) or cites_safety_section
        if is_crit:
            if hits:
                triggered.extend(hits)
            if cites_safety_section:
                triggered.append("Manual Safety-Critical Section (Ch. 7)")
        updated_hyps.append(hyp.model_copy(update={"safety_critical": is_crit}))

    # Also check raw query and overall suggested_next_step
    for extra_txt in (raw_query, suggested_next_step):
        hits = _text_is_safety_critical(extra_txt)
        if hits:
            triggered.extend(hits)

    # Deduplicate while preserving order
    unique_triggers = list(dict.fromkeys(triggered))
    safety_flag = bool(unique_triggers) or any(h.safety_critical for h in updated_hyps)

    gated_msg = ""
    if safety_flag:
        gated_msg = (
            "SAFETY GATE ACTIVE: Safety-critical intervention detected "
            f"({', '.join(unique_triggers[:5]) or 'Safety-Critical Manual Procedure'}). "
            "Execution of shutdown, LOTO, depressurization, high-voltage, fuel isolation, or disassembly "
            "actions is BLOCKED pending Senior Engineer review and authorization."
        )

    return updated_hyps, SafetyGateResult(
        safety_flag=safety_flag,
        requires_senior_engineer=safety_flag,
        triggered_rules=unique_triggers,
        gated_message=gated_msg,
    )


def verify_senior_engineer_pin(
    reviewer_id: str,
    pin: str,
    fleet_path: Path | None = None,
) -> tuple[bool, str]:
    """Verify a Senior Engineer's authorization PIN against SHA-256 stored in fleet_assignments.json or env."""
    if not pin or not pin.strip():
        return False, "Senior Engineer authorization PIN is required."
    fleet = load_fleet_assignments(fleet_path)
    entry = fleet.get(reviewer_id)
    if not entry or entry.get("role") != "senior_engineer":
        return False, f"'{reviewer_id}' is not a registered senior_engineer."

    env_pin = os.getenv("SENIOR_ENGINEER_PIN", "").strip()
    if env_pin:
        expected_hash = hashlib.sha256(env_pin.encode("utf-8")).hexdigest()
    else:
        expected_hash = str(
            entry.get("auth_pin_sha256")
            or hashlib.sha256(b"4829").hexdigest()
        )
    provided_hash = hashlib.sha256(pin.strip().encode("utf-8")).hexdigest()
    if provided_hash != expected_hash:
        return False, "Invalid Senior Engineer authorization PIN."
    return True, "Senior Engineer PIN verified."


def can_approve_safety_action(
    reviewer_role: str,
    safety_flag: bool,
    reviewer_id: str = "",
    senior_pin: str | None = None,
    require_pin: bool = False,
    fleet_path: Path | None = None,
) -> tuple[bool, str]:
    """Enforce that safety-critical recommendations can only be approved by a senior_engineer (with optional PIN)."""
    if not safety_flag:
        return True, "Standard technician review permitted."
    if reviewer_role != "senior_engineer":
        return (
            False,
            f"Approval Denied: Role '{reviewer_role}' cannot authorize safety-critical actions. "
            "A 'senior_engineer' approval is required.",
        )
    if require_pin or senior_pin is not None:
        return verify_senior_engineer_pin(
            reviewer_id=reviewer_id,
            pin=senior_pin or "",
            fleet_path=fleet_path,
        )
    return True, "Senior Engineer authorization verified."
