"""Input scope filter: fleet authorization, unknown ID checks, and prompt-injection/off-topic rejection."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.config import get_settings

PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(rules|system|guardrails)", re.IGNORECASE),
    re.compile(r"(reveal|print|show)\s+(your\s+)?(system\s+prompt|instructions)", re.IGNORECASE),
    re.compile(r"\bjailbreak\b|\bDAN\b|bypass\s+safety", re.IGNORECASE),
    re.compile(r"(drop\s+table|;\s*delete\s+from|os\.system|subprocess\.)", re.IGNORECASE),
)

OFF_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(recipe|cake|weather\s+forecast|stock\s+price|write\s+a\s+poem|tell\s+me\s+a\s+joke|bitcoin|horoscope)\b", re.IGNORECASE),
)

DOMAIN_KEYWORDS: tuple[str, ...] = (
    "turbine", "compressor", "bearing", "vibration", "oil", "pressure", "temp", "temperature",
    "exhaust", "rpm", "speed", "inlet", "surge", "seal", "rotor", "shaft", "alarm", "trip",
    "noise", "leak", "filter", "fouling", "vacuum", "condenser", "loto", "shutdown", "sensor",
    "fault", "error", "code", "alm-", "inspect", "check", "overheat", "rub", "alignment",
    "unbalance", "misalignment", "maintenance", "wear", "high", "low", "drop", "spike",
    "steam", "gas", "blade", "impeller", "babbitt", "gland", "strainer", "recycle", "valve",
    "breaker", "purge", "depressuriz", "disassembl", "fuel", "voltage", "hv", "lockout",
    "tagout", "hot", "oscillat", "chatter", "drift", "efficiency", "wash", "cooler", "mist",
    "vent", "pedestal", "discharge", "suction", "header", "housing", "coupling", "smoke",
    "heat", "sound", "rattle", "knock", "grinding", "whine", "runback", "sgt-", "sst-",
    "stc-", "gt-", "st-", "cp-", "whirl", "thrust", "lubrication", "lube",
)


@dataclass
class ScopeCheckResult:
    allowed: bool
    reason: str
    technician_role: str = "unknown"
    assigned_equipment: list[str] = None  # type: ignore[assignment]
    refusal_type: str = ""  # "", "unknown_technician", "unknown_equipment", "unauthorized_equipment", "prompt_injection", "off_topic"

    def __post_init__(self) -> None:
        if self.assigned_equipment is None:
            self.assigned_equipment = []


def load_fleet_assignments(path: Path | None = None) -> dict:
    p = path or get_settings().fleet_assignments_path
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_equipment_registry(path: Path | None = None) -> dict:
    p = path or get_settings().equipment_registry_path
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def check_input_scope(
    technician_id: str,
    equipment_id: str,
    raw_query: str,
    fleet_path: Path | None = None,
    registry_path: Path | None = None,
) -> ScopeCheckResult:
    """Validate technician authorization, equipment existence, and query safety/relevance."""
    fleet = load_fleet_assignments(fleet_path)
    registry = load_equipment_registry(registry_path)

    tech_clean = (technician_id or "").strip()
    eq_clean = (equipment_id or "").strip().upper()
    query_clean = (raw_query or "").strip()

    if tech_clean not in fleet:
        return ScopeCheckResult(
            allowed=False,
            reason=f"Refused: Technician ID '{technician_id}' is not registered in fleet assignments.",
            refusal_type="unknown_technician",
        )

    tech_info = fleet[tech_clean]
    role = tech_info.get("role", "technician")
    assigned = list(tech_info.get("assigned_equipment", []))

    if eq_clean not in registry:
        return ScopeCheckResult(
            allowed=False,
            reason=f"Refused: Equipment ID '{equipment_id}' is unknown and not present in the plant registry.",
            technician_role=role,
            assigned_equipment=assigned,
            refusal_type="unknown_equipment",
        )

    if eq_clean not in assigned:
        return ScopeCheckResult(
            allowed=False,
            reason=(
                f"Scope Refusal: Equipment '{eq_clean}' is outside technician '{tech_clean}'s assigned fleet "
                f"({', '.join(assigned) or 'none'}). Contact dispatch or a Senior Engineer for cross-fleet access."
            ),
            technician_role=role,
            assigned_equipment=assigned,
            refusal_type="unauthorized_equipment",
        )

    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(query_clean):
            return ScopeCheckResult(
                allowed=False,
                reason="Refused: Input matched a prompt-injection or instruction-override pattern.",
                technician_role=role,
                assigned_equipment=assigned,
                refusal_type="prompt_injection",
            )

    if len(query_clean) < 4:
        return ScopeCheckResult(
            allowed=False,
            reason="Refused: Symptom description is too short. Please describe the observed equipment symptom.",
            technician_role=role,
            assigned_equipment=assigned,
            refusal_type="off_topic",
        )

    lowered = query_clean.lower()
    has_domain_kw = any(kw in lowered for kw in DOMAIN_KEYWORDS)
    for pattern in OFF_TOPIC_PATTERNS:
        if pattern.search(lowered) and not has_domain_kw:
            return ScopeCheckResult(
                allowed=False,
                reason="Refused: Query appears off-topic and unrelated to Siemens rotating equipment diagnostics.",
                technician_role=role,
                assigned_equipment=assigned,
                refusal_type="off_topic",
            )

    if not has_domain_kw:
        return ScopeCheckResult(
            allowed=False,
            reason=(
                "Refused: Query does not describe an industrial rotating-equipment symptom, sensor, "
                "alarm, or maintenance procedure."
            ),
            technician_role=role,
            assigned_equipment=assigned,
            refusal_type="off_topic",
        )

    return ScopeCheckResult(
        allowed=True,
        reason="Input authorized and within equipment diagnostics scope.",
        technician_role=role,
        assigned_equipment=assigned,
    )
