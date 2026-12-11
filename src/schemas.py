"""Pydantic v2 domain models and strict citation validation schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class Equipment(BaseModel):
    """Registered industrial equipment metadata."""

    equipment_id: str = Field(..., min_length=2)
    model: str = Field(..., min_length=2)
    type: str = Field(..., min_length=2)
    location: str = Field(..., min_length=2)
    install_date: str = Field(..., min_length=4)
    status: str = Field(default="Unknown")


class ManualCitation(BaseModel):
    """Verified citation pointing to an equipment manual section and page."""

    source_file: str = Field(..., min_length=1)
    section_id: str = Field(..., min_length=1)
    section_title: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)

    @field_validator("source_file", "section_id", "section_title")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Citation text fields must be non-empty.")
        return v.strip()


class SensorEvidence(BaseModel):
    """Verified telemetry evidence linking a sensor reading and threshold."""

    sensor: str = Field(..., min_length=1)
    value: float
    unit: str = Field(..., min_length=1)
    timestamp: str = Field(..., min_length=1)
    threshold: str = Field(..., min_length=1)
    status: Literal["normal", "warning", "critical"]
    trend: Literal["rising", "falling", "stable", "oscillating"] = "stable"

    @field_validator("sensor", "unit", "timestamp", "threshold")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("SensorEvidence fields must be non-empty.")
        return v.strip()


class Hypothesis(BaseModel):
    """A ranked diagnostic hypothesis backed by both manual and sensor citations."""

    rank: int = Field(..., ge=1)
    title: str = Field(..., min_length=3)
    description: str = Field(..., min_length=10)
    confidence: float = Field(..., ge=0.0, le=1.0)
    manual_citations: list[ManualCitation] = Field(..., min_length=1)
    sensor_evidence: list[SensorEvidence] = Field(..., min_length=1)
    related_history: list[str] = Field(default_factory=list)
    recommended_next_step: str = Field(..., min_length=5)
    safety_critical: bool = False


class DiagnosticReport(BaseModel):
    """Final typed diagnostic output returned by the troubleshooting agent."""

    report_id: str = Field(default_factory=lambda: f"DIAG-{uuid4().hex[:8].upper()}")
    technician_id: str = Field(..., min_length=1)
    equipment: Equipment
    symptom: str = Field(..., min_length=3)
    hypotheses: list[Hypothesis] = Field(..., min_length=1)
    suggested_next_step: str = Field(..., min_length=5)
    safety_flag: bool = False
    requires_senior_engineer: bool = False
    review_status: Literal[
        "pending_review",
        "approved",
        "rejected",
        "needs_more_info",
        "refused_scope",
        "blocked_safety",
    ] = "pending_review"
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    disclaimers: list[str] = Field(
        default_factory=lambda: [
            "Advisory diagnostic output only. Technician verification required prior to field intervention.",
            "All safety-critical actions require Senior Engineer approval and formal Lockout/Tagout (LOTO).",
        ]
    )

    @model_validator(mode="after")
    def _enforce_sorted_and_safety(self) -> "DiagnosticReport":
        # Sort hypotheses by confidence descending, then rank ascending, and normalize ranks
        sorted_hyps = sorted(
            self.hypotheses,
            key=lambda h: (-h.confidence, h.rank),
        )
        for idx, hyp in enumerate(sorted_hyps, start=1):
            hyp.rank = idx
        self.hypotheses = sorted_hyps

        # Propagate safety flag if any hypothesis is safety_critical
        if any(h.safety_critical for h in self.hypotheses):
            self.safety_flag = True
            self.requires_senior_engineer = True
        return self


class ParsedSymptom(BaseModel):
    """Structured extraction from the technician's natural-language symptom report."""

    symptom_summary: str
    affected_subsystem: str
    keywords: list[str] = Field(default_factory=list)
    urgency: Literal["low", "medium", "high", "critical"] = "medium"
    mentions_safety_action: bool = False


class ManualChunk(BaseModel):
    """Retrieved manual chunk from ChromaDB partition."""

    text: str
    section_id: str
    section_title: str
    page: int
    source_file: str
    score: float = 0.0
    safety_critical: bool = False


class ToolCallRecord(BaseModel):
    """Record of an MCP or internal tool call for audit logging."""

    tool_name: str
    arguments: dict
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    success: bool = True
    summary: str = ""
