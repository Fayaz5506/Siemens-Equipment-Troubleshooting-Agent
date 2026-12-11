"""LangGraph state definition for Siemens Equipment Troubleshooting Agent."""

from __future__ import annotations

from typing import Any, TypedDict


class TroubleshooterState(TypedDict, total=False):
    """Mutable workflow state passed across LangGraph nodes and persisted by checkpointer."""

    run_id: str
    technician_id: str
    technician_role: str
    equipment_id: str
    raw_query: str

    scope_allowed: bool
    scope_reason: str
    refusal_type: str

    parsed_symptom: dict[str, Any]
    equipment_info: dict[str, Any]
    equipment_model: str

    manual_chunks: list[dict[str, Any]]
    sensor_data: dict[str, Any]
    service_history: dict[str, Any]
    correlations: list[dict[str, Any]]

    hypotheses: list[dict[str, Any]]
    report: dict[str, Any]

    safety_flag: bool
    requires_senior_engineer: bool
    safety_reasons: list[str]
    gated_steps: dict[str, str]

    citation_valid: bool
    citation_feedback: str
    retry_count: int
    dropped_hypotheses: list[dict[str, Any]]

    approval_status: str
    reviewer_id: str
    reviewer_role: str
    reviewer_notes: str

    errors: list[str]
    audit_trail: list[dict[str, Any]]
