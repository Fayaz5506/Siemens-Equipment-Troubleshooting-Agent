"""LangGraph workflow nodes calling MCP tools, Pydantic AI, and guardrails."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langgraph.types import interrupt

from src.agent.diagnoser import correlate_evidence, generate_diagnostic_report
from src.guardrails.audit_log import append_audit_record
from src.guardrails.citation_check import verify_citations
from src.guardrails.safety_gate import can_approve_safety_action, evaluate_safety_gate
from src.guardrails.scope_filter import check_input_scope, load_fleet_assignments
from src.llm import parse_symptom
from src.mcp_server.client import call_mcp_tool_sync, call_mcp_tools_batch_sync
from src.schemas import DiagnosticReport, Hypothesis, ParsedSymptom

logger = logging.getLogger(__name__)


def _trail_event(node: str, message: str, **extra: Any) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "node": node,
        "message": message,
        **extra,
    }


def _build_audit_payload(
    state: dict[str, Any],
    trail: list[dict[str, Any]],
    report: dict[str, Any],
    event_type: str,
    approvals: dict[str, Any] | None,
    final_output: dict[str, Any],
    hypotheses: list[dict[str, Any]] | None = None,
    dropped_hypotheses: list[dict[str, Any]] | None = None,
    retry_count: int | None = None,
    citation_valid: bool | None = None,
    safety_flag: bool | None = None,
    safety_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble a complete audit log record including tool calls, retries, and node trace."""
    tools_called = []
    for ev in trail:
        for tc in ev.get("tool_calls", []):
            tools_called.append(tc)

    retrieved_sections = [
        f"{c.get('source_file')} §{c.get('section_id')} (p.{c.get('page')})"
        for c in state.get("manual_chunks", [])
    ]
    hyps_src = hypotheses if hypotheses is not None else state.get("hypotheses", [])
    dropped_src = (
        dropped_hypotheses
        if dropped_hypotheses is not None
        else state.get("dropped_hypotheses", [])
    )

    return {
        "event_type": event_type,
        "run_id": state.get("run_id"),
        "technician_id": state.get("technician_id"),
        "equipment_id": state.get("equipment_id"),
        "query": state.get("raw_query"),
        "tools_called": tools_called,
        "retrieved_sections": retrieved_sections,
        "hypotheses": [
            {
                "rank": h.get("rank"),
                "title": h.get("title"),
                "confidence": h.get("confidence"),
                "safety_critical": h.get("safety_critical"),
            }
            for h in hyps_src
        ],
        "dropped_hypotheses": dropped_src,
        "retry_count": int(
            retry_count if retry_count is not None else state.get("retry_count", 0)
        ),
        "guardrail_decisions": {
            "scope_allowed": state.get("scope_allowed"),
            "citation_valid": (
                citation_valid
                if citation_valid is not None
                else state.get("citation_valid")
            ),
            "safety_flag": (
                safety_flag if safety_flag is not None else state.get("safety_flag")
            ),
            "safety_reasons": (
                safety_reasons
                if safety_reasons is not None
                else state.get("safety_reasons", [])
            ),
        },
        "approvals": approvals,
        "audit_trail": trail,
        "final_output": final_output,
    }


def input_guard_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 1: Enforce fleet scope filter, valid IDs, and prompt-injection/off-topic rejection."""
    run_id = state.get("run_id") or f"RUN-{uuid4().hex[:8].upper()}"
    tech_id = state.get("technician_id", "")
    eq_id = state.get("equipment_id", "").strip().upper()
    raw_query = state.get("raw_query", "")

    scope = check_input_scope(tech_id, eq_id, raw_query)
    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "input_guard",
            scope.reason,
            allowed=scope.allowed,
            refusal_type=scope.refusal_type,
        )
    )

    if not scope.allowed:
        append_audit_record(
            {
                "event_type": "scope_refusal",
                "run_id": run_id,
                "technician_id": tech_id,
                "equipment_id": eq_id,
                "query": raw_query,
                "tools_called": [],
                "retrieved_sections": [],
                "hypotheses": [],
                "dropped_hypotheses": [],
                "retry_count": 0,
                "guardrail_decisions": {
                    "scope_filter": {"allowed": False, "reason": scope.reason, "type": scope.refusal_type}
                },
                "approvals": None,
                "audit_trail": trail,
                "final_output": {"status": "refused_scope", "message": scope.reason},
            }
        )
        return {
            "run_id": run_id,
            "equipment_id": eq_id,
            "technician_role": scope.technician_role,
            "scope_allowed": False,
            "scope_reason": scope.reason,
            "refusal_type": scope.refusal_type,
            "approval_status": "refused_scope",
            "errors": list(state.get("errors", [])) + [scope.reason],
            "audit_trail": trail,
        }

    return {
        "run_id": run_id,
        "equipment_id": eq_id,
        "technician_role": scope.technician_role,
        "scope_allowed": True,
        "scope_reason": scope.reason,
        "refusal_type": "",
        "retry_count": 0,
        "dropped_hypotheses": [],
        "gated_steps": {},
        "errors": list(state.get("errors", [])),
        "audit_trail": trail,
    }


def parse_symptom_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 2: Parse symptom summary, subsystem, keywords, and urgency."""
    raw_query = state.get("raw_query", "")
    parsed = parse_symptom(raw_query, state.get("equipment_model", ""))
    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "parse_symptom",
            f"Subsystem='{parsed.affected_subsystem}', urgency='{parsed.urgency}'",
            keywords=parsed.keywords,
        )
    )
    return {
        "parsed_symptom": parsed.model_dump(),
        "audit_trail": trail,
    }


def load_equipment_manual_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 3: Call MCP tools (get_equipment_info + search_manual) over stdio."""
    eq_id = state["equipment_id"]
    parsed = state.get("parsed_symptom") or {}
    keywords = parsed.get("keywords", [])
    query_str = f"{state.get('raw_query', '')} {' '.join(keywords)}".strip()

    # Step A: fetch equipment metadata via MCP
    eq_info = call_mcp_tool_sync("get_equipment_info", {"equipment_id": eq_id})
    model = eq_info["model"]

    # Step B: search model-partitioned ChromaDB via MCP
    chunks = call_mcp_tool_sync(
        "search_manual",
        {"equipment_model": model, "query": query_str, "top_k": 5},
    )
    if not isinstance(chunks, list):
        chunks = [chunks] if chunks else []

    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "load_equipment_manual",
            f"MCP get_equipment_info + search_manual(model={model}) returned {len(chunks)} chunks",
            tool_calls=[
                {"tool": "get_equipment_info", "args": {"equipment_id": eq_id}},
                {"tool": "search_manual", "args": {"equipment_model": model, "query": query_str, "top_k": 5}},
            ],
            sections=[f"{c.get('section_id')} (p.{c.get('page')})" for c in chunks],
        )
    )
    return {
        "equipment_info": eq_info,
        "equipment_model": model,
        "manual_chunks": chunks,
        "audit_trail": trail,
    }


def fetch_sensor_readings_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 4: Call MCP get_sensor_readings over stdio."""
    eq_id = state["equipment_id"]
    sensor_data = call_mcp_tool_sync(
        "get_sensor_readings",
        {"equipment_id": eq_id, "sensors": None, "window_minutes": 60},
    )
    breached = sensor_data.get("breached_sensors", []) if isinstance(sensor_data, dict) else []
    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "fetch_sensor_readings",
            f"MCP get_sensor_readings({eq_id}): breached={breached}",
            tool_calls=[{"tool": "get_sensor_readings", "args": {"equipment_id": eq_id, "sensors": None, "window_minutes": 60}}],
        )
    )
    return {
        "sensor_data": sensor_data,
        "audit_trail": trail,
    }


def fetch_service_history_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 5: Call MCP get_service_history over stdio."""
    eq_id = state["equipment_id"]
    history_data = call_mcp_tool_sync(
        "get_service_history",
        {"equipment_id": eq_id, "limit": 10},
    )
    count = history_data.get("count", 0) if isinstance(history_data, dict) else 0
    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "fetch_service_history",
            f"MCP get_service_history({eq_id}): {count} records",
            tool_calls=[{"tool": "get_service_history", "args": {"equipment_id": eq_id, "limit": 10}}],
        )
    )
    return {
        "service_history": history_data,
        "audit_trail": trail,
    }


def correlate_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 6: Link sensor anomalies, service history, and retrieved manual sections."""
    parsed = ParsedSymptom(**state["parsed_symptom"])
    correlations = correlate_evidence(
        parsed_symptom=parsed,
        manual_chunks=state.get("manual_chunks", []),
        sensor_data=state.get("sensor_data", {}),
        service_history=state.get("service_history", {}),
    )
    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "correlate",
            f"Produced {len(correlations)} evidence correlations",
            top_candidate=correlations[0]["title"] if correlations else "None",
        )
    )
    return {
        "correlations": correlations,
        "audit_trail": trail,
    }


def rank_hypotheses_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 7: Generate ranked, typed DiagnosticReport via Pydantic AI (or MOCK_LLM)."""
    parsed = ParsedSymptom(**state["parsed_symptom"])
    report = generate_diagnostic_report(
        technician_id=state["technician_id"],
        equipment_info=state["equipment_info"],
        parsed_symptom=parsed,
        correlations=state.get("correlations", []),
        manual_chunks=state.get("manual_chunks", []),
        sensor_data=state.get("sensor_data", {}),
        service_history=state.get("service_history", {}),
        retry_feedback=state.get("citation_feedback", ""),
    )

    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "rank_hypotheses",
            f"Ranked {len(report.hypotheses)} hypotheses (top='{report.hypotheses[0].title}', conf={report.hypotheses[0].confidence})",
            retry_count=state.get("retry_count", 0),
        )
    )
    return {
        "hypotheses": [h.model_dump() for h in report.hypotheses],
        "report": report.model_dump(),
        "audit_trail": trail,
    }


def output_guard_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 8: Enforce manual+sensor citation validity, apply safety gate, and log pending_review."""
    raw_hyps = [Hypothesis(**h) for h in state.get("hypotheses", [])]
    chunks = state.get("manual_chunks", [])
    sensor_data = state.get("sensor_data", {})
    retry_count = int(state.get("retry_count", 0))
    prior_dropped = list(state.get("dropped_hypotheses", []))

    cit_result = verify_citations(raw_hyps, chunks, sensor_data)
    all_dropped = prior_dropped + [
        {"attempt": retry_count + 1, **d} for d in cit_result.dropped_hypotheses
    ]
    trail = list(state.get("audit_trail", []))

    if not cit_result.valid_hypotheses or (not cit_result.passed and retry_count < 2):
        feedback = (
            "; ".join(cit_result.reasons)
            or "Each hypothesis must have >=1 verified manual citation and >=1 verified sensor reading."
        )
        if retry_count < 2:
            trail.append(
                _trail_event(
                    "output_guard",
                    f"Citation check failed (attempt {retry_count + 1}/2): {feedback}. Retrying rank_hypotheses.",
                    dropped_hypotheses=cit_result.dropped_hypotheses,
                )
            )
            return {
                "citation_valid": False,
                "citation_feedback": feedback,
                "retry_count": retry_count + 1,
                "dropped_hypotheses": all_dropped,
                "audit_trail": trail,
            }

    # Apply safety gate on surviving verified hypotheses
    surviving = cit_result.valid_hypotheses
    if not surviving:
        errors = list(state.get("errors", [])) + [
            "All candidate hypotheses were dropped due to missing verified citations."
        ]
        trail.append(_trail_event("output_guard", "No valid cited hypotheses survived after retries."))
        return {
            "citation_valid": False,
            "citation_feedback": "",
            "hypotheses": [],
            "dropped_hypotheses": all_dropped,
            "safety_flag": False,
            "requires_senior_engineer": False,
            "errors": errors,
            "audit_trail": trail,
        }

    report_dict = dict(state.get("report", {}))
    gated_hyps, safety_res = evaluate_safety_gate(
        hypotheses=surviving,
        retrieved_chunks=chunks,
        raw_query=state.get("raw_query", ""),
        suggested_next_step=report_dict.get("suggested_next_step", ""),
    )

    # Mask safety-critical recommended_next_step on individual hypotheses until Senior Engineer approves
    gated_steps: dict[str, str] = {}
    masked_hyps: list[Hypothesis] = []
    for hyp in gated_hyps:
        if safety_res.safety_flag and hyp.safety_critical:
            gated_steps[str(hyp.rank)] = hyp.recommended_next_step
            masked_hyps.append(
                hyp.model_copy(
                    update={
                        "recommended_next_step": (
                            "BLOCKED BY SAFETY GATE: Senior Engineer authorization required "
                            "before viewing or executing safety-critical field steps."
                        )
                    }
                )
            )
        else:
            masked_hyps.append(hyp)

    if safety_res.safety_flag:
        report_dict["suggested_next_step"] = safety_res.gated_message
        report_dict["safety_flag"] = True
        report_dict["requires_senior_engineer"] = True
    else:
        report_dict["suggested_next_step"] = masked_hyps[0].recommended_next_step
        report_dict["safety_flag"] = False
        report_dict["requires_senior_engineer"] = False

    report_dict["hypotheses"] = [h.model_dump() for h in masked_hyps]
    validated_report = DiagnosticReport(**report_dict)
    final_hyps_dicts = [h.model_dump() for h in validated_report.hypotheses]
    final_report_dict = validated_report.model_dump()

    trail.append(
        _trail_event(
            "output_guard",
            f"Citations verified ({len(validated_report.hypotheses)} kept, {len(cit_result.dropped_hypotheses)} dropped). "
            f"SafetyGate={safety_res.safety_flag}",
            triggered_rules=safety_res.triggered_rules,
        )
    )

    # Log pending_review event immediately so interrupted/abandoned sessions are still audited
    append_audit_record(
        _build_audit_payload(
            state=state,
            trail=trail,
            report=final_report_dict,
            event_type="pending_review",
            approvals={"status": "pending_review", "reviewer_id": None, "reviewer_role": None, "notes": ""},
            final_output={
                "report_id": final_report_dict.get("report_id"),
                "review_status": "pending_review",
                "suggested_next_step": final_report_dict.get("suggested_next_step"),
            },
            hypotheses=final_hyps_dicts,
            dropped_hypotheses=all_dropped,
            retry_count=retry_count,
            citation_valid=True,
            safety_flag=validated_report.safety_flag,
            safety_reasons=safety_res.triggered_rules,
        )
    )

    return {
        "citation_valid": True,
        "citation_feedback": "",
        "dropped_hypotheses": all_dropped,
        "hypotheses": final_hyps_dicts,
        "report": final_report_dict,
        "safety_flag": validated_report.safety_flag,
        "requires_senior_engineer": validated_report.requires_senior_engineer,
        "safety_reasons": safety_res.triggered_rules,
        "gated_steps": gated_steps,
        "approval_status": "pending_review",
        "audit_trail": trail,
    }


def technician_review_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 9: Pause via LangGraph interrupt() for human technician / senior engineer review."""
    report = state.get("report") or {}
    safety_flag = bool(state.get("safety_flag", False))

    review_payload = {
        "action_required": "technician_review",
        "equipment_id": state.get("equipment_id"),
        "safety_flag": safety_flag,
        "requires_senior_engineer": bool(state.get("requires_senior_engineer", False)),
        "safety_reasons": state.get("safety_reasons", []),
        "report": report,
        "instructions": (
            "Senior Engineer approval required due to safety-critical procedure."
            if safety_flag
            else "Review ranked diagnostic hypotheses and Approve / Reject / Request more info."
        ),
    }

    decision_input = interrupt(review_payload)
    if not isinstance(decision_input, dict):
        decision_input = {"decision": str(decision_input)}

    decision = str(decision_input.get("decision", "approve")).strip().lower()
    reviewer_id = str(decision_input.get("reviewer_id") or state.get("technician_id", ""))
    reviewer_notes = str(decision_input.get("notes", ""))
    senior_pin = decision_input.get("senior_pin")
    require_pin = bool(decision_input.get("require_pin", False))

    # Look up reviewer's authoritative role from fleet_assignments if omitted
    reviewer_role = str(decision_input.get("reviewer_role") or "")
    if not reviewer_role:
        try:
            fleet = load_fleet_assignments()
            reviewer_role = fleet.get(reviewer_id, {}).get("role", state.get("technician_role", "technician"))
        except Exception:
            reviewer_role = state.get("technician_role", "technician")

    trail = list(state.get("audit_trail", []))
    errors = list(state.get("errors", []))
    updated_report = dict(report)
    gated_steps: dict[str, str] = state.get("gated_steps") or {}

    if decision == "approve":
        permitted, msg = can_approve_safety_action(
            reviewer_role=reviewer_role,
            safety_flag=safety_flag,
            reviewer_id=reviewer_id,
            senior_pin=senior_pin,
            require_pin=require_pin,
        )
        if not permitted:
            approval_status = "blocked_safety"
            updated_report["review_status"] = "blocked_safety"
            updated_report["suggested_next_step"] = f"REFUSED / BLOCKED: {msg}"
            errors.append(msg)
            trail.append(
                _trail_event(
                    "technician_review",
                    msg,
                    decision=decision,
                    reviewer_id=reviewer_id,
                    reviewer_role=reviewer_role,
                )
            )
        else:
            approval_status = "approved"
            updated_report["review_status"] = "approved"
            # Restore actionable next steps once Senior Engineer approves
            if safety_flag and updated_report.get("hypotheses"):
                restored_hyps = []
                for h in updated_report["hypotheses"]:
                    h_copy = dict(h)
                    orig = gated_steps.get(str(h_copy.get("rank")))
                    if orig:
                        h_copy["recommended_next_step"] = f"[SENIOR ENGINEER APPROVED by {reviewer_id}] {orig}"
                    restored_hyps.append(h_copy)
                updated_report["hypotheses"] = restored_hyps
                top_orig = gated_steps.get("1") or restored_hyps[0]["recommended_next_step"]
                if not top_orig.startswith("[SENIOR ENGINEER APPROVED"):
                    top_orig = f"[SENIOR ENGINEER APPROVED by {reviewer_id}] {top_orig}"
                updated_report["suggested_next_step"] = top_orig
            trail.append(_trail_event("technician_review", f"Approved by {reviewer_id} ({reviewer_role})", decision=decision))
    elif decision == "reject":
        approval_status = "rejected"
        updated_report["review_status"] = "rejected"
        trail.append(_trail_event("technician_review", f"Rejected by {reviewer_id}: {reviewer_notes}", decision=decision))
    else:
        approval_status = "needs_more_info"
        updated_report["review_status"] = "needs_more_info"
        trail.append(_trail_event("technician_review", f"Requested more info ({reviewer_id}): {reviewer_notes}", decision=decision))

    return {
        "approval_status": approval_status,
        "reviewer_id": reviewer_id,
        "reviewer_role": reviewer_role,
        "reviewer_notes": reviewer_notes,
        "hypotheses": updated_report.get("hypotheses", state.get("hypotheses", [])),
        "report": updated_report,
        "errors": errors,
        "audit_trail": trail,
    }


def finalize_node(state: dict[str, Any]) -> dict[str, Any]:
    """Node 10: Persist full execution record to tamper-evident audit log and return final report."""
    report = state.get("report") or {}
    trail = list(state.get("audit_trail", []))
    trail.append(
        _trail_event(
            "finalize",
            f"Workflow finalized with status='{state.get('approval_status', 'unknown')}'",
        )
    )

    append_audit_record(
        _build_audit_payload(
            state=state,
            trail=trail,
            report=report,
            event_type="finalized",
            approvals={
                "status": state.get("approval_status"),
                "reviewer_id": state.get("reviewer_id"),
                "reviewer_role": state.get("reviewer_role"),
                "notes": state.get("reviewer_notes"),
            },
            final_output={
                "report_id": report.get("report_id"),
                "review_status": report.get("review_status", state.get("approval_status")),
                "suggested_next_step": report.get("suggested_next_step"),
            },
        )
    )

    return {
        "report": report,
        "audit_trail": trail,
    }
