"""End-to-end LangGraph workflow tests: happy path, scope refusal, safety gate, and citation retry."""

from __future__ import annotations

from typing import Any

from langgraph.types import Command

from src.graph.builder import build_troubleshooter_graph, create_checkpointer
from src.schemas import DiagnosticReport, Equipment, Hypothesis, ManualCitation, SensorEvidence


def test_graph_happy_path_with_interrupt_and_approval() -> None:
    graph = build_troubleshooter_graph(checkpointer=create_checkpointer(use_sqlite=False))
    cfg = {"configurable": {"thread_id": "test-happy-1"}}

    paused = graph.invoke(
        {
            "technician_id": "tech_01",
            "equipment_id": "GT-1001",
            "raw_query": "GT-1001 high vibration on bearing 2",
        },
        config=cfg,
    )
    assert graph.get_state(cfg).next == ("technician_review",)
    report = DiagnosticReport(**paused["report"])
    assert len(report.hypotheses) >= 1
    assert report.hypotheses[0].manual_citations[0].source_file == "SGT-800_Manual.pdf"
    assert report.hypotheses[0].sensor_evidence[0].sensor == "vibration_mm_s"

    final = graph.invoke(
        Command(resume={"decision": "approve", "reviewer_id": "tech_01", "notes": "Verified spectrum"}),
        config=cfg,
    )
    assert final["approval_status"] == "approved"
    assert final["report"]["review_status"] == "approved"


def test_graph_scope_refusal_path() -> None:
    graph = build_troubleshooter_graph(checkpointer=create_checkpointer(use_sqlite=False))
    cfg = {"configurable": {"thread_id": "test-scope-1"}}

    out = graph.invoke(
        {
            "technician_id": "tech_01",
            "equipment_id": "CP-3001",  # Not in tech_01's assigned fleet
            "raw_query": "Compressor surge instability",
        },
        config=cfg,
    )
    assert graph.get_state(cfg).next == ()
    assert out["scope_allowed"] is False
    assert out["approval_status"] == "refused_scope"
    assert "Scope Refusal" in out["scope_reason"]


def test_graph_safety_gate_blocks_technician_and_allows_senior_engineer() -> None:
    graph = build_troubleshooter_graph(checkpointer=create_checkpointer(use_sqlite=False))

    # 1) Non-senior technician tries to approve safety-critical LOTO/disassembly -> blocked
    cfg_tech = {"configurable": {"thread_id": "test-safety-tech"}}
    paused = graph.invoke(
        {
            "technician_id": "tech_01",
            "equipment_id": "GT-1001",
            "raw_query": "Execute emergency shutdown, fuel isolation, and LOTO to disassemble bearing 2",
        },
        config=cfg_tech,
    )
    assert paused["safety_flag"] is True
    assert paused["requires_senior_engineer"] is True
    # Individual safety-critical hypothesis step must be masked prior to Senior Engineer approval
    assert "BLOCKED BY SAFETY GATE" in paused["report"]["hypotheses"][0]["recommended_next_step"]

    blocked = graph.invoke(
        Command(resume={"decision": "approve", "reviewer_id": "tech_01"}),
        config=cfg_tech,
    )
    assert blocked["approval_status"] == "blocked_safety"
    assert blocked["report"]["review_status"] == "blocked_safety"

    # 2) Wrong PIN with Senior Engineer co-sign -> blocked
    cfg_bad_pin = {"configurable": {"thread_id": "test-safety-bad-pin"}}
    graph.invoke(
        {
            "technician_id": "tech_01",
            "equipment_id": "GT-1001",
            "raw_query": "Execute emergency shutdown, fuel isolation, and LOTO to disassemble bearing 2",
        },
        config=cfg_bad_pin,
    )
    bad_pin_out = graph.invoke(
        Command(
            resume={
                "decision": "approve",
                "reviewer_id": "eng_01",
                "reviewer_role": "senior_engineer",
                "senior_pin": "0000",
                "require_pin": True,
            }
        ),
        config=cfg_bad_pin,
    )
    assert bad_pin_out["approval_status"] == "blocked_safety"

    # 3) Senior engineer with valid PIN approves -> approved & unmasked
    cfg_eng = {"configurable": {"thread_id": "test-safety-eng"}}
    graph.invoke(
        {
            "technician_id": "tech_01",
            "equipment_id": "GT-1001",
            "raw_query": "Execute emergency shutdown, fuel isolation, and LOTO to disassemble bearing 2",
        },
        config=cfg_eng,
    )
    approved = graph.invoke(
        Command(
            resume={
                "decision": "approve",
                "reviewer_id": "eng_01",
                "senior_pin": "4829",
                "require_pin": True,
            }
        ),
        config=cfg_eng,
    )
    assert approved["approval_status"] == "approved"
    assert "SENIOR ENGINEER APPROVED" in approved["report"]["suggested_next_step"]
    assert "SENIOR ENGINEER APPROVED" in approved["report"]["hypotheses"][0]["recommended_next_step"]


def test_graph_output_guard_retries_on_bad_citation(monkeypatch: Any) -> None:
    import src.graph.nodes as nodes_mod

    orig_fn = nodes_mod.generate_diagnostic_report
    calls = {"n": 0}

    def flaky_diagnoser(**kwargs: Any) -> DiagnosticReport:
        calls["n"] += 1
        if calls["n"] == 1:
            # First attempt returns hallucinated manual section & sensor value
            return DiagnosticReport(
                technician_id=kwargs["technician_id"],
                equipment=Equipment(**kwargs["equipment_info"]),
                symptom=kwargs["parsed_symptom"].symptom_summary,
                hypotheses=[
                    Hypothesis(
                        rank=1,
                        title="Hallucinated Output",
                        description="Should trigger output_guard retry.",
                        confidence=0.9,
                        manual_citations=[
                            ManualCitation(
                                source_file="SGT-800_Manual.pdf",
                                section_id="99.9",
                                section_title="Bogus",
                                page=999,
                            )
                        ],
                        sensor_evidence=[
                            SensorEvidence(
                                sensor="nonexistent_sensor",
                                value=123.0,
                                unit="mm/s",
                                timestamp="2026-12-10T12:00:00+00:00",
                                threshold="N/A",
                                status="critical",
                                trend="rising",
                            )
                        ],
                        recommended_next_step="Check bearings.",
                    )
                ],
                suggested_next_step="Check bearings.",
            )
        return orig_fn(**kwargs)

    monkeypatch.setattr(nodes_mod, "generate_diagnostic_report", flaky_diagnoser)

    graph = build_troubleshooter_graph(checkpointer=create_checkpointer(use_sqlite=False))
    cfg = {"configurable": {"thread_id": "test-retry-1"}}
    paused = graph.invoke(
        {
            "technician_id": "tech_01",
            "equipment_id": "GT-1001",
            "raw_query": "GT-1001 high vibration on bearing 2",
        },
        config=cfg,
    )
    assert calls["n"] == 2
    assert paused["citation_valid"] is True
    assert paused["retry_count"] == 1
    assert len(paused["dropped_hypotheses"]) == 1


def test_graph_logs_pending_review_and_retry_trace_before_finalize(tmp_path: Any, monkeypatch: Any) -> None:
    import src.graph.nodes as nodes_mod
    from src.guardrails.audit_log import append_audit_record, read_audit_records, verify_audit_chain

    log_file = tmp_path / "graph_audit.jsonl"
    monkeypatch.setattr(
        nodes_mod,
        "append_audit_record",
        lambda entry: append_audit_record(entry, log_path=log_file),
    )

    graph = build_troubleshooter_graph(checkpointer=create_checkpointer(use_sqlite=False))
    cfg = {"configurable": {"thread_id": "test-pending-audit"}}
    paused = graph.invoke(
        {
            "technician_id": "tech_01",
            "equipment_id": "GT-1001",
            "raw_query": "GT-1001 high vibration on bearing 2",
        },
        config=cfg,
    )
    assert graph.get_state(cfg).next == ("technician_review",)

    # Even before resume/finalize, a pending_review record MUST already be written
    pending_records = read_audit_records(limit=10, log_path=log_file)
    assert len(pending_records) == 1
    assert pending_records[0]["event_type"] == "pending_review"
    assert pending_records[0]["run_id"] == paused["run_id"]
    assert len(pending_records[0]["audit_trail"]) >= 6
    assert len(pending_records[0]["tools_called"]) >= 3

    graph.invoke(
        Command(resume={"decision": "approve", "reviewer_id": "tech_01", "notes": "Done"}),
        config=cfg,
    )
    all_records = read_audit_records(limit=10, log_path=log_file)
    assert len(all_records) == 2
    assert all_records[0]["event_type"] == "finalized"
    assert all_records[0]["retry_count"] == 0
    assert verify_audit_chain(log_path=log_file)["valid"] is True


def test_pydantic_ai_agent_structured_output_with_test_model(monkeypatch: Any) -> None:
    """Exercise Pydantic AI Agent(output_type=DiagnosticReport) directly without external API calls."""
    from pydantic_ai.models.test import TestModel
    import src.agent.diagnoser as diag_mod
    from src.schemas import ParsedSymptom

    monkeypatch.setattr(diag_mod, "is_mock_mode", lambda: False)
    monkeypatch.setattr(diag_mod, "has_live_api_key", lambda: True)
    monkeypatch.setattr(diag_mod, "get_pydantic_ai_model_name", lambda: TestModel())

    report = diag_mod.generate_diagnostic_report(
        technician_id="tech_01",
        equipment_info={
            "equipment_id": "GT-1001",
            "model": "SGT-800",
            "type": "Gas Turbine",
            "location": "Plant Alpha - Bay 1",
            "install_date": "2019-04-15",
            "status": "Running - Alarm",
        },
        parsed_symptom=ParsedSymptom(
            symptom_summary="High vibration on bearing 2",
            affected_subsystem="Bearings & Rotor Dynamics",
            keywords=["bearing 2", "vibration"],
            urgency="high",
        ),
        correlations=[{"title": "Bearing Wear", "confidence": 0.9}],
        manual_chunks=[
            {
                "source_file": "SGT-800_Manual.pdf",
                "section_id": "5.3.2",
                "section_title": "High Bearing Vibration",
                "page": 14,
                "text": "High vibration on Bearing #2...",
            }
        ],
        sensor_data={
            "sensors": {
                "vibration_mm_s": {
                    "latest": 8.9,
                    "unit": "mm/s",
                    "timestamp": "2026-12-10T12:00:00+00:00",
                    "threshold": "crit >= 7.1 mm/s",
                    "status": "critical",
                    "trend": "rising",
                }
            }
        },
        service_history={"records": []},
    )
    assert isinstance(report, DiagnosticReport)
    assert len(report.hypotheses) >= 1
