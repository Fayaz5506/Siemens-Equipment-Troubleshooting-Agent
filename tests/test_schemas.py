"""Unit tests for Pydantic v2 schemas and strict validation rules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.schemas import (
    DiagnosticReport,
    Equipment,
    Hypothesis,
    ManualCitation,
    SensorEvidence,
)


def _sample_equipment() -> Equipment:
    return Equipment(
        equipment_id="GT-1001",
        model="SGT-800",
        type="Gas Turbine",
        location="Plant Alpha - Bay 1",
        install_date="2019-04-15",
        status="Running - Alarm",
    )


def _sample_citation() -> ManualCitation:
    return ManualCitation(
        source_file="SGT-800_Manual.pdf",
        section_id="5.3.2",
        section_title="High Bearing Vibration",
        page=14,
    )


def _sample_sensor() -> SensorEvidence:
    return SensorEvidence(
        sensor="vibration_mm_s",
        value=8.93,
        unit="mm/s",
        timestamp="2026-12-10T12:00:00+00:00",
        threshold="warn >= 4.5 mm/s, crit >= 7.1 mm/s",
        status="critical",
        trend="rising",
    )


def test_hypothesis_requires_manual_and_sensor_citations() -> None:
    with pytest.raises(ValidationError):
        Hypothesis(
            rank=1,
            title="Uncited Hypothesis",
            description="Missing manual citation should fail validation.",
            confidence=0.8,
            manual_citations=[],
            sensor_evidence=[_sample_sensor()],
            recommended_next_step="Check bearing.",
        )

    with pytest.raises(ValidationError):
        Hypothesis(
            rank=1,
            title="Missing Sensor Evidence",
            description="Missing sensor evidence should fail validation.",
            confidence=0.8,
            manual_citations=[_sample_citation()],
            sensor_evidence=[],
            recommended_next_step="Check bearing.",
        )


def test_hypothesis_confidence_bounds() -> None:
    with pytest.raises(ValidationError):
        Hypothesis(
            rank=1,
            title="Invalid Confidence",
            description="Confidence above 1.0 must fail.",
            confidence=1.25,
            manual_citations=[_sample_citation()],
            sensor_evidence=[_sample_sensor()],
            recommended_next_step="Check bearing.",
        )


def test_diagnostic_report_auto_sorts_and_propagates_safety() -> None:
    h_low = Hypothesis(
        rank=1,
        title="Secondary Misalignment",
        description="Secondary alignment cause with lower confidence.",
        confidence=0.55,
        manual_citations=[_sample_citation()],
        sensor_evidence=[_sample_sensor()],
        recommended_next_step="Verify hot alignment.",
        safety_critical=False,
    )
    h_high = Hypothesis(
        rank=2,
        title="Primary Bearing Wear & Housing Inspection",
        description="Primary cause with higher confidence and safety flag.",
        confidence=0.92,
        manual_citations=[_sample_citation()],
        sensor_evidence=[_sample_sensor()],
        recommended_next_step="Perform LOTO and inspect bearing.",
        safety_critical=True,
    )

    report = DiagnosticReport(
        technician_id="tech_01",
        equipment=_sample_equipment(),
        symptom="High vibration on bearing 2",
        hypotheses=[h_low, h_high],
        suggested_next_step="Review findings.",
    )
    assert report.hypotheses[0].title == "Primary Bearing Wear & Housing Inspection"
    assert report.hypotheses[0].rank == 1
    assert report.hypotheses[1].rank == 2
    assert report.safety_flag is True
    assert report.requires_senior_engineer is True
