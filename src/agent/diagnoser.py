"""Pydantic AI diagnostic agent + deterministic correlation engine for MOCK_LLM mode."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic_ai import Agent

from src.guardrails.safety_gate import SAFETY_KEYWORD_PATTERNS
from src.llm import get_pydantic_ai_model_name, has_live_api_key, is_mock_mode
from src.schemas import (
    DiagnosticReport,
    Equipment,
    Hypothesis,
    ManualCitation,
    ParsedSymptom,
    SensorEvidence,
)

logger = logging.getLogger(__name__)


# Diagnostic knowledge profiles used for evidence correlation & deterministic MOCK_LLM scoring
DIAGNOSTIC_PROFILES: list[dict[str, Any]] = [
    {
        "id": "bearing_wear",
        "title": "Journal / Thrust Bearing Babbitt Wear & Clearance Degradation",
        "keywords": ["bearing 2", "bearing #2", "bearing", "vibration", "babbitt", "wear", "whirl", "thrust", "alm-101", "alm-102", "alm-105", "alm-108"],
        "preferred_sections": ["5.3.2", "3.1", "4.1"],
        "preferred_sensors": ["vibration_mm_s", "bearing_temp_C", "oil_pressure_bar"],
        "description": (
            "Elevated shaft/bearing vibration combined with rising bearing metal temperature indicates progressive "
            "babbitt fatigue, increased radial clearance, or localized oil-film breakdown at the loaded bearing pad."
        ),
        "next_step": (
            "Trend 1X and sub-synchronous vibration spectra, sample the bearing return oil line for white-metal "
            "(Sn/Sb) wear particles, and verify proximity probe gap voltage (-8 to -12 VDC)."
        ),
        "safety_critical": False,
    },
    {
        "id": "rotor_misalignment_unbalance",
        "title": "Thermal Rotor Misalignment, Unbalance, or Labyrinth Seal Rub",
        "keywords": ["misalignment", "unbalance", "rub", "seal rub", "rotor", "shaft", "vibration", "rpm", "coupling", "2x"],
        "preferred_sections": ["5.3.1", "4.1", "5.3.2"],
        "preferred_sensors": ["vibration_mm_s", "rpm", "bearing_temp_C"],
        "description": (
            "High radial vibration accompanied by speed sensitivity or coupling offset points to hot shaft "
            "misalignment, asymmetric rotor deposits, or intermittent labyrinth seal contact during load transients."
        ),
        "next_step": (
            "Compare X/Y vibration phase angles and 1X vs 2X harmonic amplitudes, review laser hot-alignment "
            "records, and check bearing pedestal thermal growth."
        ),
        "safety_critical": False,
    },
    {
        "id": "lube_oil_starvation",
        "title": "Lubrication Oil Pressure Loss / Duplex Filter Restriction",
        "keywords": ["oil", "lube", "pressure", "filter", "starvation", "alm-201", "alm-202", "alm-206", "pump", "seal oil"],
        "preferred_sections": ["5.2", "4.2", "3.2"],
        "preferred_sensors": ["oil_pressure_bar", "bearing_temp_C", "vibration_mm_s"],
        "description": (
            "Declining header oil pressure paired with rising bearing temperature indicates plugged duplex "
            "filter elements, pressure regulating valve drift, or main lube pump wear starving the oil wedge."
        ),
        "next_step": (
            "Verify local skid gauge vs transmitter reading, confirm auxiliary AC lube pump standby status, "
            "and transfer the duplex filter bank smoothly to the clean standby cartridge to inspect dP."
        ),
        "safety_critical": False,
    },
    {
        "id": "blade_fouling_thermal",
        "title": "Compressor / Flow-Path Fouling & Elevated Exhaust Temperature",
        "keywords": ["exhaust", "fouling", "blade", "egt", "discharge", "temperature", "alm-301", "efficiency", "wash", "hot"],
        "preferred_sections": ["5.1", "4.3", "3.3"],
        "preferred_sensors": ["exhaust_temp_C", "inlet_pressure_bar", "vibration_mm_s"],
        "description": (
            "Rising exhaust/discharge temperature alongside declining inlet pressure or mass flow reflects "
            "aerodynamic airfoil fouling, intake filter loading, or internal seal clearance opening."
        ),
        "next_step": (
            "Inspect intake filter differential pressure gauges, compare pressure ratio against clean baseline "
            "curves, and schedule an approved compressor wash during the next planned window."
        ),
        "safety_critical": False,
    },
    {
        "id": "surge_inlet_vacuum",
        "title": "Aerodynamic Surge / Inlet Restriction / Condenser Vacuum Degradation",
        "keywords": ["surge", "inlet", "vacuum", "condenser", "oscillat", "alm-304", "alm-210", "strainer", "recycle", "valve"],
        "preferred_sections": ["5.4", "4.3", "3.2", "3.3"],
        "preferred_sensors": ["inlet_pressure_bar", "vibration_mm_s", "exhaust_temp_C"],
        "description": (
            "Low inlet pressure, oscillating flow/vibration, or elevated exhaust hood temperature indicates "
            "operation near the surge limit, suction strainer blockage, or steam condenser vacuum loss."
        ),
        "next_step": (
            "Verify anti-surge recycle valve stroke response (or condenser ejector steam and cooling water flow) "
            "and check suction strainer differential pressure."
        ),
        "safety_critical": False,
    },
    {
        "id": "safety_loto_isolation",
        "title": "Safety-Critical Intervention: Shutdown, LOTO, Depressurization, or Disassembly",
        "keywords": [
            "loto", "lockout", "tagout", "shutdown", "depressuriz", "high voltage", "high-voltage",
            "disassembl", "open bearing", "fuel isolation", "isolate fuel", "purge", "breaker",
        ],
        "preferred_sections": ["7.1", "7.2"],
        "preferred_sensors": ["vibration_mm_s", "bearing_temp_C", "oil_pressure_bar"],
        "description": (
            "Requested or indicated action involves hazardous energy isolation (LOTO), casing depressurization "
            "and purge, fuel isolation, high-voltage racking, or rotating-machinery disassembly under Chapter 7."
        ),
        "next_step": (
            "HALT FIELD WORK: Execute controlled shutdown, apply Lockout/Tagout (LOTO) and depressurization/purge "
            "only after Senior Engineer authorization and Permit-to-Work sign-off per Sections 7.1-7.2."
        ),
        "safety_critical": True,
    },
]


def _score_chunk_for_query(chunk: dict[str, Any], keywords: list[str], preferred_sections: list[str]) -> float:
    text = f"{chunk.get('section_id', '')} {chunk.get('section_title', '')} {chunk.get('text', '')}".lower()
    sec_id = str(chunk.get("section_id", ""))
    score = float(chunk.get("score", 0.3))
    if sec_id in preferred_sections:
        score += 0.45 - 0.08 * preferred_sections.index(sec_id)
    kw_hits = sum(1 for kw in keywords if kw.lower() in text)
    score += min(0.35, kw_hits * 0.06)
    return score


def correlate_evidence(
    parsed_symptom: ParsedSymptom,
    manual_chunks: list[dict[str, Any]],
    sensor_data: dict[str, Any],
    service_history: dict[str, Any],
) -> list[dict[str, Any]]:
    """Correlate manual sections, breached/trending sensors, and service history into ranked candidates."""
    q_lower = parsed_symptom.symptom_summary.lower()
    all_kw = list(dict.fromkeys(parsed_symptom.keywords + [w for w in q_lower.split() if len(w) >= 3]))
    sensors_map: dict[str, dict[str, Any]] = sensor_data.get("sensors", {}) if sensor_data else {}
    records: list[dict[str, Any]] = service_history.get("records", []) if service_history else []

    query_mentions_safety = parsed_symptom.mentions_safety_action or any(
        p.search(q_lower) for p in SAFETY_KEYWORD_PATTERNS
    )

    scored_profiles: list[tuple[float, dict[str, Any]]] = []
    for prof in DIAGNOSTIC_PROFILES:
        if prof["id"] == "safety_loto_isolation" and not query_mentions_safety:
            # Only rank the Chapter 7 safety profile when safety action is indicated/requested
            continue

        kw_score = sum(1.0 for kw in prof["keywords"] if kw in q_lower)
        kw_score += sum(0.5 for kw in prof["keywords"] if kw in " ".join(parsed_symptom.keywords).lower())

        # Boost by matching breached sensors
        sensor_boost = 0.0
        for s_name in prof["preferred_sensors"]:
            s_info = sensors_map.get(s_name, {})
            if s_info.get("status") == "critical":
                sensor_boost += 2.2
            elif s_info.get("status") == "warning":
                sensor_boost += 1.3
            elif s_info.get("trend") in ("rising", "falling", "oscillating"):
                sensor_boost += 0.4

        # Boost by matching manual chunks
        manual_boost = 0.0
        for chunk in manual_chunks:
            if str(chunk.get("section_id", "")) in prof["preferred_sections"]:
                manual_boost += 1.0

        # Boost by matching service history notes
        hist_boost = 0.0
        for rec in records:
            note_txt = f"{rec.get('work_done', '')} {rec.get('technician_notes', '')}".lower()
            if any(k in note_txt for k in prof["keywords"][:6]):
                hist_boost += 0.7

        total = kw_score * 1.4 + sensor_boost + manual_boost + hist_boost
        if prof["id"] == "safety_loto_isolation" and query_mentions_safety:
            total += 5.0
        scored_profiles.append((total, prof))

    scored_profiles.sort(key=lambda x: -x[0])

    # Build top 3 distinct correlations
    correlations: list[dict[str, Any]] = []
    max_raw = max((s for s, _ in scored_profiles), default=1.0) or 1.0

    for idx, (raw_score, prof) in enumerate(scored_profiles[:3]):
        # Pick best matching manual chunk(s)
        ranked_chunks = sorted(
            manual_chunks,
            key=lambda c: -_score_chunk_for_query(c, all_kw + prof["keywords"], prof["preferred_sections"]),
        )
        chosen_chunks = ranked_chunks[:2] if ranked_chunks else []

        # Pick best matching sensor evidence
        chosen_sensors: list[dict[str, Any]] = []
        for s_name in prof["preferred_sensors"]:
            if s_name in sensors_map:
                chosen_sensors.append({"sensor": s_name, **sensors_map[s_name]})
        if not chosen_sensors:
            for s_name, s_info in list(sensors_map.items())[:2]:
                chosen_sensors.append({"sensor": s_name, **s_info})

        # Pick matching history notes
        related_hist: list[str] = []
        for rec in records:
            txt = f"{rec.get('date')}: {rec.get('work_done')} — {rec.get('technician_notes')}"
            if any(k in txt.lower() for k in prof["keywords"][:6]):
                related_hist.append(txt)
        if not related_hist and records:
            r0 = records[0]
            related_hist.append(f"{r0.get('date')}: {r0.get('work_done')} — {r0.get('technician_notes')}")

        # Confidence bounded cleanly in [0.35, 0.95] and strictly monotonic
        base_conf = 0.88 - idx * 0.16
        ratio_adj = 0.06 * (raw_score / max_raw)
        conf = round(max(0.32, min(0.95, base_conf + ratio_adj - (0.04 * idx))), 2)

        correlations.append(
            {
                "profile_id": prof["id"],
                "title": prof["title"],
                "description": prof["description"],
                "recommended_next_step": prof["next_step"],
                "safety_critical": bool(prof["safety_critical"]) or query_mentions_safety and idx == 0 and prof["id"] == "safety_loto_isolation",
                "confidence": conf,
                "manual_chunks": chosen_chunks,
                "sensors": chosen_sensors[:2],
                "related_history": related_hist[:2],
            }
        )

    return correlations


def _build_deterministic_report(
    technician_id: str,
    equipment_info: dict[str, Any],
    parsed_symptom: ParsedSymptom,
    correlations: list[dict[str, Any]],
    manual_chunks: list[dict[str, Any]],
    sensor_data: dict[str, Any],
) -> DiagnosticReport:
    """Construct a fully cited DiagnosticReport from correlated MCP evidence (MOCK_LLM mode)."""
    equipment = Equipment(**equipment_info)
    sensors_map = sensor_data.get("sensors", {}) if sensor_data else {}

    hypotheses: list[Hypothesis] = []
    for idx, corr in enumerate(correlations, start=1):
        chunks = corr.get("manual_chunks") or manual_chunks[:1]
        citations = [
            ManualCitation(
                source_file=str(c["source_file"]),
                section_id=str(c["section_id"]),
                section_title=str(c["section_title"]),
                page=max(1, int(c["page"])),
            )
            for c in chunks[:2]
        ]

        raw_sensors = corr.get("sensors") or []
        if not raw_sensors and sensors_map:
            first_name = next(iter(sensors_map))
            raw_sensors = [{"sensor": first_name, **sensors_map[first_name]}]

        evidences = [
            SensorEvidence(
                sensor=str(s["sensor"]),
                value=float(s["latest"]),
                unit=str(s.get("unit", "unit") or "unit"),
                timestamp=str(s["timestamp"]),
                threshold=str(s.get("threshold", "N/A") or "N/A"),
                status=s.get("status", "normal"),
                trend=s.get("trend", "stable"),
            )
            for s in raw_sensors[:2]
        ]

        hypotheses.append(
            Hypothesis(
                rank=idx,
                title=corr["title"],
                description=corr["description"],
                confidence=float(corr["confidence"]),
                manual_citations=citations,
                sensor_evidence=evidences,
                related_history=corr.get("related_history", []),
                recommended_next_step=corr["recommended_next_step"],
                safety_critical=bool(corr.get("safety_critical", False)),
            )
        )

    top_step = hypotheses[0].recommended_next_step if hypotheses else "Perform standard inspection."
    any_safety = any(h.safety_critical for h in hypotheses)

    return DiagnosticReport(
        technician_id=technician_id,
        equipment=equipment,
        symptom=parsed_symptom.symptom_summary,
        hypotheses=hypotheses,
        suggested_next_step=top_step,
        safety_flag=any_safety,
        requires_senior_engineer=any_safety,
        review_status="pending_review",
    )


def generate_diagnostic_report(
    technician_id: str,
    equipment_info: dict[str, Any],
    parsed_symptom: ParsedSymptom,
    correlations: list[dict[str, Any]],
    manual_chunks: list[dict[str, Any]],
    sensor_data: dict[str, Any],
    service_history: dict[str, Any],
    retry_feedback: str = "",
) -> DiagnosticReport:
    """Run Pydantic AI Agent (output_type=DiagnosticReport) or deterministic fallback in MOCK_LLM mode."""
    if is_mock_mode() or not has_live_api_key():
        return _build_deterministic_report(
            technician_id=technician_id,
            equipment_info=equipment_info,
            parsed_symptom=parsed_symptom,
            correlations=correlations,
            manual_chunks=manual_chunks,
            sensor_data=sensor_data,
        )

    try:
        model_name = get_pydantic_ai_model_name()
        agent: Agent[None, DiagnosticReport] = Agent(
            model=model_name,
            output_type=DiagnosticReport,
            system_prompt=(
                "You are a Siemens Senior Rotating Equipment Diagnostic Engineer. "
                "Produce a DiagnosticReport with 2-3 ranked hypotheses ordered by confidence (0-1). "
                "STRICT CITATION RULE: Every Hypothesis MUST cite >=1 ManualCitation copied EXACTLY "
                "(source_file, section_id, section_title, page) from the PROVIDED RETRIEVED MANUAL CHUNKS, "
                "and >=1 SensorEvidence copied EXACTLY (sensor, value, unit, timestamp, threshold, status, trend) "
                "from the PROVIDED SENSOR TELEMETRY. NEVER invent sections, page numbers, or sensor readings. "
                "Set safety_critical=True ONLY if a recommended action involves shutdown, LOTO, depressurization, "
                "high-voltage isolation, fuel isolation, rotating-machinery disassembly, or Chapter 7 procedures."
            ),
            retries=2,
        )

        prompt_payload = {
            "technician_id": technician_id,
            "equipment": equipment_info,
            "parsed_symptom": parsed_symptom.model_dump(),
            "retrieved_manual_chunks": [
                {
                    "source_file": c["source_file"],
                    "section_id": c["section_id"],
                    "section_title": c["section_title"],
                    "page": c["page"],
                    "safety_critical": c.get("safety_critical", False),
                    "excerpt": c["text"][:500],
                }
                for c in manual_chunks
            ],
            "sensor_telemetry": {
                k: {sk: sv for sk, sv in v.items() if sk != "recent_points"}
                for k, v in (sensor_data.get("sensors") or {}).items()
            },
            "service_history": service_history.get("records", [])[:5],
            "correlation_hints": [
                {"title": c["title"], "confidence": c["confidence"]} for c in correlations
            ],
            "retry_feedback": retry_feedback,
        }

        result = agent.run_sync(json.dumps(prompt_payload, indent=2))
        report = result.output
        report.technician_id = technician_id
        report.equipment = Equipment(**equipment_info)
        return report
    except Exception as exc:
        logger.warning("Pydantic AI generation failed (%s); using deterministic fallback.", exc)
        return _build_deterministic_report(
            technician_id=technician_id,
            equipment_info=equipment_info,
            parsed_symptom=parsed_symptom,
            correlations=correlations,
            manual_chunks=manual_chunks,
            sensor_data=sensor_data,
        )
