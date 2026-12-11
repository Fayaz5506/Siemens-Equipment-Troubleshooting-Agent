"""Citation enforcement guardrail: ensures every hypothesis is grounded in retrieved manuals & live sensors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.schemas import Hypothesis, ManualCitation, SensorEvidence


@dataclass
class CitationCheckResult:
    valid_hypotheses: list[Hypothesis] = field(default_factory=list)
    dropped_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    passed: bool = True
    reasons: list[str] = field(default_factory=list)


def verify_citations(
    hypotheses: list[Hypothesis],
    retrieved_chunks: list[dict[str, Any]],
    sensor_data: dict[str, Any],
) -> CitationCheckResult:
    """Validate that every hypothesis has >=1 real manual citation and >=1 real sensor evidence item."""
    if not hypotheses:
        return CitationCheckResult(
            valid_hypotheses=[],
            dropped_hypotheses=[],
            passed=False,
            reasons=["No hypotheses provided for citation verification."],
        )

    # Index retrieved manual chunks for strict (source_file, section_id, page) verification
    valid_chunk_keys: set[tuple[str, str, int]] = set()
    for chunk in retrieved_chunks:
        src = str(chunk.get("source_file", "")).strip()
        sec_id = str(chunk.get("section_id", "")).strip()
        page = int(chunk.get("page", 0) or 0)
        if src and sec_id and page >= 1:
            valid_chunk_keys.add((src, sec_id, page))

    # Index sensor readings
    sensors_map: dict[str, dict[str, Any]] = sensor_data.get("sensors", {}) if sensor_data else {}

    valid_hyps: list[Hypothesis] = []
    dropped: list[dict[str, Any]] = []
    reasons: list[str] = []

    for hyp in hypotheses:
        verified_manual: list[ManualCitation] = []
        verified_sensor: list[SensorEvidence] = []
        hyp_errors: list[str] = []

        for cit in hyp.manual_citations:
            key_exact = (cit.source_file.strip(), cit.section_id.strip(), int(cit.page))
            if key_exact in valid_chunk_keys:
                verified_manual.append(cit)
            else:
                hyp_errors.append(
                    f"Hallucinated manual citation {cit.source_file} §{cit.section_id} p.{cit.page}"
                )

        for ev in hyp.sensor_evidence:
            s_name = ev.sensor.strip()
            if s_name not in sensors_map:
                hyp_errors.append(f"Hallucinated sensor '{s_name}' not present in telemetry")
                continue
            s_info = sensors_map[s_name]
            latest_val = float(s_info.get("latest", ev.value))
            s_min = float(s_info.get("min", latest_val))
            s_max = float(s_info.get("max", latest_val))
            # Value must match telemetry within the observed window range (plus tiny float tolerance)
            if (s_min - 0.5) <= float(ev.value) <= (s_max + 0.5):
                verified_sensor.append(ev)
            else:
                hyp_errors.append(
                    f"Sensor '{s_name}' cited value {ev.value} outside observed window [{s_min}, {s_max}]"
                )

        if verified_manual and verified_sensor:
            # Keep only verified citations on the surviving hypothesis
            clean_hyp = hyp.model_copy(
                update={
                    "manual_citations": verified_manual,
                    "sensor_evidence": verified_sensor,
                }
            )
            valid_hyps.append(clean_hyp)
        else:
            if not verified_manual:
                hyp_errors.append("Missing valid manual citation")
            if not verified_sensor:
                hyp_errors.append("Missing valid sensor reading citation")
            dropped.append({"title": hyp.title, "errors": hyp_errors})
            reasons.extend(hyp_errors)

    # Re-number ranks sequentially after filtering
    valid_hyps.sort(key=lambda h: (-h.confidence, h.rank))
    for i, h in enumerate(valid_hyps, start=1):
        h.rank = i

    passed = len(valid_hyps) > 0 and len(dropped) == 0
    return CitationCheckResult(
        valid_hypotheses=valid_hyps,
        dropped_hypotheses=dropped,
        passed=passed,
        reasons=reasons,
    )
