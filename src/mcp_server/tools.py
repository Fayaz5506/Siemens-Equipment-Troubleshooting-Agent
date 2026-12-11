"""Typed tool implementations exposed by the Siemens Equipment MCP server."""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.config import get_settings


def _load_registry() -> dict[str, Any]:
    path = get_settings().equipment_registry_path
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_fleet() -> dict[str, Any]:
    path = get_settings().fleet_assignments_path
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _evaluate_sensor_status(value: float, th: dict[str, Any]) -> tuple[str, str]:
    """Evaluate sensor reading against threshold dict -> (status, threshold_str)."""
    direction = th.get("direction", "high")
    unit = th.get("unit", "")
    if direction == "high":
        warn = float(th["warning"])
        crit = float(th["critical"])
        t_str = f"warn >= {warn} {unit}, crit >= {crit} {unit}"
        if value >= crit:
            return "critical", t_str
        if value >= warn:
            return "warning", t_str
        return "normal", t_str
    elif direction == "low":
        warn = float(th["warning"])
        crit = float(th["critical"])
        t_str = f"warn < {warn} {unit}, crit < {crit} {unit}"
        if value <= crit:
            return "critical", t_str
        if value <= warn:
            return "warning", t_str
        return "normal", t_str
    else:  # band (e.g., rpm)
        n_min = float(th["normal_min"])
        n_max = float(th["normal_max"])
        warn = float(th["warning"])
        crit = float(th["critical"])
        t_str = f"normal {n_min}-{n_max} {unit}, crit > {crit} {unit}"
        if value >= crit or value <= n_min * 0.85:
            return "critical", t_str
        if value >= warn or value < n_min or value > n_max:
            return "warning", t_str
        return "normal", t_str


def _compute_trend(values: list[float]) -> str:
    """Classify a numeric window series into rising, falling, oscillating, or stable."""
    if len(values) < 4:
        return "stable"
    mid = len(values) // 2
    first_mean = statistics.mean(values[:mid])
    second_mean = statistics.mean(values[mid:])
    overall_mean = statistics.mean(values) or 1.0
    rel_change = (second_mean - first_mean) / abs(overall_mean)

    # Check high-frequency sign flips (oscillation)
    diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    flips = sum(1 for i in range(len(diffs) - 1) if diffs[i] * diffs[i + 1] < 0)
    stdev = statistics.pstdev(values)
    if flips > len(diffs) * 0.55 and stdev / (abs(overall_mean) or 1.0) > 0.03 and abs(rel_change) < 0.08:
        return "oscillating"
    if rel_change >= 0.04:
        return "rising"
    if rel_change <= -0.04:
        return "falling"
    return "stable"


def search_manual(
    equipment_model: str,
    query: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Search the partitioned ChromaDB equipment manual collection for a given Siemens model.

    Args:
        equipment_model: Equipment model identifier (e.g., 'SGT-800', 'SST-400', 'STC-SV').
        query: Diagnostic search query (symptom, component, alarm code, or procedure).
        top_k: Maximum number of manual chunks to return (default 5).

    Returns:
        List of dicts with text, section_id, section_title, page, source_file, score, safety_critical.
    """
    from src.rag.vectorstore import search_manual_partition

    return search_manual_partition(
        equipment_model=equipment_model,
        query=query,
        top_k=max(1, min(int(top_k), 15)),
    )


def get_sensor_readings(
    equipment_id: str,
    sensors: list[str] | None = None,
    window_minutes: int = 60,
) -> dict[str, Any]:
    """Retrieve recent telemetry statistics, trends, and threshold breach flags for an equipment unit.

    Args:
        equipment_id: Registered equipment identifier (e.g., 'GT-1001').
        sensors: Optional list of specific sensor tag names; None returns all available sensors.
        window_minutes: Trailing time window in minutes relative to the latest sample (default 60).

    Returns:
        Dict containing equipment_id, model, window_minutes, latest_timestamp, and per-sensor stats.
    """
    settings = get_settings()
    eq_id = equipment_id.strip().upper()
    registry = _load_registry()
    if eq_id not in registry:
        raise ValueError(f"Unknown equipment_id '{equipment_id}'")

    csv_path = settings.sensors_dir / f"{eq_id}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Sensor CSV not found for {eq_id}: {csv_path}")

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return {"equipment_id": eq_id, "sensors": {}, "breached_sensors": []}

    latest_ts = datetime.fromisoformat(rows[-1]["timestamp"])
    cutoff = latest_ts - timedelta(minutes=max(1, int(window_minutes)))
    window_rows = [
        r for r in rows if datetime.fromisoformat(r["timestamp"]) >= cutoff
    ] or rows[-min(len(rows), 60):]

    available_cols = [c for c in rows[0].keys() if c != "timestamp"]
    selected_cols = (
        [s for s in sensors if s in available_cols] if sensors else available_cols
    )

    thresholds = registry[eq_id].get("thresholds", {})
    sensor_stats: dict[str, dict[str, Any]] = {}
    breached: list[str] = []

    for col in selected_cols:
        vals = [float(r[col]) for r in window_rows]
        latest_val = vals[-1]
        th = thresholds.get(col, {"unit": "unit", "warning": 999999, "critical": 999999, "direction": "high"})
        status, threshold_str = _evaluate_sensor_status(latest_val, th)
        trend = _compute_trend(vals)
        is_breached = status in ("warning", "critical")
        if is_breached:
            breached.append(col)

        recent_points = [
            {"timestamp": r["timestamp"], "value": float(r[col])}
            for r in window_rows[-30:]
        ]

        sensor_stats[col] = {
            "latest": round(latest_val, 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
            "mean": round(statistics.mean(vals), 3),
            "trend": trend,
            "unit": th.get("unit", ""),
            "threshold": threshold_str,
            "status": status,
            "breached": is_breached,
            "timestamp": window_rows[-1]["timestamp"],
            "recent_points": recent_points,
        }

    return {
        "equipment_id": eq_id,
        "model": registry[eq_id]["model"],
        "window_minutes": window_minutes,
        "latest_timestamp": window_rows[-1]["timestamp"],
        "breached_sensors": breached,
        "sensors": sensor_stats,
    }


def get_service_history(
    equipment_id: str,
    limit: int = 10,
) -> dict[str, Any]:
    """Retrieve recent maintenance, inspection, and part replacement records for an equipment unit.

    Args:
        equipment_id: Registered equipment identifier (e.g., 'GT-1001').
        limit: Maximum number of service history entries to return (default 10).

    Returns:
        Dict with equipment_id, model, and list of chronological service records (newest first).
    """
    settings = get_settings()
    eq_id = equipment_id.strip().upper()
    hist_path = settings.history_dir / f"{eq_id}.json"
    if not hist_path.exists():
        raise FileNotFoundError(f"Service history not found for {eq_id}: {hist_path}")

    with hist_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("records", [])[: max(1, int(limit))]
    return {
        "equipment_id": eq_id,
        "model": data.get("model", ""),
        "count": len(records),
        "records": records,
    }


def get_equipment_info(equipment_id: str) -> dict[str, Any]:
    """Retrieve equipment metadata including model, type, plant location, install date, and status.

    Args:
        equipment_id: Registered equipment identifier (e.g., 'GT-1001').

    Returns:
        Dict with equipment_id, model, type, location, install_date, and status.
    """
    eq_id = equipment_id.strip().upper()
    registry = _load_registry()
    if eq_id not in registry:
        raise ValueError(f"Unknown equipment_id '{equipment_id}'")

    info = dict(registry[eq_id])
    info.pop("thresholds", None)
    return info


def list_equipment_for_technician(technician_id: str) -> dict[str, Any]:
    """List the equipment IDs and metadata assigned to a field technician or senior engineer.

    Args:
        technician_id: Technician identifier (e.g., 'tech_01', 'eng_01').

    Returns:
        Dict with technician_id, name, role, shift, and list of assigned equipment details.
    """
    tech_id = technician_id.strip()
    fleet = _load_fleet()
    if tech_id not in fleet:
        raise ValueError(f"Unknown technician_id '{technician_id}'")

    registry = _load_registry()
    entry = dict(fleet[tech_id])
    assigned_details = []
    for eq_id in entry.get("assigned_equipment", []):
        if eq_id in registry:
            meta = dict(registry[eq_id])
            meta.pop("thresholds", None)
            assigned_details.append(meta)

    return {
        "technician_id": tech_id,
        "name": entry.get("name", ""),
        "role": entry.get("role", "technician"),
        "shift": entry.get("shift", ""),
        "assigned_equipment_ids": entry.get("assigned_equipment", []),
        "equipment": assigned_details,
    }
