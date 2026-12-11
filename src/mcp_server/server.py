"""Custom FastMCP stdio server exposing Siemens equipment manuals, telemetry, and fleet tools."""

from __future__ import annotations

import logging
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.mcp_server import tools

logging.basicConfig(level=logging.INFO)

mcp = FastMCP("siemens-equipment-troubleshooter")


@mcp.tool()
def search_manual(equipment_model: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search the partitioned ChromaDB manual collection for a specific Siemens equipment model.

    Args:
        equipment_model: Equipment model name ('SGT-800', 'SST-400', or 'STC-SV').
        query: Diagnostic search query (symptom, alarm code, subsystem, or procedure).
        top_k: Number of top matching manual sections to retrieve (default 5).
    """
    return tools.search_manual(equipment_model=equipment_model, query=query, top_k=top_k)


@mcp.tool()
def get_sensor_readings(
    equipment_id: str,
    sensors: list[str] | None = None,
    window_minutes: int = 60,
) -> dict[str, Any]:
    """Get live/recent sensor statistics (latest, min, max, mean, trend, threshold status) for an equipment ID.

    Args:
        equipment_id: Registered equipment unit ID (e.g., 'GT-1001').
        sensors: Optional list of sensor names; pass null/None for all sensors.
        window_minutes: Trailing window in minutes (default 60).
    """
    return tools.get_sensor_readings(
        equipment_id=equipment_id,
        sensors=sensors,
        window_minutes=window_minutes,
    )


@mcp.tool()
def get_service_history(equipment_id: str, limit: int = 10) -> dict[str, Any]:
    """Fetch recent maintenance and service history logs for an equipment unit.

    Args:
        equipment_id: Registered equipment unit ID (e.g., 'GT-1001').
        limit: Maximum number of records to return (default 10).
    """
    return tools.get_service_history(equipment_id=equipment_id, limit=limit)


@mcp.tool()
def get_equipment_info(equipment_id: str) -> dict[str, Any]:
    """Fetch registered metadata (model, type, location, install_date, status) for an equipment unit.

    Args:
        equipment_id: Registered equipment unit ID (e.g., 'GT-1001').
    """
    return tools.get_equipment_info(equipment_id=equipment_id)


@mcp.tool()
def list_equipment_for_technician(technician_id: str) -> dict[str, Any]:
    """List assigned equipment IDs, roles, and metadata for a technician or senior engineer.

    Args:
        technician_id: Technician identifier (e.g., 'tech_01', 'eng_01').
    """
    return tools.list_equipment_for_technician(technician_id=technician_id)


def main() -> None:
    """Run FastMCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
