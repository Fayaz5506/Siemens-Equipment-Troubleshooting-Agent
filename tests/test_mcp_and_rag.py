"""Tests for FastMCP tools over stdio and ChromaDB model partition isolation."""

from __future__ import annotations

import pytest

from src.mcp_server.client import call_mcp_tool_sync, list_mcp_tools_sync
from src.rag.vectorstore import get_collection_name, search_manual_partition


def test_mcp_server_exposes_all_five_tools() -> None:
    tools = list_mcp_tools_sync()
    expected = {
        "search_manual",
        "get_sensor_readings",
        "get_service_history",
        "get_equipment_info",
        "list_equipment_for_technician",
    }
    assert expected.issubset(set(tools))


def test_mcp_tools_roundtrip_over_stdio() -> None:
    info = call_mcp_tool_sync("get_equipment_info", {"equipment_id": "GT-1001"})
    assert info["model"] == "SGT-800"

    fleet = call_mcp_tool_sync("list_equipment_for_technician", {"technician_id": "tech_01"})
    assert "GT-1001" in fleet["assigned_equipment_ids"]
    assert fleet["role"] == "technician"

    sensors = call_mcp_tool_sync(
        "get_sensor_readings",
        {"equipment_id": "GT-1001", "sensors": ["vibration_mm_s", "bearing_temp_C"], "window_minutes": 60},
    )
    assert "vibration_mm_s" in sensors["sensors"]
    assert sensors["sensors"]["vibration_mm_s"]["status"] == "critical"

    history = call_mcp_tool_sync("get_service_history", {"equipment_id": "GT-1001", "limit": 5})
    assert history["count"] >= 2

    chunks = call_mcp_tool_sync(
        "search_manual",
        {"equipment_model": "SGT-800", "query": "high bearing vibration bearing 2", "top_k": 3},
    )
    assert len(chunks) > 0
    assert any(c["section_id"] == "5.3.2" for c in chunks)


def test_vector_partition_isolation_across_models() -> None:
    # Gas turbine query must NEVER return steam turbine or compressor manual chunks
    gt_chunks = search_manual_partition("SGT-800", "compressor surge inlet pressure", top_k=5)
    assert gt_chunks
    assert all(c["source_file"] == "SGT-800_Manual.pdf" for c in gt_chunks)
    assert all(c["equipment_model"] == "SGT-800" for c in gt_chunks)

    # Steam turbine query must NEVER return gas turbine or compressor chunks
    st_chunks = search_manual_partition("SST-400", "high bearing vibration", top_k=5)
    assert st_chunks
    assert all(c["source_file"] == "SST-400_Manual.pdf" for c in st_chunks)

    # Compressor query must NEVER return turbine chunks
    cp_chunks = search_manual_partition("STC-SV", "exhaust gas temperature bearing", top_k=5)
    assert cp_chunks
    assert all(c["source_file"] == "STC-SV_Manual.pdf" for c in cp_chunks)

    with pytest.raises(ValueError):
        get_collection_name("UNKNOWN-MODEL")
