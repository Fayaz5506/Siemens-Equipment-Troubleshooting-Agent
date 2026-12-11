"""LangGraph state machine assembly, checkpointer setup, and Mermaid diagram exporter."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.config import get_settings
from src.graph.nodes import (
    correlate_node,
    fetch_sensor_readings_node,
    fetch_service_history_node,
    finalize_node,
    input_guard_node,
    load_equipment_manual_node,
    output_guard_node,
    parse_symptom_node,
    rank_hypotheses_node,
    technician_review_node,
)
from src.graph.state import TroubleshooterState


def _route_after_input_guard(state: TroubleshooterState) -> str:
    return "parse_symptom" if state.get("scope_allowed") else END


def _route_after_output_guard(state: TroubleshooterState) -> str:
    if (
        not state.get("citation_valid", False)
        and state.get("citation_feedback")
        and int(state.get("retry_count", 0)) <= 2
    ):
        return "rank_hypotheses"
    if not state.get("hypotheses"):
        return "finalize"
    return "technician_review"


def create_checkpointer(use_sqlite: bool = False, db_path: Path | None = None) -> Any:
    """Create a LangGraph checkpointer (MemorySaver by default, or SqliteSaver for disk persistence)."""
    if not use_sqlite:
        return MemorySaver()
    target = db_path or get_settings().checkpoint_db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    return SqliteSaver(conn)


def build_troubleshooter_graph(checkpointer: Any = None) -> Any:
    """Construct and compile the 10-node Siemens Troubleshooting LangGraph workflow."""
    builder = StateGraph(TroubleshooterState)

    builder.add_node("input_guard", input_guard_node)
    builder.add_node("parse_symptom", parse_symptom_node)
    builder.add_node("load_equipment_manual", load_equipment_manual_node)
    builder.add_node("fetch_sensor_readings", fetch_sensor_readings_node)
    builder.add_node("fetch_service_history", fetch_service_history_node)
    builder.add_node("correlate", correlate_node)
    builder.add_node("rank_hypotheses", rank_hypotheses_node)
    builder.add_node("output_guard", output_guard_node)
    builder.add_node("technician_review", technician_review_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        _route_after_input_guard,
        {"parse_symptom": "parse_symptom", END: END},
    )
    builder.add_edge("parse_symptom", "load_equipment_manual")
    builder.add_edge("load_equipment_manual", "fetch_sensor_readings")
    builder.add_edge("fetch_sensor_readings", "fetch_service_history")
    builder.add_edge("fetch_service_history", "correlate")
    builder.add_edge("correlate", "rank_hypotheses")
    builder.add_edge("rank_hypotheses", "output_guard")
    builder.add_conditional_edges(
        "output_guard",
        _route_after_output_guard,
        {
            "rank_hypotheses": "rank_hypotheses",
            "technician_review": "technician_review",
            "finalize": "finalize",
        },
    )
    builder.add_edge("technician_review", "finalize")
    builder.add_edge("finalize", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=cp)


def export_graph_mermaid(output_path: Path | None = None) -> str:
    """Generate the Mermaid diagram definition for the compiled LangGraph workflow."""
    graph = build_troubleshooter_graph()
    mermaid_str = graph.get_graph().draw_mermaid()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(mermaid_str, encoding="utf-8")
    return mermaid_str
