"""Mobile-friendly Streamlit UI for the Siemens Equipment Troubleshooting Agent."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st
from langgraph.types import Command
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.graph.builder import build_troubleshooter_graph, create_checkpointer, export_graph_mermaid
from src.guardrails.audit_log import append_audit_record, read_audit_records, verify_audit_chain
from src.guardrails.scope_filter import load_equipment_registry, load_fleet_assignments
from src.mcp_server.client import call_mcp_tool_sync

st.set_page_config(
    page_title="Siemens Equipment Troubleshooter",
    page_icon="⚙️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Mobile-first responsive CSS (375px+ friendly, >=48px touch targets)
st.markdown(
    """
<style>
  .block-container {
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
    padding-left: 0.9rem;
    padding-right: 0.9rem;
    max-width: 760px;
  }
  .stButton > button {
    min-height: 48px;
    font-size: 1rem;
    font-weight: 600;
    border-radius: 10px;
    width: 100%;
  }
  .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] {
    font-size: 1rem !important;
  }
  .hyp-card {
    border: 1px solid #d0d7de;
    border-left: 5px solid #007A87;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.85rem;
    background-color: #f8fbfc;
  }
  .hyp-card-safety {
    border-left-color: #c62828;
    background-color: #fff5f5;
  }
  .safety-banner {
    background-color: #b71c1c;
    color: #ffffff;
    padding: 0.95rem 1rem;
    border-radius: 10px;
    font-weight: 600;
    margin-bottom: 1rem;
  }
  .badge {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.35rem;
  }
  .badge-crit { background: #fdecea; color: #b71c1c; }
  .badge-warn { background: #fff4e5; color: #b25e09; }
  .badge-norm { background: #e8f5e9; color: #1b5e20; }
  @media (max-width: 480px) {
    h1 { font-size: 1.45rem !important; }
    h2 { font-size: 1.2rem !important; }
    h3 { font-size: 1.05rem !important; }
  }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_graph():
    cp = create_checkpointer(use_sqlite=False)
    return build_troubleshooter_graph(checkpointer=cp)


def _init_session_state() -> None:
    defaults = {
        "thread_id": None,
        "graph_result": None,
        "awaiting_review": False,
        "final_decision_done": False,
        "audited_history_views": set(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _build_attachment_context(
    photo_file: object,
    photo_note: str,
    voice_file: object,
    voice_note: str,
) -> str:
    """Extract metadata and field notes from uploaded photo/voice attachments for the agent."""
    parts: list[str] = []
    if photo_file is not None:
        raw_bytes = photo_file.getvalue()  # type: ignore[attr-defined]
        dims = ""
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                dims = f"{img.width}x{img.height} {img.format}"
        except Exception:
            dims = f"{len(raw_bytes)} bytes"
        note_str = f" — Note: {photo_note.strip()}" if photo_note.strip() else ""
        parts.append(f"[Photo Attachment: {getattr(photo_file, 'name', 'photo')} ({dims}){note_str}]")
    elif photo_note.strip():
        parts.append(f"[Visual Observation: {photo_note.strip()}]")

    if voice_file is not None:
        raw_bytes = voice_file.getvalue()  # type: ignore[attr-defined]
        kb = round(len(raw_bytes) / 1024.0, 1)
        note_str = f" — Transcript: {voice_note.strip()}" if voice_note.strip() else ""
        parts.append(f"[Voice Memo: {getattr(voice_file, 'name', 'audio')} ({kb} KB){note_str}]")
    elif voice_note.strip():
        parts.append(f"[Voice Note: {voice_note.strip()}]")

    return " ".join(parts)


def _status_badge(status: str) -> str:
    s = (status or "normal").lower()
    if s == "critical":
        return '<span class="badge badge-crit">CRITICAL</span>'
    if s == "warning":
        return '<span class="badge badge-warn">WARNING</span>'
    return '<span class="badge badge-norm">NORMAL</span>'


def main() -> None:
    _init_session_state()
    fleet = load_fleet_assignments()
    registry = load_equipment_registry()
    graph = get_graph()

    st.title("⚙️ Siemens Equipment Troubleshooter")
    st.caption("Field Diagnostic Copilot • MCP + Partitioned RAG + LangGraph Guardrails")

    # Sidebar: Technician Login
    with st.sidebar:
        st.header("Technician Sign-In")
        tech_ids = list(fleet.keys())
        selected_tech = st.selectbox(
            "Technician ID",
            tech_ids,
            format_func=lambda tid: f"{tid} — {fleet[tid]['name']} ({fleet[tid]['role']})",
        )
        tech_meta = fleet[selected_tech]
        st.info(
            f"**Role:** `{tech_meta['role']}`\n\n"
            f"**Shift:** {tech_meta['shift']}\n\n"
            f"**Assigned:** {', '.join(tech_meta['assigned_equipment'])}"
        )

    assigned_ids = list(tech_meta["assigned_equipment"])
    all_eq_ids = list(registry.keys())

    tab_diag, tab_hist, tab_audit, tab_about = st.tabs(
        ["Diagnose", "History", "Audit Log", "About"]
    )

    # ---------------- TAB 1: DIAGNOSE ----------------
    with tab_diag:
        col_mode1, col_mode2 = st.columns([2, 1])
        with col_mode1:
            eq_choice = st.selectbox(
                "Assigned Equipment",
                assigned_ids,
                format_func=lambda eid: f"{eid} ({registry[eid]['model']} - {registry[eid]['type']})",
            )
        with col_mode2:
            manual_eq_override = st.text_input(
                "Or Enter ID",
                value="",
                placeholder="e.g. CP-3001",
                help="Enter any Equipment ID manually (used to test out-of-scope guardrails).",
            )

        target_eq = (manual_eq_override.strip().upper() or eq_choice).strip()

        symptom_text = st.text_area(
            "Describe Equipment Symptom",
            value="GT-1001 high vibration on bearing 2",
            height=95,
            placeholder="e.g. High vibration on bearing 2 with rising bearing temperature...",
        )

        with st.expander("Optional Field Attachments (Photo / Voice Note)", expanded=False):
            photo_file = st.file_uploader("Upload Inspection Photo (optional)", type=["png", "jpg", "jpeg"])
            photo_note = st.text_input(
                "Photo Observation Note (optional)",
                placeholder="e.g. Oil mist or discoloration near Bearing #2 seal",
            )
            voice_file = st.file_uploader("Attach Voice Memo (optional)", type=["wav", "mp3", "m4a"])
            voice_note = st.text_input(
                "Voice Memo Transcript / Summary (optional)",
                placeholder="e.g. High-pitched whine audible during load ramp",
            )

        diagnose_clicked = st.button("🔍 Diagnose Equipment", type="primary")

        if diagnose_clicked:
            if not symptom_text.strip():
                st.warning("Please enter a symptom description before running diagnostics.")
            else:
                attachment_ctx = _build_attachment_context(photo_file, photo_note, voice_file, voice_note)
                effective_query = (
                    f"{symptom_text.strip()} {attachment_ctx}".strip()
                    if attachment_ctx
                    else symptom_text.strip()
                )
                thread_id = f"ui-{uuid4().hex[:10]}"
                st.session_state["thread_id"] = thread_id
                st.session_state["awaiting_review"] = False
                st.session_state["final_decision_done"] = False

                config = {"configurable": {"thread_id": thread_id}}
                init_state = {
                    "technician_id": selected_tech,
                    "equipment_id": target_eq,
                    "raw_query": effective_query,
                }

                step_labels = {
                    "input_guard": "1. Checking fleet scope & input safety...",
                    "parse_symptom": "2. Parsing symptom & affected subsystem...",
                    "load_equipment_manual": "3. Querying partitioned manual via MCP...",
                    "fetch_sensor_readings": "4. Fetching live sensor telemetry via MCP...",
                    "fetch_service_history": "5. Fetching maintenance history via MCP...",
                    "correlate": "6. Correlating manual, sensors & history...",
                    "rank_hypotheses": "7. Ranking diagnostic hypotheses (Pydantic AI)...",
                    "output_guard": "8. Verifying citations & safety gate...",
                    "technician_review": "9. Waiting for technician review...",
                    "finalize": "10. Finalizing report & audit log...",
                }

                with st.status("Running diagnostic workflow...", expanded=True) as status_box:
                    for event in graph.stream(init_state, config=config, stream_mode="updates"):
                        for node_name in event.keys():
                            if node_name in step_labels:
                                status_box.write(f"✅ {step_labels[node_name]}")
                            elif node_name == "__interrupt__":
                                status_box.write("⏸️ Paused for Technician Review (Human-in-the-Loop)")
                    snapshot = graph.get_state(config)
                    st.session_state["graph_result"] = dict(snapshot.values)
                    st.session_state["awaiting_review"] = bool(snapshot.next)
                    if snapshot.values.get("approval_status") == "refused_scope":
                        status_box.update(label="Request Refused by Scope Filter", state="error")
                    else:
                        status_box.update(label="Diagnostic Analysis Ready for Review", state="complete")

        result_state = st.session_state.get("graph_result")
        if result_state:
            # Friendly out-of-scope or error message
            if result_state.get("approval_status") == "refused_scope":
                st.error(f"🚫 {result_state.get('scope_reason', 'Request outside authorized scope.')}")
                st.info(
                    f"Your assigned equipment IDs: **{', '.join(assigned_ids)}**. "
                    "Select an assigned unit or ask a Senior Engineer."
                )
            else:
                report = result_state.get("report") or {}
                sensor_data = result_state.get("sensor_data") or {}
                sensors_map = sensor_data.get("sensors") or {}

                # Safety Banner
                if result_state.get("safety_flag") or report.get("safety_flag"):
                    st.markdown(
                        f"""
                        <div class="safety-banner">
                          🚨 SAFETY-CRITICAL INTERVENTION DETECTED<br/>
                          <span style="font-weight:400; font-size:0.92rem;">
                            Triggers: {', '.join(result_state.get('safety_reasons', []) or ['Safety-Critical Procedure'])}<br/>
                            Action is BLOCKED until a <b>Senior Engineer</b> reviews and authorizes it.
                          </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # Equipment summary banner
                eq_meta = report.get("equipment") or {}
                st.subheader(
                    f"Diagnostic Report `{report.get('report_id', '')}` — "
                    f"{eq_meta.get('equipment_id', target_eq)} ({eq_meta.get('model', '')})"
                )
                st.caption(
                    f"Location: {eq_meta.get('location', 'N/A')} • "
                    f"Status: {report.get('review_status', result_state.get('approval_status', 'pending_review'))}"
                )

                # Ranked Hypotheses Cards
                for hyp in report.get("hypotheses", []):
                    is_crit = bool(hyp.get("safety_critical"))
                    card_cls = "hyp-card hyp-card-safety" if is_crit else "hyp-card"
                    conf_pct = int(round(float(hyp.get("confidence", 0)) * 100))

                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                          <strong>#{hyp.get('rank')} — {hyp.get('title')}</strong>
                          {'<span class="badge badge-crit">SAFETY-CRITICAL</span>' if is_crit else ''}
                          <br/><span style="font-size:0.9rem; color:#334;">{hyp.get('description')}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(conf_pct / 100.0, text=f"Confidence: {conf_pct}%")
                    st.markdown(f"**Recommended Next Step:** {hyp.get('recommended_next_step')}")

                    with st.expander(f"Evidence — Citations & Live Sensor Chart (#{hyp.get('rank')})", expanded=(hyp.get("rank") == 1)):
                        st.markdown("**Manual Citations:**")
                        for cit in hyp.get("manual_citations", []):
                            st.write(
                                f"- 📄 `{cit['source_file']}` — **§{cit['section_id']} {cit['section_title']}** (Page {cit['page']})"
                            )

                        st.markdown("**Sensor Evidence:**")
                        for ev in hyp.get("sensor_evidence", []):
                            s_name = ev["sensor"]
                            st.markdown(
                                f"{_status_badge(ev['status'])} **{s_name}**: `{ev['value']} {ev['unit']}` "
                                f"(Trend: *{ev['trend']}*, Limit: `{ev['threshold']}`, Time: `{ev['timestamp']}`)",
                                unsafe_allow_html=True,
                            )
                            pts = (sensors_map.get(s_name) or {}).get("recent_points") or []
                            if pts:
                                df_chart = pd.DataFrame(pts)
                                df_chart["timestamp"] = pd.to_datetime(df_chart["timestamp"])
                                df_chart = df_chart.set_index("timestamp")
                                st.line_chart(df_chart["value"], height=140)

                        if hyp.get("related_history"):
                            st.markdown("**Related Service History:**")
                            for note in hyp["related_history"]:
                                st.write(f"- 🛠️ {note}")

                # Human Review Panel (LangGraph interrupt resume)
                st.divider()
                st.subheader("Technician Review & Sign-Off")

                if st.session_state.get("awaiting_review") and not st.session_state.get("final_decision_done"):
                    safety_active = bool(result_state.get("safety_flag"))
                    reviewer_id = selected_tech
                    reviewer_role = tech_meta["role"]

                    senior_pin: str | None = None
                    require_pin = False
                    if safety_active and reviewer_role != "senior_engineer":
                        st.warning(
                            f"⚠️ Logged in as `{selected_tech}` (`{reviewer_role}`). "
                            "Safety-critical actions require a `senior_engineer` to approve."
                        )
                        sr_candidates = [
                            tid for tid, m in fleet.items() if m.get("role") == "senior_engineer"
                        ]
                        use_sr = st.checkbox("Authorize with Senior Engineer co-sign", value=False)
                        if use_sr and sr_candidates:
                            reviewer_id = st.selectbox("Senior Engineer ID", sr_candidates)
                            reviewer_role = "senior_engineer"
                            senior_pin = st.text_input(
                                "Senior Engineer Authorization PIN",
                                type="password",
                                help="Demo Senior Engineer PIN for eng_01 is 4829 (configurable via SENIOR_ENGINEER_PIN).",
                            )
                            require_pin = True

                    review_notes = st.text_input(
                        "Review Notes",
                        placeholder="Optional field verification notes...",
                    )

                    c1, c2, c3 = st.columns(3)
                    decision_to_send = None
                    with c1:
                        if st.button("✅ Approve", key="btn_approve"):
                            decision_to_send = "approve"
                    with c2:
                        if st.button("❌ Reject", key="btn_reject"):
                            decision_to_send = "reject"
                    with c3:
                        if st.button("❓ Need Info", key="btn_info"):
                            decision_to_send = "request_info"

                    if decision_to_send:
                        config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
                        resumed = graph.invoke(
                            Command(
                                resume={
                                    "decision": decision_to_send,
                                    "reviewer_id": reviewer_id,
                                    "reviewer_role": reviewer_role,
                                    "senior_pin": senior_pin,
                                    "require_pin": require_pin,
                                    "notes": review_notes,
                                }
                            ),
                            config=config,
                        )
                        st.session_state["graph_result"] = resumed
                        st.session_state["awaiting_review"] = False
                        st.session_state["final_decision_done"] = True
                        st.rerun()
                else:
                    final_status = result_state.get("approval_status", "unknown")
                    final_rep = result_state.get("report") or {}
                    if final_status == "approved":
                        st.success(
                            f"✅ Approved by `{result_state.get('reviewer_id')}` ({result_state.get('reviewer_role')}). "
                            f"Next Step: {final_rep.get('suggested_next_step', '')}"
                        )
                    elif final_status == "blocked_safety":
                        st.error(
                            f"🛑 BLOCKED BY SAFETY GATE: {final_rep.get('suggested_next_step', '')}"
                        )
                    elif final_status == "rejected":
                        st.warning(f"❌ Report rejected by `{result_state.get('reviewer_id')}`.")
                    elif final_status == "needs_more_info":
                        st.info("❓ Technician requested additional diagnostic information.")

    # ---------------- TAB 2: HISTORY ----------------
    with tab_hist:
        st.subheader("Equipment Service History & Live Telemetry")
        col_h1, col_h2 = st.columns([3, 1])
        with col_h1:
            hist_eq = st.selectbox("Select Assigned Unit", assigned_ids, key="hist_eq_select")
        with col_h2:
            st.write("")
            refresh_hist = st.button("🔄 Refresh", key="btn_refresh_hist")
        try:
            eq_info = call_mcp_tool_sync("get_equipment_info", {"equipment_id": hist_eq})
            st.write(
                f"**Model:** {eq_info['model']} • **Type:** {eq_info['type']} • "
                f"**Installed:** {eq_info['install_date']} • **Status:** {eq_info['status']}"
            )
            st.caption(f"Location: {eq_info['location']}")

            hist = call_mcp_tool_sync("get_service_history", {"equipment_id": hist_eq, "limit": 10})
            for rec in hist.get("records", []):
                with st.container(border=True):
                    st.markdown(f"**{rec['date']} — {rec['work_done']}**")
                    if rec.get("parts_replaced"):
                        st.write(f"Parts Replaced: {', '.join(rec['parts_replaced'])}")
                    st.caption(rec.get("technician_notes", ""))

            st.markdown("### Latest Sensor Snapshot (60-min window)")
            sensors = call_mcp_tool_sync(
                "get_sensor_readings",
                {"equipment_id": hist_eq, "sensors": None, "window_minutes": 60},
            )

            # Audit direct MCP calls made from History tab
            view_key = (selected_tech, hist_eq)
            if refresh_hist or view_key not in st.session_state["audited_history_views"]:
                append_audit_record(
                    {
                        "event_type": "history_view",
                        "run_id": f"HIST-{uuid4().hex[:8].upper()}",
                        "technician_id": selected_tech,
                        "equipment_id": hist_eq,
                        "query": f"History & telemetry inspection for {hist_eq}",
                        "tools_called": [
                            {"tool": "get_equipment_info", "args": {"equipment_id": hist_eq}},
                            {"tool": "get_service_history", "args": {"equipment_id": hist_eq, "limit": 10}},
                            {"tool": "get_sensor_readings", "args": {"equipment_id": hist_eq, "sensors": None, "window_minutes": 60}},
                        ],
                        "retrieved_sections": [],
                        "hypotheses": [],
                        "dropped_hypotheses": [],
                        "retry_count": 0,
                        "guardrail_decisions": {"scope_allowed": True, "source": "ui_history_tab"},
                        "approvals": None,
                        "audit_trail": [],
                        "final_output": {
                            "status": "history_viewed",
                            "breached_sensors": sensors.get("breached_sensors", []),
                        },
                    }
                )
                st.session_state["audited_history_views"].add(view_key)
            rows = []
            for sname, sinfo in (sensors.get("sensors") or {}).items():
                rows.append(
                    {
                        "Sensor": sname,
                        "Latest": f"{sinfo['latest']} {sinfo['unit']}",
                        "Mean": sinfo["mean"],
                        "Min/Max": f"{sinfo['min']} / {sinfo['max']}",
                        "Trend": sinfo["trend"],
                        "Status": sinfo["status"].upper(),
                    }
                )
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"Failed to load history via MCP: {exc}")

    # ---------------- TAB 3: AUDIT LOG ----------------
    with tab_audit:
        st.subheader("Tamper-Evident Append-Only Audit Log")
        chain_status = verify_audit_chain()
        if chain_status["total_entries"] > 0:
            if chain_status["valid"]:
                st.success(f"🔒 SHA-256 Hash Chain Verified ({chain_status['total_entries']} entries intact)")
            else:
                st.error(
                    f"🚨 Audit Log Integrity Violation Detected: {'; '.join(chain_status['errors'][:3])}"
                )

        records = read_audit_records(limit=500)
        if not records:
            st.info("No audit log entries recorded yet. Run a diagnosis first.")
        else:
            fcol1, fcol2, fcol3 = st.columns(3)
            with fcol1:
                filter_tech = st.selectbox(
                    "Filter Technician",
                    ["ALL"] + sorted({str(r.get("technician_id", "")) for r in records if r.get("technician_id")}),
                )
            with fcol2:
                filter_eq = st.selectbox(
                    "Filter Equipment",
                    ["ALL"] + sorted({str(r.get("equipment_id", "")) for r in records if r.get("equipment_id")}),
                )
            with fcol3:
                filter_event = st.selectbox(
                    "Filter Event Type",
                    ["ALL"] + sorted({str(r.get("event_type", "finalized")) for r in records}),
                )
            search_kw = st.text_input("Search Audit Log (query, run_id, section, notes)", value="")

            filtered = []
            kw_low = search_kw.strip().lower()
            for r in records:
                if filter_tech != "ALL" and r.get("technician_id") != filter_tech:
                    continue
                if filter_eq != "ALL" and r.get("equipment_id") != filter_eq:
                    continue
                if filter_event != "ALL" and r.get("event_type", "finalized") != filter_event:
                    continue
                if kw_low and kw_low not in json.dumps(r, default=str).lower():
                    continue
                filtered.append(r)

            st.caption(f"Showing {len(filtered)} of {len(records)} audit records")

            # Export controls (JSONL + CSV)
            dcol1, dcol2 = st.columns(2)
            with dcol1:
                audit_file_path = get_settings().audit_log_path
                raw_jsonl = audit_file_path.read_text(encoding="utf-8") if audit_file_path.exists() else ""
                st.download_button(
                    "⬇️ Export Full JSONL",
                    data=raw_jsonl,
                    file_name="audit_log.jsonl",
                    mime="application/jsonl",
                )
            with dcol2:
                csv_rows = [
                    {
                        "timestamp": r.get("timestamp"),
                        "event_type": r.get("event_type", "finalized"),
                        "run_id": r.get("run_id"),
                        "technician_id": r.get("technician_id"),
                        "equipment_id": r.get("equipment_id"),
                        "query": r.get("query"),
                        "retry_count": r.get("retry_count", 0),
                        "status": (r.get("final_output") or {}).get(
                            "review_status", (r.get("final_output") or {}).get("status", "")
                        ),
                        "entry_hash": r.get("entry_hash", ""),
                    }
                    for r in filtered
                ]
                csv_bytes = pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Export Filtered CSV",
                    data=csv_bytes,
                    file_name="audit_log_export.csv",
                    mime="text/csv",
                )

            for rec in filtered:
                final_out = rec.get("final_output") or {}
                ev_type = rec.get("event_type", "finalized")
                status_lbl = final_out.get("review_status", final_out.get("status", "N/A"))
                with st.expander(
                    f"[{rec.get('timestamp', '')[:19]}] ({ev_type}) {rec.get('technician_id')} → "
                    f"{rec.get('equipment_id')} | Status: {status_lbl}"
                ):
                    st.write(f"**Run ID:** `{rec.get('run_id')}` • **Retries:** `{rec.get('retry_count', 0)}`")
                    st.write(f"**Query:** {rec.get('query')}")
                    st.write(f"**Guardrails:** `{rec.get('guardrail_decisions')}`")
                    st.write(f"**Tools Called:** `{rec.get('tools_called')}`")
                    st.write(f"**Retrieved Sections:** {rec.get('retrieved_sections')}")
                    if rec.get("dropped_hypotheses"):
                        st.write(f"**Dropped Hypotheses (Citation Retry):** `{rec.get('dropped_hypotheses')}`")
                    st.write(f"**Approvals:** `{rec.get('approvals')}`")
                    if rec.get("audit_trail"):
                        st.write(f"**Node Trace ({len(rec['audit_trail'])} steps):** `{[e.get('node') for e in rec['audit_trail']]}`")
                    st.caption(f"prev_hash: `{str(rec.get('prev_hash', ''))[:16]}...` • entry_hash: `{str(rec.get('entry_hash', ''))[:16]}...`")

    # ---------------- TAB 4: ABOUT ----------------
    with tab_about:
        st.subheader("About Siemens Equipment Troubleshooting Agent")
        st.markdown(
            """
            - **Partitioned RAG:** One ChromaDB collection per Siemens equipment model (`SGT-800`, `SST-400`, `STC-SV`) using local `all-MiniLM-L6-v2` embeddings.
            - **MCP Tools (FastMCP stdio):** All manual, sensor, history, and fleet queries execute over the official `mcp` stdio protocol.
            - **LangGraph Workflow:** 10-node stateful pipeline with `interrupt()` human-in-the-loop review and citation retry loop.
            - **Guardrails:** Fleet scope filter, strict manual+sensor citation grounding, Senior-Engineer safety gate, and append-only JSONL audit trail.
            """
        )
        with st.expander("LangGraph Architecture (Mermaid)"):
            st.code(export_graph_mermaid(), language="mermaid")


if __name__ == "__main__":
    main()
