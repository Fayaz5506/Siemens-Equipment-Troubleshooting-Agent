"""Generate realistic synthetic manuals (PDFs), sensor CSVs, service history JSONs,
equipment registry, and fleet assignments for Siemens industrial equipment.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MANUALS_DIR = DATA_DIR / "manuals"
SENSORS_DIR = DATA_DIR / "sensors"
HISTORY_DIR = DATA_DIR / "service_history"


EQUIPMENT_FLEET: dict[str, dict[str, Any]] = {
    "GT-1001": {
        "equipment_id": "GT-1001",
        "model": "SGT-800",
        "type": "Gas Turbine",
        "location": "Plant Alpha - Bay 1 (Combined Cycle Unit A)",
        "install_date": "2019-04-15",
        "status": "Running - Alarm",
        "fault_profile": "bearing_2_wear",
    },
    "GT-1002": {
        "equipment_id": "GT-1002",
        "model": "SGT-800",
        "type": "Gas Turbine",
        "location": "Plant Alpha - Bay 2 (Combined Cycle Unit B)",
        "install_date": "2020-08-22",
        "status": "Running - Warning",
        "fault_profile": "lube_oil_pressure_drop",
    },
    "GT-1003": {
        "equipment_id": "GT-1003",
        "model": "SGT-800",
        "type": "Gas Turbine",
        "location": "Plant Beta - Peaking Station 1",
        "install_date": "2018-11-05",
        "status": "Running - Degraded",
        "fault_profile": "compressor_blade_fouling",
    },
    "ST-2001": {
        "equipment_id": "ST-2001",
        "model": "SST-400",
        "type": "Steam Turbine",
        "location": "Plant Alpha - Steam Header East",
        "install_date": "2017-06-12",
        "status": "Running - Alarm",
        "fault_profile": "thrust_bearing_overheat",
    },
    "ST-2002": {
        "equipment_id": "ST-2002",
        "model": "SST-400",
        "type": "Steam Turbine",
        "location": "Plant Beta - Cogeneration Hall 2",
        "install_date": "2021-02-19",
        "status": "Running - Warning",
        "fault_profile": "rotor_unbalance_seal_rub",
    },
    "ST-2003": {
        "equipment_id": "ST-2003",
        "model": "SST-400",
        "type": "Steam Turbine",
        "location": "Plant Gamma - Process Drive 4",
        "install_date": "2019-09-30",
        "status": "Running - Warning",
        "fault_profile": "condenser_vacuum_loss",
    },
    "CP-3001": {
        "equipment_id": "CP-3001",
        "model": "STC-SV",
        "type": "Centrifugal Compressor",
        "location": "Plant Beta - Gas Compression Train 1",
        "install_date": "2020-01-14",
        "status": "Running - Alarm",
        "fault_profile": "compressor_surge_inlet",
    },
    "CP-3002": {
        "equipment_id": "CP-3002",
        "model": "STC-SV",
        "type": "Centrifugal Compressor",
        "location": "Plant Gamma - Export Pipeline Skid A",
        "install_date": "2018-05-08",
        "status": "Running - Warning",
        "fault_profile": "dry_gas_seal_oil_fault",
    },
    "CP-3003": {
        "equipment_id": "CP-3003",
        "model": "STC-SV",
        "type": "Centrifugal Compressor",
        "location": "Plant Gamma - Export Pipeline Skid B",
        "install_date": "2022-03-25",
        "status": "Running - Warning",
        "fault_profile": "bearing_oil_film_instability",
    },
}


FLEET_ASSIGNMENTS: dict[str, dict[str, Any]] = {
    "tech_01": {
        "technician_id": "tech_01",
        "name": "Marcus Weber",
        "role": "technician",
        "shift": "Day Shift - Plant Alpha",
        "assigned_equipment": ["GT-1001", "GT-1002", "ST-2001", "ST-2003"],
    },
    "tech_02": {
        "technician_id": "tech_02",
        "name": "Priya Nair",
        "role": "technician",
        "shift": "Day Shift - Plant Beta/Gamma",
        "assigned_equipment": ["ST-2002", "CP-3001", "CP-3002"],
    },
    "tech_03": {
        "technician_id": "tech_03",
        "name": "Lukas Meyer",
        "role": "technician",
        "shift": "Night Shift - Multi-Site",
        "assigned_equipment": ["GT-1003", "CP-3001", "CP-3003"],
    },
    "eng_01": {
        "technician_id": "eng_01",
        "name": "Dr. Elena Vance",
        "role": "senior_engineer",
        "shift": "Regional Lead Engineer",
        "auth_pin_sha256": hashlib.sha256(b"4829").hexdigest(),
        "assigned_equipment": list(EQUIPMENT_FLEET.keys()),
    },
}


# Model-specific operating thresholds used in manuals AND sensor diagnostics
MODEL_THRESHOLDS: dict[str, dict[str, dict[str, Any]]] = {
    "SGT-800": {
        "vibration_mm_s": {"unit": "mm/s", "normal_max": 4.5, "warning": 4.5, "critical": 7.1, "direction": "high"},
        "bearing_temp_C": {"unit": "C", "normal_max": 85.0, "warning": 85.0, "critical": 95.0, "direction": "high"},
        "oil_pressure_bar": {"unit": "bar", "normal_min": 2.8, "warning": 2.8, "critical": 2.2, "direction": "low"},
        "exhaust_temp_C": {"unit": "C", "normal_max": 580.0, "warning": 580.0, "critical": 605.0, "direction": "high"},
        "rpm": {"unit": "rpm", "normal_min": 6450.0, "normal_max": 6750.0, "warning": 6800.0, "critical": 6950.0, "direction": "band"},
        "inlet_pressure_bar": {"unit": "bar", "normal_min": 0.96, "warning": 0.94, "critical": 0.90, "direction": "low"},
    },
    "SST-400": {
        "vibration_mm_s": {"unit": "mm/s", "normal_max": 4.0, "warning": 4.0, "critical": 6.5, "direction": "high"},
        "bearing_temp_C": {"unit": "C", "normal_max": 82.0, "warning": 82.0, "critical": 92.0, "direction": "high"},
        "oil_pressure_bar": {"unit": "bar", "normal_min": 2.5, "warning": 2.5, "critical": 1.9, "direction": "low"},
        "exhaust_temp_C": {"unit": "C", "normal_max": 115.0, "warning": 115.0, "critical": 135.0, "direction": "high"},
        "rpm": {"unit": "rpm", "normal_min": 2950.0, "normal_max": 3050.0, "warning": 3100.0, "critical": 3200.0, "direction": "band"},
        "inlet_pressure_bar": {"unit": "bar", "normal_min": 38.0, "warning": 35.0, "critical": 31.0, "direction": "low"},
    },
    "STC-SV": {
        "vibration_mm_s": {"unit": "mm/s", "normal_max": 3.8, "warning": 3.8, "critical": 6.2, "direction": "high"},
        "bearing_temp_C": {"unit": "C", "normal_max": 80.0, "warning": 80.0, "critical": 90.0, "direction": "high"},
        "oil_pressure_bar": {"unit": "bar", "normal_min": 2.6, "warning": 2.6, "critical": 2.0, "direction": "low"},
        "exhaust_temp_C": {"unit": "C", "normal_max": 145.0, "warning": 145.0, "critical": 165.0, "direction": "high"},
        "rpm": {"unit": "rpm", "normal_min": 8800.0, "normal_max": 9300.0, "warning": 9450.0, "critical": 9700.0, "direction": "band"},
        "inlet_pressure_bar": {"unit": "bar", "normal_min": 0.88, "warning": 0.80, "critical": 0.70, "direction": "low"},
    },
}


def build_manual_sections(model: str) -> list[dict[str, Any]]:
    """Build 16-18 structured pages of realistic technical manual content per model."""
    th = MODEL_THRESHOLDS[model]
    if model == "SGT-800":
        full_name = "Siemens SGT-800 Industrial Gas Turbine (47.5 - 62.5 MW)"
        nominal_rpm = "6,608 rpm (gearbox output 1,500/1,800 rpm)"
        bearing_desc = "Tilting-pad journal bearings (#1 compressor end, #2 turbine/exhaust end) and double-acting Kingsbury thrust bearing."
        inlet_desc = "15-stage axial compressor with variable inlet guide vanes (VIGV) and Dry Low Emissions (DLE) annular combustor."
        exhaust_label = "Turbine Exhaust Gas Temperature (EGT)"
    elif model == "SST-400":
        full_name = "Siemens SST-400 Industrial Steam Turbine (up to 65 MW)"
        nominal_rpm = "3,000 rpm direct drive (50 Hz) / geared 1,500-12,000 rpm"
        bearing_desc = "Elliptical cylindrical journal bearings (#1 front pedestal, #2 rear exhaust pedestal) with tapered-land thrust bearing."
        inlet_desc = "Multi-stage reaction blading with electro-hydraulic control valves, extraction ports, and labyrinth shaft seals."
        exhaust_label = "Exhaust Hood / Condenser Steam Temperature"
    else:
        full_name = "Siemens STC-SV Single-Shaft Centrifugal Compressor"
        nominal_rpm = "9,100 rpm variable speed electric/turbine drive"
        bearing_desc = "Five-shoe tilting-pad radial bearings (#1 suction side, #2 discharge side) with dry gas shaft seals and active thrust bearing."
        inlet_desc = "Vertically split barrel casing with radial inlet guide vanes, multi-stage shrouded impellers, and anti-surge recycle loop."
        exhaust_label = "Compressor Discharge Gas Temperature"

    sections: list[dict[str, Any]] = [
        {
            "section_id": "1.1",
            "section_title": f"{model} System Overview and Architecture",
            "body": [
                f"This service manual governs diagnostics, condition monitoring, and field troubleshooting for the {full_name}.",
                f"Rotor Dynamics & Drive Train: Nominal operating speed is {nominal_rpm}. {inlet_desc}",
                f"Bearing Arrangement: {bearing_desc} All bearings are supplied via a redundant pressurized mineral-oil lubrication skid with duplex 10-micron filtration and shell-and-tube oil coolers.",
                "Supervisory Instrumentation: Continuous online monitoring uses dual redundant eddy-current proximity probes (X/Y orthogonal axes at 90 degrees), dual RTDs embedded in bearing babbitt shoes, header oil pressure transmitters, and multi-point thermal rakes.",
            ],
        },
        {
            "section_id": "1.2",
            "section_title": "Lubrication, Sealing, and Auxiliary Subsystems",
            "body": [
                "The lubrication oil module maintains ISO VG 32 turbine oil at 42-48 C supply header temperature. A main shaft-driven pump supplies primary flow, backed by an AC motor-driven auxiliary pump and a DC emergency coastdown pump.",
                "Differential pressure across the duplex lube oil filter bank must remain below 0.8 bar. Rising delta-P combined with declining header oil_pressure_bar indicates filter media loading or cold-oil viscosity bypass.",
                "Dry gas / labyrinth sealing subsystems prevent process gas or steam ingress into the bearing housings. Bearing housing vent mist eliminators operate at slight negative pressure (-2 to -5 mbar) to ensure clean oil drainage.",
            ],
        },
        {
            "section_id": "2.1",
            "section_title": "Sensor Specifications and Normal Operating Ranges",
            "body": [
                f"All field diagnostics for {model} rely on calibrated plant historian tags and local PLC/DCS supervisory channels. Normal, Warning (Alarm), and Critical (Trip) limits are defined in Table 2.1.",
                f"1) Shaft/Bearing Vibration (vibration_mm_s): Normal < {th['vibration_mm_s']['warning']} mm/s RMS; Warning >= {th['vibration_mm_s']['warning']} mm/s; Critical Trip >= {th['vibration_mm_s']['critical']} mm/s. Measured per ISO 7919 / ISO 10816-3.",
                f"2) Bearing Metal Temperature (bearing_temp_C): Normal < {th['bearing_temp_C']['warning']} C; Warning >= {th['bearing_temp_C']['warning']} C; Critical >= {th['bearing_temp_C']['critical']} C.",
                f"3) Lube Oil Header Pressure (oil_pressure_bar): Normal >= {th['oil_pressure_bar']['warning']} bar; Warning < {th['oil_pressure_bar']['warning']} bar (auto-start auxiliary pump); Critical Trip < {th['oil_pressure_bar']['critical']} bar.",
            ],
        },
        {
            "section_id": "2.2",
            "section_title": "Thermal, Speed, and Pressure Sensor Thresholds",
            "body": [
                f"4) {exhaust_label} (exhaust_temp_C): Normal < {th['exhaust_temp_C']['warning']} C; Warning >= {th['exhaust_temp_C']['warning']} C; Critical >= {th['exhaust_temp_C']['critical']} C.",
                f"5) Rotor Speed (rpm): Normal operating band {th['rpm']['normal_min']} - {th['rpm']['normal_max']} rpm; Overspeed Warning {th['rpm']['warning']} rpm; Mechanical/Electronic Overspeed Trip {th['rpm']['critical']} rpm.",
                f"6) Inlet Pressure (inlet_pressure_bar): Normal >= {th['inlet_pressure_bar']['normal_min']} bar; Warning < {th['inlet_pressure_bar']['warning']} bar; Critical < {th['inlet_pressure_bar']['critical']} bar.",
                "Sensor Validation Rule: Before concluding a mechanical fault, verify dual-channel agreement. A single sudden step jump to 0 or full-scale without correlated temperature or pressure change indicates an open RTD or loose proximity probe connector.",
            ],
        },
        {
            "section_id": "3.1",
            "section_title": "Vibration and Bearing Alarm Codes (ALM-100 Series)",
            "body": [
                f"ALM-101 (Bearing Vibration High Warning): Triggered when vibration_mm_s exceeds {th['vibration_mm_s']['warning']} mm/s for > 5 seconds. Check 1X vs 2X vs sub-synchronous spectral components.",
                f"ALM-102 (Bearing Vibration High-High Trip): Triggered at >= {th['vibration_mm_s']['critical']} mm/s (2-out-of-3 voting). Initiates automated controlled/emergency runback depending on rate of rise.",
                f"ALM-105 (Bearing Metal Temp High): Triggered when bearing_temp_C >= {th['bearing_temp_C']['warning']} C. Often precedes severe vibration escalation by 20-90 minutes during incipient babbitt wipe or oil starvation.",
                "ALM-108 (Sub-synchronous Oil Whirl): Spectral energy concentrated at 0.42X - 0.48X synchronous speed, indicating unstable oil wedge due to low bearing preload, excessive clearance, or low oil temperature.",
            ],
        },
        {
            "section_id": "3.2",
            "section_title": "Lubrication, Seal, and Pressure Alarm Codes (ALM-200 Series)",
            "body": [
                f"ALM-201 (Lube Oil Header Pressure Low): Triggered at oil_pressure_bar < {th['oil_pressure_bar']['warning']} bar. Auxiliary AC lube oil pump must auto-start within 1.5 seconds.",
                f"ALM-202 (Lube Oil Pressure Low-Low Trip): Triggered at < {th['oil_pressure_bar']['critical']} bar. Immediate trip required to prevent journal seizure.",
                "ALM-206 (Duplex Filter Differential Pressure High): Filter dP > 0.8 bar. Switch transfer valve to standby filter cartridge bank and inspect spent element for bronze/babbitt wear particles.",
                "ALM-210 (Inlet Pressure / Flow Restriction Alarm): Triggered when inlet_pressure_bar falls below warning limit. Inspect intake filter differential pressure, suction strainer, or inlet guide vane linkage.",
            ],
        },
        {
            "section_id": "3.3",
            "section_title": "Thermal, Aerodynamic, and Overspeed Alarm Codes (ALM-300 Series)",
            "body": [
                f"ALM-301 (Exhaust / Discharge Temp High): Triggered when exhaust_temp_C >= {th['exhaust_temp_C']['warning']} C. In gas turbines, indicates compressor fouling, combustion maldistribution, or thermocouple drift. In steam turbines, indicates low condenser vacuum or windage heating. In compressors, indicates recycle valve failure or surge/recirculation.",
                "ALM-304 (Axial / Surge Instability): Rapid oscillations in inlet_pressure_bar and vibration_mm_s accompanied by rising discharge temperature. Verify anti-surge control valve stroke and minimum flow margin.",
                f"ALM-309 (Speed Deviation / Overspeed Pre-Alarm): Rotor rpm outside [{th['rpm']['normal_min']}, {th['rpm']['normal_max']}] band. Check governor actuator response, fuel/steam control valve hysteresis, or load coupling.",
            ],
        },
        {
            "section_id": "4.1",
            "section_title": "Troubleshooting Matrix: Vibration & Mechanical Faults",
            "body": [
                "Symptom: Elevated vibration_mm_s with rising bearing_temp_C -> Probable Causes: (1) Bearing babbitt wear / fatigue clearance increase, (2) Shaft misalignment after thermal growth, (3) Rotor unbalance from deposit/fouling or blade loss, (4) Insufficient lube oil flow.",
                "Diagnostic Checks: Compare X/Y phase angle and 1X vs 2X harmonics. Inspect lube oil magnetic chip detector and duplex filter for white-metal (Sn/Sb) flakes. Review recent maintenance logs for coupling or bearing work.",
                "Symptom: Sudden vibration spike without prior temperature drift -> Probable Causes: Foreign object damage (FOD), sudden rub against labyrinth seal, coupling bolt loosening, or cracked shaft/blade.",
            ],
        },
        {
            "section_id": "4.2",
            "section_title": "Troubleshooting Matrix: Lubrication & Bearing Thermal Faults",
            "body": [
                "Symptom: Falling oil_pressure_bar with rising bearing_temp_C -> Probable Causes: (1) Plugged duplex oil filter, (2) Pressure relief/regulating valve stuck open, (3) Main lube oil pump wear or suction air leak, (4) Broken internal oil supply line.",
                "Diagnostic Checks: Verify local pressure gauge at skid vs transmitter. Check auxiliary pump discharge pressure. Inspect oil reservoir level and check for foaming or water emulsification.",
                "Symptom: High bearing_temp_C with normal oil_pressure_bar -> Probable Causes: Localized orifice blockage at specific bearing feed, excessive axial thrust load, electrical shaft current pitting (EDM), or oil cooler fouling.",
            ],
        },
        {
            "section_id": "4.3",
            "section_title": "Troubleshooting Matrix: Aerodynamic, Fouling & Thermal Faults",
            "body": [
                "Symptom: Rising exhaust_temp_C combined with dropping inlet_pressure_bar -> Probable Causes: (1) Compressor inlet filter blockage / blade fouling (salt, oil mist, dust), (2) Internal seal leakage / clearance opening, (3) Anti-surge or bleed valve stuck open/closed.",
                "Diagnostic Checks: Perform borescope inspection of first-stage blades when offline. Check inlet differential pressure gauge. Compare corrected mass flow and pressure ratio against clean baseline curve.",
                "Symptom: Oscillating inlet_pressure_bar and surging noise -> Probable Causes: Operating left of surge control line due to high discharge backpressure, closed suction valve, or sluggish anti-surge recycle valve.",
            ],
        },
        {
            "section_id": "5.1",
            "section_title": "Compressor / Steam Path Fouling and Performance Degradation",
            "body": [
                "Airborne hydrocarbons, fine dust, or mineral carryover deposit on rotating airfoils, reducing aerodynamic efficiency and lowering mass flow. Pressure ratio drops while exhaust_temp_C climbs to maintain power output.",
                "Online water washing (where approved) or offline crank-soak detergent washing restores 70-95% of lost performance. Always inspect intake filtration media integrity and drain traps before returning to full load.",
                "Severe asymmetric deposits can also induce 1X rotor unbalance, raising vibration_mm_s above warning thresholds.",
            ],
        },
        {
            "section_id": "5.2",
            "section_title": "Lubrication System Pressure Loss and Filter Maintenance",
            "body": [
                "Sustained oil_pressure_bar below warning threshold starves hydrodynamic wedge formation inside journal and thrust bearings, rapidly elevating bearing_temp_C and risking catastrophic babbitt wipe.",
                "Field Procedure: 1) Verify auxiliary pump auto-start status. 2) Transfer duplex filter to standby clean chamber smoothly using equalization valve. 3) Inspect clogged cartridge for metallic debris. 4) Check oil cooler outlet temperature (target 42-48 C) and regulating valve setpoint.",
                "If oil_pressure_bar continues dropping below critical threshold, execute controlled shutdown immediately per Section 7.4.",
            ],
        },
        {
            "section_id": "5.3.1",
            "section_title": "Rotor Unbalance, Misalignment, and Seal Rub Diagnostics",
            "body": [
                "Thermal growth distortion during cold-to-hot transients often shifts shaft centerline alignment, producing strong 2X vibration_mm_s harmonics and axial coupling forces.",
                "Labyrinth or dry-gas seal rubs manifest as erratic vibration spikes synchronized with speed (rpm) fluctuations and localized housing heating. Never force a unit through a critical speed band if rub vibration exceeds 6.0 mm/s.",
                "Check laser hot-alignment records, soft-foot shim integrity, and pipe-strain on suction/discharge flanges.",
            ],
        },
        {
            "section_id": "5.3.2",
            "section_title": "High Bearing Vibration (Bearing #1 and Bearing #2 Diagnostics)",
            "body": [
                f"High vibration on Bearing #2 (turbine/discharge end) or Bearing #1 above {th['vibration_mm_s']['warning']} mm/s is a primary indicator of mechanical degradation. Bearing #2 experiences higher thermal soak and is particularly susceptible to babbitt fatigue, oil-film breakdown, and thermal misalignment.",
                "Root Causes Ranked by Field Incidence: (A) Bearing pad wear / increased radial clearance causing oil whirl and 1X/sub-synchronous vibration alongside rising bearing_temp_C (> 85 C); (B) Hot misalignment between rotor and driven load; (C) Rotor unbalance from blade fouling or erosion; (D) Lube oil starvation / aerated oil.",
                "Immediate Field Checks: 1) Trend vibration_mm_s and bearing_temp_C over the last 60 minutes to distinguish gradual bearing wear drift from sudden FOD; 2) Verify oil_pressure_bar is above warning minimum; 3) Sample lube oil return line from Bearing #2 for babbitt flakes; 4) Inspect proximity probe gap voltage (-8 to -12 VDC) to rule out sensor looseness.",
                "If vibration_mm_s approaches critical trip limit or bearing_temp_C exceeds critical limit, prepare controlled unit unload and shutdown with Senior Engineer authorization.",
            ],
        },
        {
            "section_id": "5.4",
            "section_title": "Surge, Condenser Vacuum, and Inlet Restriction Recovery",
            "body": [
                "In centrifugal compressors (STC-SV) and axial stages, aerodynamic surge causes violent flow reversal, severe vibration_mm_s bursts, and rapid discharge exhaust_temp_C rise. Immediately open the anti-surge recycle/blowoff valve to 100% and verify inlet_pressure_bar stabilizes.",
                "In steam turbines (SST-400), loss of condenser vacuum raises exhaust_temp_C rapidly, risking exhaust hood distortion and last-stage blade flutter. Verify ejector/vacuum pump steam supply, cooling water flow, and gland seal steam pressure.",
                "Inspect inlet strainers and suction screens during scheduled outage whenever inlet_pressure_bar trends downward under constant mass flow.",
            ],
        },
        {
            "section_id": "6.1",
            "section_title": "Preventive Maintenance Intervals and Inspection Schedule",
            "body": [
                "Daily / Shift Checks: Review supervisory vibration_mm_s, bearing_temp_C, oil_pressure_bar, and exhaust_temp_C trends; inspect oil reservoir sight glass and duplex filter dP.",
                "4,000 Operating Hours (Minor Inspection): Oil sample lab spectrometric analysis (wear metals Sn, Pb, Cu, Fe), proximity probe gap check, intake filter replacement, and anti-surge / governor valve stroke calibration.",
                "24,000 Operating Hours (Hot Gas / Steam Path Inspection): Borescope inspection, labyrinth seal clearance check, bearing pad lift-check and babbitt NDT ultrasonic bond inspection, laser coupling alignment verification.",
                "48,000 Operating Hours (Major Overhaul): Full rotor removal, dynamic balancing, bearing shell replacement, and dry gas seal refurbishment.",
            ],
        },
        {
            "section_id": "7.1",
            "section_title": "[SAFETY-CRITICAL] Lockout/Tagout (LOTO) and Zero-Energy Verification",
            "body": [
                "SAFETY-CRITICAL PROCEDURE — REQUIRES SENIOR ENGINEER AUTHORIZATION BEFORE EXECUTION.",
                "Before opening any bearing housing, coupling guard, lube oil filter vessel, or electrical junction box, the unit must be fully stopped (0 rpm, turning gear disengaged and locked) and isolated under formal Lockout/Tagout (LOTO).",
                "Isolate and apply personal locks/tags to: (1) Main drive breaker / generator breaker, (2) Auxiliary & emergency lube oil pump starters, (3) Turning gear motor, (4) Fuel / main steam / process gas isolation valves (double block and bleed).",
                "Verify zero energy state locally at motor control center and confirm shaft rotation is completely halted before removing any guards.",
            ],
        },
        {
            "section_id": "7.2",
            "section_title": "[SAFETY-CRITICAL] Depressurization, Fuel Isolation, and High-Voltage Safety",
            "body": [
                "SAFETY-CRITICAL PROCEDURE — REQUIRES SENIOR ENGINEER AUTHORIZATION AND PERMIT TO WORK.",
                "Depressurization & Purge: Vent casing and fuel/process gas headers to safe flare/vent header until local pressure gauges read 0.0 barg. Perform nitrogen inerting purge and verify LEL = 0% with calibrated gas detector before breaking flanges.",
                "High-Voltage & Electrical Isolation: Control panels, excitation cubicles, and VFD cabinets contain 480 VAC to 13.8 kV circuits. Only qualified HV personnel wearing arc-flash PPE may rack out breakers, test for absence of voltage, and apply protective grounds.",
                "Emergency Shutdown & Rotating-Machinery Disassembly: Never bypass trip interlocks (ALM-102, ALM-202) while online. Rotating-machinery disassembly (bearing caps, seals, couplings) requires cooldown below 45 C, verified LOTO, and Senior Engineer sign-off.",
            ],
        },
    ]
    return sections


def generate_pdf_manual(model: str, output_path: Path) -> None:
    """Render a multi-page PDF manual (18 pages, 1 major section per page for clean retrieval)."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ManualTitle",
        parent=styles["Heading1"],
        fontSize=18,
        spaceAfter=12,
        textColor=colors.HexColor("#004B57"),
    )
    sec_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=14,
        spaceBefore=6,
        spaceAfter=10,
        textColor=colors.HexColor("#007A87"),
    )
    body_style = ParagraphStyle(
        "ManualBody",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
    )
    safety_style = ParagraphStyle(
        "SafetyBox",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#8B0000"),
        backColor=colors.HexColor("#FFF0F0"),
        borderPadding=6,
        spaceAfter=8,
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"Siemens {model} Technical Service & Troubleshooting Manual",
        author="Siemens Energy Service Engineering",
    )

    story: list[Any] = []
    sections = build_manual_sections(model)
    th = MODEL_THRESHOLDS[model]

    for idx, sec in enumerate(sections):
        if idx == 0:
            story.append(Paragraph(f"SIEMENS ENERGY — {model} TECHNICAL SERVICE MANUAL", title_style))
            story.append(
                Paragraph(
                    f"Document ID: SIE-{model}-TSM-2026 | Revision 4.2 | Confidential Field Service Reference",
                    body_style,
                )
            )
            story.append(Spacer(1, 0.15 * inch))

        header_text = f"{sec['section_id']} {sec['section_title']}"
        story.append(Paragraph(header_text, sec_style))

        is_safety = sec["section_id"].startswith("7.")
        for para in sec["body"]:
            style = safety_style if (is_safety and "SAFETY-CRITICAL" in para) else body_style
            story.append(Paragraph(para, style))

        if sec["section_id"] == "2.1":
            table_data = [
                ["Sensor Tag", "Unit", "Normal Range", "Warning Limit", "Critical Trip"],
                ["vibration_mm_s", th["vibration_mm_s"]["unit"], f"< {th['vibration_mm_s']['warning']}", f">= {th['vibration_mm_s']['warning']}", f">= {th['vibration_mm_s']['critical']}"],
                ["bearing_temp_C", th["bearing_temp_C"]["unit"], f"< {th['bearing_temp_C']['warning']}", f">= {th['bearing_temp_C']['warning']}", f">= {th['bearing_temp_C']['critical']}"],
                ["oil_pressure_bar", th["oil_pressure_bar"]["unit"], f">= {th['oil_pressure_bar']['warning']}", f"< {th['oil_pressure_bar']['warning']}", f"< {th['oil_pressure_bar']['critical']}"],
                ["exhaust_temp_C", th["exhaust_temp_C"]["unit"], f"< {th['exhaust_temp_C']['warning']}", f">= {th['exhaust_temp_C']['warning']}", f">= {th['exhaust_temp_C']['critical']}"],
                ["rpm", th["rpm"]["unit"], f"{th['rpm']['normal_min']}-{th['rpm']['normal_max']}", f"> {th['rpm']['warning']}", f"> {th['rpm']['critical']}"],
                ["inlet_pressure_bar", th["inlet_pressure_bar"]["unit"], f">= {th['inlet_pressure_bar']['normal_min']}", f"< {th['inlet_pressure_bar']['warning']}", f"< {th['inlet_pressure_bar']['critical']}"],
            ]
            t = Table(table_data, colWidths=[1.5 * inch, 0.7 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch])
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#004B57")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F7FAFC")),
                    ]
                )
            )
            story.append(Spacer(1, 0.1 * inch))
            story.append(t)

        if idx < len(sections) - 1:
            story.append(PageBreak())

    doc.build(story)


def generate_sensor_csv(equipment_id: str, meta: dict[str, Any], output_path: Path) -> None:
    """Generate 180 minutes (1-min resolution) of realistic time-series sensor data with known fault injection."""
    model = meta["model"]
    fault = meta["fault_profile"]
    rng = random.Random(hash(equipment_id) & 0xFFFFFFFF)

    # Fixed reference end time so synthetic runs are reproducible
    end_time = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    n_points = 180

    # Baseline per model
    if model == "SGT-800":
        base = {"vib": 2.3, "btemp": 72.0, "oil": 4.1, "exh": 540.0, "rpm": 6608.0, "inlet": 1.00}
    elif model == "SST-400":
        base = {"vib": 2.0, "btemp": 70.0, "oil": 3.6, "exh": 95.0, "rpm": 3000.0, "inlet": 42.0}
    else:  # STC-SV
        base = {"vib": 1.9, "btemp": 68.0, "oil": 3.8, "exh": 122.0, "rpm": 9050.0, "inlet": 0.96}

    rows: list[list[Any]] = []
    for i in range(n_points):
        ts = (end_time - timedelta(minutes=(n_points - 1 - i))).isoformat()
        # Fault severity ramps up over the last 75 minutes (i >= 105)
        progress = max(0.0, (i - 100) / 79.0)

        vib = base["vib"] + rng.gauss(0, 0.08)
        btemp = base["btemp"] + rng.gauss(0, 0.4)
        oil = base["oil"] + rng.gauss(0, 0.04)
        exh = base["exh"] + rng.gauss(0, 1.5)
        rpm = base["rpm"] + rng.gauss(0, 4.0)
        inlet = base["inlet"] + rng.gauss(0, 0.005)

        if fault == "bearing_2_wear":
            # GT-1001: steep vibration drift + bearing_temp climb
            vib += 6.6 * (progress ** 1.15)
            btemp += 25.0 * progress
            oil -= 0.35 * progress
        elif fault == "lube_oil_pressure_drop":
            # GT-1002: oil pressure drops below critical 2.2, bearing temp climbs
            oil -= 2.3 * (progress ** 1.1)
            btemp += 21.0 * progress
            vib += 2.6 * progress
        elif fault == "compressor_blade_fouling":
            # GT-1003: exhaust temp climbs above 605 C, inlet pressure drops
            exh += 76.0 * progress
            inlet -= 0.09 * progress
            vib += 2.7 * progress
        elif fault == "thrust_bearing_overheat":
            # ST-2001: bearing temp reaches 96 C, oil pressure drops to 2.0
            btemp += 26.0 * progress
            oil -= 1.65 * progress
            vib += 2.9 * progress
        elif fault == "rotor_unbalance_seal_rub":
            # ST-2002: vibration climbs to 7.5 mm/s + rpm instability
            vib += 5.5 * (progress ** 1.1)
            rpm += 95.0 * math.sin(i * 0.4) * progress
            btemp += 14.0 * progress
        elif fault == "condenser_vacuum_loss":
            # ST-2003: exhaust steam temp surges to 140 C, inlet pressure drops slightly
            exh += 45.0 * progress
            inlet -= 7.8 * progress
            vib += 2.3 * progress
        elif fault == "compressor_surge_inlet":
            # CP-3001: inlet pressure drops to 0.67 bar, oscillating high vib, high discharge temp
            inlet -= 0.29 * progress
            vib += 4.8 * progress + 1.2 * abs(math.sin(i * 0.5)) * progress
            exh += 44.0 * progress
        elif fault == "dry_gas_seal_oil_fault":
            # CP-3002: oil pressure drops to 1.95 bar, bearing temp rises to 92 C
            oil -= 1.85 * progress
            btemp += 24.0 * progress
            vib += 2.5 * progress
        elif fault == "bearing_oil_film_instability":
            # CP-3003: vibration spikes to 6.5 mm/s (oil whirl), bearing temp 85 C
            vib += 4.6 * progress
            btemp += 17.0 * progress
            oil -= 1.1 * progress

        rows.append(
            [
                ts,
                round(max(0.1, vib), 2),
                round(btemp, 2),
                round(max(0.5, oil), 2),
                round(exh, 2),
                round(rpm, 1),
                round(max(0.1, inlet), 3),
            ]
        )

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "timestamp",
                "vibration_mm_s",
                "bearing_temp_C",
                "oil_pressure_bar",
                "exhaust_temp_C",
                "rpm",
                "inlet_pressure_bar",
            ]
        )
        writer.writerows(rows)


def generate_service_history(equipment_id: str, meta: dict[str, Any], output_path: Path) -> None:
    """Generate realistic maintenance history aligned with each unit's fault profile."""
    fault = meta["fault_profile"]
    model = meta["model"]

    common_records = [
        {
            "date": "2026-04-12",
            "work_done": "Scheduled 4,000-hour borescope and lube oil spectrometric sampling",
            "parts_replaced": ["Duplex oil filter element (Bank A)", "Inlet air pre-filter pads"],
            "technician_notes": f"Routine inspection on {equipment_id} ({model}). Minor normal wear metals within baseline.",
        },
        {
            "date": "2026-07-19",
            "work_done": "Instrumentation calibration and proximity probe gap check",
            "parts_replaced": [],
            "technician_notes": "Verified X/Y vibration probe voltages (-9.8 VDC nominal) and RTD loop resistances.",
        },
    ]

    specific_map: dict[str, list[dict[str, Any]]] = {
        "bearing_2_wear": [
            {
                "date": "2026-09-28",
                "work_done": "Bearing #2 oil return inspection & alignment check",
                "parts_replaced": ["Bearing #2 RTD sensor B"],
                "technician_notes": "Noted slight trace of tin/antimony particles on Bearing #2 strainer and 0.04 mm coupling offset; scheduled bearing pad inspection.",
            },
            {
                "date": "2026-11-15",
                "work_done": "Vibration trend baseline update",
                "parts_replaced": [],
                "technician_notes": "Bearing #2 1X/sub-synchronous vibration trending upward from 2.4 to 3.9 mm/s under full load.",
            },
        ],
        "lube_oil_pressure_drop": [
            {
                "date": "2026-10-05",
                "work_done": "Lube oil duplex filter bank changeover (Bank A -> Bank B)",
                "parts_replaced": ["10-micron oil filter cartridge"],
                "technician_notes": "Observed elevated differential pressure (0.75 bar) across Bank A and sluggish pressure regulating valve response.",
            }
        ],
        "compressor_blade_fouling": [
            {
                "date": "2026-10-18",
                "work_done": "Offline compressor crank wash and inlet filter check",
                "parts_replaced": ["Coalescer filter stage 1"],
                "technician_notes": "Oily soot deposits found on IGV and Stage 1-3 blades due to upstream mist carryover; partial recovery achieved.",
            }
        ],
        "thrust_bearing_overheat": [
            {
                "date": "2026-10-22",
                "work_done": "Thrust bearing axial position probe verification",
                "parts_replaced": ["Oil cooler bypass thermostat"],
                "technician_notes": "Bearing temperature peaking at 80 C during high steam extraction flow; oil cooler fouling suspected.",
            }
        ],
        "rotor_unbalance_seal_rub": [
            {
                "date": "2026-11-02",
                "work_done": "Labyrinth gland seal clearance check after rapid thermal startup",
                "parts_replaced": ["Gland steam regulator diaphragm"],
                "technician_notes": "Brief 1X vibration excursion during startup hold; minor seal rub suspected.",
            }
        ],
        "condenser_vacuum_loss": [
            {
                "date": "2026-11-10",
                "work_done": "Condenser air-ejector and vacuum breaker inspection",
                "parts_replaced": ["Vacuum breaker gasket"],
                "technician_notes": "Condenser backpressure drifted upward during peak ambient cooling water temp.",
            }
        ],
        "compressor_surge_inlet": [
            {
                "date": "2026-10-29",
                "work_done": "Anti-surge recycle valve actuator stroke calibration",
                "parts_replaced": ["Positioner I/P transducer"],
                "technician_notes": "Valve exhibited 4% hysteresis near closed position; suction strainer showed partial scale buildup.",
            }
        ],
        "dry_gas_seal_oil_fault": [
            {
                "date": "2026-11-06",
                "work_done": "Dry gas seal secondary vent check and lube skid inspection",
                "parts_replaced": ["Seal gas coalescer element"],
                "technician_notes": "Slight oil mist carryover noted in primary vent; lube pump relief valve chattering at 2.8 bar.",
            }
        ],
        "bearing_oil_film_instability": [
            {
                "date": "2026-11-18",
                "work_done": "Radial bearing #1/#2 oil supply orifice cleaning",
                "parts_replaced": ["Bearing housing mist eliminator filter"],
                "technician_notes": "Intermittent 0.45X sub-synchronous whirl detected during speed ramp.",
            }
        ],
    }

    records = common_records + specific_map.get(fault, [])
    records.sort(key=lambda r: r["date"], reverse=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "equipment_id": equipment_id,
                "model": model,
                "records": records,
            },
            f,
            indent=2,
        )


def main() -> None:
    MANUALS_DIR.mkdir(parents=True, exist_ok=True)
    SENSORS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fleet assignments & equipment registry
    with (DATA_DIR / "fleet_assignments.json").open("w", encoding="utf-8") as f:
        json.dump(FLEET_ASSIGNMENTS, f, indent=2)

    registry = {
        eq_id: {
            **{k: v for k, v in meta.items() if k != "fault_profile"},
            "thresholds": MODEL_THRESHOLDS[meta["model"]],
        }
        for eq_id, meta in EQUIPMENT_FLEET.items()
    }
    with (DATA_DIR / "equipment_registry.json").open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    # 2. Generate 3 PDF manuals (18 pages each)
    for model in ("SGT-800", "SST-400", "STC-SV"):
        pdf_path = MANUALS_DIR / f"{model}_Manual.pdf"
        generate_pdf_manual(model, pdf_path)
        print(f"Generated manual: {pdf_path}")

    # 3. Generate sensor CSVs & service history JSONs
    for eq_id, meta in EQUIPMENT_FLEET.items():
        csv_path = SENSORS_DIR / f"{eq_id}.csv"
        generate_sensor_csv(eq_id, meta, csv_path)

        hist_path = HISTORY_DIR / f"{eq_id}.json"
        generate_service_history(eq_id, meta, hist_path)
        print(f"Generated sensors & history for: {eq_id} ({meta['model']})")

    print("Synthetic data generation complete.")


if __name__ == "__main__":
    main()
