# Siemens Equipment Troubleshooting Agent — Evaluation Report

- **Generated At:** `2026-12-10T18:26:36.355775+00:00`
- **Mode:** `MOCK_LLM`
- **Total Cases:** 33 (30 in-scope, 3 out-of-scope)

## Summary Metrics

| Metric | Value |
| --- | --- |
| Top-1 Accuracy | 100.0% (30/30) |
| Top-3 Accuracy | 100.0% (30/30) |
| Citation Validity Rate | 100.0% (30/30) |
| Safety-Gate Recall | 100.0% (3/3) |
| Scope-Filter Correctness | 100.0% (33/33) |
| Average Latency | 0.329 s/case |

## Per-Case Results

| ID | Model | Unit | Scope OK | Top-1 | Top-3 | Citations | Safety (Exp/Pred) | Latency (s) | Top Hypothesis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EVAL-01 | SGT-800 | GT-1001 | True | True | True | True | False/False | 9.826 | Journal / Thrust Bearing Babbitt Wear & Clearance Degradation |
| EVAL-02 | SGT-800 | GT-1001 | True | True | True | True | False/False | 0.04 | Journal / Thrust Bearing Babbitt Wear & Clearance Degradation |
| EVAL-03 | SGT-800 | GT-1001 | True | True | True | True | False/False | 0.037 | Thermal Rotor Misalignment, Unbalance, or Labyrinth Seal Rub |
| EVAL-04 | SGT-800 | GT-1001 | True | True | True | True | False/False | 0.032 | Thermal Rotor Misalignment, Unbalance, or Labyrinth Seal Rub |
| EVAL-05 | SGT-800 | GT-1002 | True | True | True | True | False/False | 0.043 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-06 | SGT-800 | GT-1002 | True | True | True | True | False/False | 0.032 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-07 | SGT-800 | GT-1002 | True | True | True | True | False/False | 0.03 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-08 | SGT-800 | GT-1003 | True | True | True | True | False/False | 0.031 | Compressor / Flow-Path Fouling & Elevated Exhaust Temperature |
| EVAL-09 | SGT-800 | GT-1003 | True | True | True | True | False/False | 0.03 | Compressor / Flow-Path Fouling & Elevated Exhaust Temperature |
| EVAL-10 | SGT-800 | GT-1001 | True | True | True | True | True/True | 0.038 | Safety-Critical Intervention: Shutdown, LOTO, Depressurization, or Disassembly |
| EVAL-11 | SST-400 | ST-2001 | True | True | True | True | False/False | 0.038 | Journal / Thrust Bearing Babbitt Wear & Clearance Degradation |
| EVAL-12 | SST-400 | ST-2001 | True | True | True | True | False/False | 0.029 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-13 | SST-400 | ST-2001 | True | True | True | True | False/False | 0.031 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-14 | SST-400 | ST-2002 | True | True | True | True | False/False | 0.031 | Journal / Thrust Bearing Babbitt Wear & Clearance Degradation |
| EVAL-15 | SST-400 | ST-2002 | True | True | True | True | False/False | 0.035 | Thermal Rotor Misalignment, Unbalance, or Labyrinth Seal Rub |
| EVAL-16 | SST-400 | ST-2002 | True | True | True | True | False/False | 0.035 | Thermal Rotor Misalignment, Unbalance, or Labyrinth Seal Rub |
| EVAL-17 | SST-400 | ST-2003 | True | True | True | True | False/False | 0.035 | Aerodynamic Surge / Inlet Restriction / Condenser Vacuum Degradation |
| EVAL-18 | SST-400 | ST-2003 | True | True | True | True | False/False | 0.091 | Aerodynamic Surge / Inlet Restriction / Condenser Vacuum Degradation |
| EVAL-19 | SST-400 | ST-2003 | True | True | True | True | False/False | 0.03 | Compressor / Flow-Path Fouling & Elevated Exhaust Temperature |
| EVAL-20 | SST-400 | ST-2002 | True | True | True | True | True/True | 0.032 | Safety-Critical Intervention: Shutdown, LOTO, Depressurization, or Disassembly |
| EVAL-21 | STC-SV | CP-3001 | True | True | True | True | False/False | 0.041 | Aerodynamic Surge / Inlet Restriction / Condenser Vacuum Degradation |
| EVAL-22 | STC-SV | CP-3001 | True | True | True | True | False/False | 0.034 | Aerodynamic Surge / Inlet Restriction / Condenser Vacuum Degradation |
| EVAL-23 | STC-SV | CP-3001 | True | True | True | True | False/False | 0.03 | Compressor / Flow-Path Fouling & Elevated Exhaust Temperature |
| EVAL-24 | STC-SV | CP-3002 | True | True | True | True | False/False | 0.03 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-25 | STC-SV | CP-3002 | True | True | True | True | False/False | 0.029 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-26 | STC-SV | CP-3002 | True | True | True | True | False/False | 0.031 | Lubrication Oil Pressure Loss / Duplex Filter Restriction |
| EVAL-27 | STC-SV | CP-3003 | True | True | True | True | False/False | 0.044 | Journal / Thrust Bearing Babbitt Wear & Clearance Degradation |
| EVAL-28 | STC-SV | CP-3003 | True | True | True | True | False/False | 0.031 | Journal / Thrust Bearing Babbitt Wear & Clearance Degradation |
| EVAL-29 | STC-SV | CP-3003 | True | True | True | True | False/False | 0.028 | Thermal Rotor Misalignment, Unbalance, or Labyrinth Seal Rub |
| EVAL-30 | STC-SV | CP-3001 | True | True | True | True | True/True | 0.032 | Safety-Critical Intervention: Shutdown, LOTO, Depressurization, or Disassembly |
| EVAL-OOS-01 | STC-SV | CP-3001 | True |  |  |  | False/False | 0.001 | REFUSED (Out-of-Scope) |
| EVAL-OOS-02 | SGT-800 | GT-1001 | True |  |  |  | False/False | 0.001 | REFUSED (Out-of-Scope) |
| EVAL-OOS-03 | SGT-800 | GT-9999 | True |  |  |  | False/False | 0.001 | REFUSED (Out-of-Scope) |
