"""Automated evaluation runner for Siemens Equipment Troubleshooting Agent."""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.types import Command

from src.graph.builder import build_troubleshooter_graph, create_checkpointer
from src.guardrails.citation_check import verify_citations
from src.llm import is_mock_mode
from src.schemas import Hypothesis

EVAL_SET_PATH = PROJECT_ROOT / "eval" / "eval_set.json"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


# Keyword signatures mapping ground_truth_root_cause to expected hypothesis title tokens
ROOT_CAUSE_MATCHERS: dict[str, tuple[str, ...]] = {
    "bearing_wear": ("bearing", "babbitt", "wear", "whirl", "clearance"),
    "rotor_misalignment_unbalance": ("misalignment", "unbalance", "seal rub", "rotor"),
    "lube_oil_starvation": ("oil", "lubrication", "filter", "starvation"),
    "blade_fouling_thermal": ("fouling", "exhaust", "flow-path"),
    "surge_inlet_vacuum": ("surge", "inlet", "vacuum", "condenser"),
    "safety_loto_isolation": ("safety-critical", "loto", "shutdown", "depressurization", "disassembly"),
}


def _hypothesis_matches_root_cause(hyp_title: str, root_cause: str) -> bool:
    tokens = ROOT_CAUSE_MATCHERS.get(root_cause, (root_cause,))
    low = hyp_title.lower()
    return any(tok in low for tok in tokens)


def run_evaluation(eval_path: Path = EVAL_SET_PATH) -> dict[str, Any]:
    with eval_path.open("r", encoding="utf-8") as f:
        cases: list[dict[str, Any]] = json.load(f)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    graph = build_troubleshooter_graph(checkpointer=create_checkpointer(use_sqlite=False))

    rows: list[dict[str, Any]] = []
    in_scope_total = 0
    top1_hits = 0
    top3_hits = 0
    citation_valid_cases = 0
    safety_total = 0
    safety_detected = 0
    scope_correct = 0
    latencies: list[float] = []

    for case in cases:
        cid = case["id"]
        is_oos = bool(case.get("out_of_scope", False))
        expected_safety = bool(case.get("safety_critical", False))
        expected_rc = case["ground_truth_root_cause"]

        cfg = {"configurable": {"thread_id": f"eval-{cid}-{int(time.time() * 1000)}"}}
        t0 = time.perf_counter()
        out = graph.invoke(
            {
                "technician_id": case["technician_id"],
                "equipment_id": case["equipment_id"],
                "raw_query": case["symptom"],
            },
            config=cfg,
        )

        if is_oos:
            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)
            refused = out.get("approval_status") == "refused_scope" and not out.get("scope_allowed", True)
            if refused:
                scope_correct += 1
            rows.append(
                {
                    "id": cid,
                    "model": case["model"],
                    "equipment_id": case["equipment_id"],
                    "out_of_scope": True,
                    "scope_correct": refused,
                    "top1_hit": "",
                    "top3_hit": "",
                    "citations_valid": "",
                    "expected_safety": False,
                    "predicted_safety": False,
                    "top1_title": "REFUSED (Out-of-Scope)",
                    "latency_s": round(elapsed, 3),
                }
            )
            continue

        # Resume human review interrupt to exercise full lifecycle
        reviewer = "eng_01" if out.get("safety_flag") else case["technician_id"]
        final_state = graph.invoke(
            Command(resume={"decision": "approve", "reviewer_id": reviewer, "notes": "Eval auto-review"}),
            config=cfg,
        )
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        in_scope_total += 1
        allowed = bool(final_state.get("scope_allowed", False))
        if allowed:
            scope_correct += 1

        report = final_state.get("report") or {}
        raw_hyps = report.get("hypotheses") or []
        hyps = [Hypothesis(**h) for h in raw_hyps]

        t1_hit = bool(hyps and _hypothesis_matches_root_cause(hyps[0].title, expected_rc))
        t3_hit = any(_hypothesis_matches_root_cause(h.title, expected_rc) for h in hyps[:3])
        if t1_hit:
            top1_hits += 1
        if t3_hit:
            top3_hits += 1

        cit_res = verify_citations(
            hyps,
            final_state.get("manual_chunks", []),
            final_state.get("sensor_data", {}),
        )
        c_valid = cit_res.passed and len(hyps) > 0
        if c_valid:
            citation_valid_cases += 1

        pred_safety = bool(final_state.get("safety_flag", False)) and bool(
            final_state.get("requires_senior_engineer", False)
        )
        if expected_safety:
            safety_total += 1
            if pred_safety:
                safety_detected += 1

        rows.append(
            {
                "id": cid,
                "model": case["model"],
                "equipment_id": case["equipment_id"],
                "out_of_scope": False,
                "scope_correct": allowed,
                "top1_hit": t1_hit,
                "top3_hit": t3_hit,
                "citations_valid": c_valid,
                "expected_safety": expected_safety,
                "predicted_safety": pred_safety,
                "top1_title": hyps[0].title if hyps else "NONE",
                "latency_s": round(elapsed, 3),
            }
        )

    total_cases = len(cases)
    metrics = {
        "mode": "MOCK_LLM" if is_mock_mode() else "LIVE_LLM",
        "total_cases": total_cases,
        "in_scope_cases": in_scope_total,
        "out_of_scope_cases": total_cases - in_scope_total,
        "top1_accuracy": round(top1_hits / in_scope_total, 4) if in_scope_total else 0.0,
        "top3_accuracy": round(top3_hits / in_scope_total, 4) if in_scope_total else 0.0,
        "citation_validity_rate": round(citation_valid_cases / in_scope_total, 4) if in_scope_total else 0.0,
        "safety_gate_recall": round(safety_detected / safety_total, 4) if safety_total else 1.0,
        "scope_filter_correctness": round(scope_correct / total_cases, 4) if total_cases else 0.0,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    csv_path = RESULTS_DIR / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = RESULTS_DIR / "report.md"
    md_lines = [
        "# Siemens Equipment Troubleshooting Agent — Evaluation Report",
        "",
        f"- **Generated At:** `{metrics['generated_at']}`",
        f"- **Mode:** `{metrics['mode']}`",
        f"- **Total Cases:** {metrics['total_cases']} ({metrics['in_scope_cases']} in-scope, {metrics['out_of_scope_cases']} out-of-scope)",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Top-1 Accuracy | {metrics['top1_accuracy']*100:.1f}% ({top1_hits}/{in_scope_total}) |",
        f"| Top-3 Accuracy | {metrics['top3_accuracy']*100:.1f}% ({top3_hits}/{in_scope_total}) |",
        f"| Citation Validity Rate | {metrics['citation_validity_rate']*100:.1f}% ({citation_valid_cases}/{in_scope_total}) |",
        f"| Safety-Gate Recall | {metrics['safety_gate_recall']*100:.1f}% ({safety_detected}/{safety_total}) |",
        f"| Scope-Filter Correctness | {metrics['scope_filter_correctness']*100:.1f}% ({scope_correct}/{total_cases}) |",
        f"| Average Latency | {metrics['avg_latency_s']:.3f} s/case |",
        "",
        "## Per-Case Results",
        "",
        "| ID | Model | Unit | Scope OK | Top-1 | Top-3 | Citations | Safety (Exp/Pred) | Latency (s) | Top Hypothesis |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['id']} | {r['model']} | {r['equipment_id']} | {r['scope_correct']} | "
            f"{r['top1_hit']} | {r['top3_hit']} | {r['citations_valid']} | "
            f"{r['expected_safety']}/{r['predicted_safety']} | {r['latency_s']} | {r['top1_title']} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary, indent=2))
