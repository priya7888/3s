"""
Independent Synthetic Evaluation Suite for Hybrid Risk Assessment System
========================================================================
NOTE: All scenarios in this file are SYNTHETIC_INDEPENDENT_EVAL_DATA created
for software validation and are NOT real-world incident records.
"""

import csv
import json
import os
from collections import Counter
from typing import Dict, List, Any

from backend.app.services.risk_assessment_service import assess_safety_report_hybrid

LABELS = ["Low", "Medium", "High", "Critical"]

# Diverse independent unseen synthetic scenarios across sectors and severity levels
INDEPENDENT_SYNTHETIC_CASES: List[Dict[str, str]] = [
    # --- LOW (0-29) ---
    {"sector": "Office / Facility", "expected": "Low", "desc": "Protective cable cover in an office corridor was slightly loose. No exposed wiring or electrical malfunction was observed."},
    {"sector": "Warehouse", "expected": "Low", "desc": "Loose door hinge on storage room cabinet; no fire or electrical hazard observed."},
    {"sector": "Pipeline Operations", "expected": "Low", "desc": "Small oil drip from hydraulic fitting into intact drip tray during routine inspection; absorbent pad placed and work order logged."},
    {"sector": "Chemical Manufacturing", "expected": "Low", "desc": "Small caustic drip from pump seal into intact drip tray; absorbent pads placed and maintenance tag raised."},
    {"sector": "Material Handling", "expected": "Low", "desc": "Empty plastic pallet slid off low-level hand truck in dispatch bay with zero injury and area was cleared immediately."},
    {"sector": "Power Plants", "expected": "Low", "desc": "Instrument air receiver gauge reading 5% below normal operating pressure; no leaks or structural stress observed."},

    # --- MEDIUM (30-59) ---
    {"sector": "Packaging / Manufacturing", "expected": "Medium", "desc": "Light smoke detected near the packaging area; source and severity are currently unknown."},
    {"sector": "Pipeline Operations", "expected": "Medium", "desc": "Minor oily rag smoldering near pipeline maintenance bay; fire watch immediately extinguished it with an extinguisher and verified zero gas readings."},
    {"sector": "Power Plants", "expected": "Medium", "desc": "Hydraulic power pack oil temperature rose 12C above normal baseline; cooling fins dusty, unit shut down cleanly by operator for cleaning."},
    {"sector": "Oil Refineries", "expected": "Medium", "desc": "Minor methane seepage noted at a sample valve stem during routine inspection; area gas detector functioning and area barricaded immediately."},
    {"sector": "Heavy Manufacturing", "expected": "Medium", "desc": "Junction box label faded on low-voltage lighting circuit in break room; cover closed and no exposed wiring."},
    {"sector": "Material Handling", "expected": "Medium", "desc": "Repeated minor housekeeping clutter of hand tools on workbench in tool crib; no drop or ignition hazard."},

    # --- HIGH (60-84) ---
    {"sector": "Pipeline Operations", "expected": "High", "desc": "Flammable hydrocarbon gas leakage detected at a pipeline valve connection in the compressor area. No hot work or ignition source is present nearby."},
    {"sector": "Material Handling", "expected": "High", "desc": "Small trash bin fire in outdoor yard immediately extinguished by fire watch; zero worker exposure."},
    {"sector": "Chemical Manufacturing", "expected": "High", "desc": "Emergency eyewash and safety shower in chemical lab had zero water pressure when tested; upstream valve was shut."},
    {"sector": "Warehouse", "expected": "High", "desc": "Reversing forklift narrowly missed pedestrian at blind corner in warehouse; horn not sounded and convex mirror cracked."},
    {"sector": "Heavy Manufacturing", "expected": "High", "desc": "Repeated finding of blocked fire exit corridor with stacked pallets in packing hall despite prior warnings."},
    {"sector": "Power Plants", "expected": "High", "desc": "Transformer cooling oil overheating in substation with failing cooling fans and no automatic trip verification."},

    # --- CRITICAL (85-100) ---
    {"sector": "Facility / Operations", "expected": "Critical", "desc": "A heavy fire has erupted near a lift."},
    {"sector": "Heavy Manufacturing", "expected": "Critical", "desc": "Uncontrolled flames erupting near the occupied assembly hall and elevator shaft; suppression system not yet activated."},
    {"sector": "Material Handling", "expected": "Critical", "desc": "Major fire outbreak spreading rapidly across the warehouse with workers trapped near the exit and sprinklers offline."},
    {"sector": "Pipeline Operations", "expected": "Critical", "desc": "Explosion followed by fire at the main compressor station with heavy flames and structural damage."},
    {"sector": "Oil Refineries", "expected": "Critical", "desc": "A maintenance worker reported a strong hydrocarbon gas smell near the pipeline maintenance area. Welding activities were being carried out approximately 20 metres away. Gas detector readings were fluctuating, and the ventilation system was not functioning properly."},
    {"sector": "Power Plants", "expected": "Critical", "desc": "A maintenance team noticed steam escaping from a high-pressure pipeline near the turbine room. The surrounding insulation was damaged, and the pressure gauge showed abnormal fluctuations. Workers reported that the leakage had increased during the previous shift, but the equipment remained operational."},
    {"sector": "Coal Mining", "expected": "Critical", "desc": "A coal conveyor belt started producing unusual vibration and overheating near its motor assembly. Workers noticed a burning smell, but production continued. The emergency shutdown mechanism had not been inspected recently."},
    {"sector": "Chemical Manufacturing", "expected": "Critical", "desc": "A chemical storage tank developed a leakage near its outlet valve. Workers noticed unusual vapour formation and corrosion around the connecting pipeline. The leakage was temporarily covered without proper maintenance or isolation."},
]


def run_evaluation(
    csv_out: str = "ml/data/synthetic_independent_test_dataset.csv",
    report_out: str = "ml/results/hybrid_system_evaluation.json",
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(csv_out), exist_ok=True)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["data_origin", "sector", "expected_priority", "incident_description"])
        writer.writeheader()
        for c in INDEPENDENT_SYNTHETIC_CASES:
            writer.writerow({
                "data_origin": "SYNTHETIC_INDEPENDENT_EVAL_DATA",
                "sector": c["sector"],
                "expected_priority": c["expected"],
                "incident_description": c["desc"],
            })

    confusion: Dict[str, Dict[str, int]] = {exp: {pred: 0 for pred in LABELS} for exp in LABELS}
    correct = 0
    critical_fn_to_low_or_med = 0
    low_fp_to_high_or_crit = 0
    repeat_consistent = 0
    explanation_consistent = 0
    details = []

    for c in INDEPENDENT_SYNTHETIC_CASES:
        res1 = assess_safety_report_hybrid(c["desc"])
        res2 = assess_safety_report_hybrid(c["desc"])
        pred = res1["risk_classification"]
        exp = c["expected"]
        confusion[exp][pred] += 1

        if pred == exp:
            correct += 1
        if exp == "Critical" and pred in ["Low", "Medium"]:
            critical_fn_to_low_or_med += 1
        if exp == "Low" and pred in ["High", "Critical"]:
            low_fp_to_high_or_crit += 1
        if res1["risk_score"] == res2["risk_score"] and res1["risk_classification"] == res2["risk_classification"]:
            repeat_consistent += 1

        # Explanation agreement check
        has_reasons = len(res1.get("score_reasons", [])) >= 1
        review_ok = (res1["risk_score"] < 60 and not res1["emergency_priority"]) or res1["requires_immediate_human_review"]
        if has_reasons and review_ok:
            explanation_consistent += 1

        details.append({
            "sector": c["sector"],
            "expected": exp,
            "predicted": pred,
            "score": res1["risk_score"],
            "emergency": res1["emergency_priority"],
            "desc": c["desc"][:70],
        })

    total = len(INDEPENDENT_SYNTHETIC_CASES)
    summary = {
        "data_origin": "SYNTHETIC_INDEPENDENT_EVAL_DATA",
        "total_cases": total,
        "classification_accuracy": round(correct / total, 4),
        "critical_false_negatives_to_low_or_medium": critical_fn_to_low_or_med,
        "minor_false_positives_to_high_or_critical": low_fp_to_high_or_crit,
        "repeat_consistency_rate": round(repeat_consistent / total, 4),
        "explanation_score_agreement_rate": round(explanation_consistent / total, 4),
        "confusion_matrix": confusion,
        "details": details,
    }

    os.makedirs(os.path.dirname(report_out), exist_ok=True)
    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    return summary


if __name__ == "__main__":
    run_evaluation()
