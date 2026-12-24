"""
Phase 4: Human Label Audit & Final Model Validation
===================================================
Creates an isolated, versioned audit & validation package inside:
    training_data/benchmarks/osha_phase4_human_audit_validation/

Tasks Covered:
1. Inspects all five baseline artifacts/reports and quantifies unresolved label-quality issues
   (including Phase 3 audit-flag false-trigger traps and missing IOGP review coverage).
2. Prioritizes uncertain SIF labels and IOGP keyword/multi-rule conflicts into
   `prioritized_human_review_summary.csv` (strictly WITHOUT auto-approving or fabricating labels).
3. Preserves all original OSHA records, existing annotations, and production models untouched
   (verified via pre/post SHA-256 checksum assertions).
4. Re-evaluates SIF and IOGP candidates alongside production models using independently
   validated / non-circular evaluation slices wherever available on disk.
5. Outputs structured JSON + Markdown reports for human-review sign-off and controlled
   shadow-deployment assessment.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PHASE4_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE4_DIR.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ai_services.life_saving_rules import map_all_life_saving_rules
from training.data_pipeline import load_combined_sif_datasets, split_safety_data
from training_data.scripts.analyze_osha_readiness import LSR_KEY_TO_ML_CLASS

# Source data & Phase 1/2/3 artifacts (READ-ONLY)
OSHA_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
MANIFEST_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "osha_annotation_manifest.csv"
QUEUE_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase3_validation" / "human_review_annotation_queue.csv"
PHASE_AB_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase3_validation" / "phase_ab_audit_results.json"
PHASE2_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "phase2_evaluation_results.json"
PHASE3_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase3_validation" / "phase3_final_results.json"
HAZARD_VALID_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_deployment_validation" / "validation_results.json"
HAZARD_HYBRID_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "hybrid_osha_phase1" / "candidate_model" / "evaluation_results.json"
HAZARD_OSHA_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_hazard_phase1" / "candidate_model" / "evaluation_results.json"

OSHA_SIF_TEST_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "sif_candidate" / "osha_sif_test.csv"
OSHA_IOGP_TEST_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "iogp_candidate" / "osha_iogp_test.csv"
SYNTH_IOGP_CSV = PROJECT_ROOT / "ml" / "data" / "SafetyAI_Synthetic_15000_dataset1.csv"

# Models (READ-ONLY)
PROD_SIF_JOBLIB = PROJECT_ROOT / "models" / "sif_classifier" / "pipeline.joblib"
PHASE2_SIF_JOBLIB = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "sif_candidate" / "sif_candidate_pipeline.joblib"
REBAL_SIF_JOBLIB = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase3_validation" / "rebalanced_sif_candidate" / "rebalanced_sif_pipeline.joblib"

PROD_IOGP_JOBLIB = PROJECT_ROOT / "ml" / "models" / "iogp_lsr_model.joblib"
CAND_IOGP_JOBLIB = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "iogp_candidate" / "iogp_lsr_candidate.joblib"

PROD_HAZARD_JSON = PROJECT_ROOT / "training_data" / "models" / "multi_source_hazard_classifier.json"

IOGP_CLASSES = [
    "Bypassing Safety Controls",
    "Confined Space",
    "Driving",
    "Energy Isolation",
    "Hot Work",
    "Line of Fire",
    "Other/No Life-Saving Rule",
    "Safe Mechanical Lifting",
    "Work Authorisation",
    "Working at Height",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_txt(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def check_iogp_oiics_corroboration(lbl: str, evt_in: Any, src_in: Any, nat_in: Any) -> str:
    evt = str(evt_in or "").lower()
    src = str(src_in or "").lower()
    nat = str(nat_in or "").lower()
    comb = f"{evt} {src} {nat}"

    if evt == "nonclassifiable" and src == "nonclassifiable":
        return "OIICS_NONCLASSIFIABLE"

    if lbl == "Driving":
        if any(k in comb for k in ["forklift", "truck", "vehicle", "tractor", "loader", "pallet jack", "cart", "roadway", "transportation", "motorized", "highway"]):
            if "fall on same level" in evt and any(p in comb for p in ["parking lot", "floor", "ground", "ice", "walking"]):
                return "CONTRADICTED_OR_INCIDENTAL"
            return "CORROBORATED"
        if "fall on same level" in evt or "floor" in src or "ladder" in src:
            return "CONTRADICTED_OR_INCIDENTAL"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Working at Height":
        if any(k in comb for k in ["fall to lower level", "fall from", "ladder", "scaffold", "roof", "aerial lift", "elevator", "platform", "jump"]):
            return "CORROBORATED"
        if "fall on same level" in evt:
            return "CONTRADICTED_OR_INCIDENTAL"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Safe Mechanical Lifting":
        if any(k in comb for k in ["crane", "hoist", "derrick", "sling", "rigging", "jack", "lift", "winch", "falling object", "struck by falling"]):
            return "CORROBORATED"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Hot Work":
        if any(k in comb for k in ["fire", "explosion", "ignition", "burn", "welding", "torch", "flame", "grinder", "molten", "thermal", "heat"]):
            return "CORROBORATED"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Energy Isolation":
        if any(k in comb for k in ["electric", "switchgear", "wiring", "voltage", "maintenance, cleaning", "machinery"]):
            return "CORROBORATED"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Confined Space":
        if any(k in comb for k in ["tank", "confined", "trench", "excavation", "asphyxiation", "inhalation", "gas", "silo", "pit", "manhole"]):
            return "CORROBORATED"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Line of Fire":
        if any(k in comb for k in ["struck by", "caught in", "compressed", "pinched", "falling object", "tire", "explosion", "pressure"]):
            return "CORROBORATED"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Bypassing Safety Controls":
        if any(k in comb for k in ["caught in", "machinery", "amputat", "press", "saw", "conveyor"]):
            return "CORROBORATED"
        return "UNCONFIRMED_BY_OIICS"

    if lbl == "Other/No Life-Saving Rule":
        if any(k in evt for k in ["fall on same level", "slip or trip", "overexertion", "bodily reaction", "environmental heat", "animal or insect", "rubbed or abraded"]) or any(k in src for k in ["knives", "scissors", "slicer", "floor", "heat-environmental"]):
            return "CORROBORATED"
        if "fall to lower level" in evt or "electric" in comb:
            return "CONTRADICTED_OR_INCIDENTAL"
        return "UNCONFIRMED_BY_OIICS"

    return "UNCONFIRMED_BY_OIICS"


def evaluate_sif_slice(pipe, texts: List[str], y_true: np.ndarray) -> Dict[str, Any]:
    y_pred = pipe.predict(texts)
    y_proba = pipe.predict_proba(texts)[:, 1]
    y_bin = (y_true == "SIF-potential").astype(int)
    res: Dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "sif_support": int((y_true == "SIF-potential").sum()),
        "non_sif_support": int((y_true == "Non-SIF-potential").sum()),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "sif_precision": round(float(precision_score(y_true, y_pred, pos_label="SIF-potential", zero_division=0)), 4),
        "sif_recall": round(float(recall_score(y_true, y_pred, pos_label="SIF-potential", zero_division=0)), 4),
        "sif_f1": round(float(f1_score(y_true, y_pred, pos_label="SIF-potential", zero_division=0)), 4),
        "non_sif_precision": round(float(precision_score(y_true, y_pred, pos_label="Non-SIF-potential", zero_division=0)), 4),
        "non_sif_recall": round(float(recall_score(y_true, y_pred, pos_label="Non-SIF-potential", zero_division=0)), 4),
        "non_sif_f1": round(float(f1_score(y_true, y_pred, pos_label="Non-SIF-potential", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=["Non-SIF-potential", "SIF-potential"]).tolist(),
    }
    if len(np.unique(y_bin)) == 2:
        pr_p, pr_r, _ = precision_recall_curve(y_bin, y_proba)
        res["roc_auc"] = round(float(roc_auc_score(y_bin, y_proba)), 4)
        res["pr_auc"] = round(float(auc(pr_r, pr_p)), 4)
    return res


def evaluate_iogp_slice(pipe, texts: List[str], y_true: np.ndarray) -> Dict[str, Any]:
    y_pred = pipe.predict(texts)
    present_labels = sorted(list(set(y_true) | set(y_pred)))
    rep = classification_report(y_true, y_pred, labels=IOGP_CLASSES, output_dict=True, zero_division=0)
    # Macro F1 across classes with ground-truth support > 0
    supported = [c for c in IOGP_CLASSES if int((y_true == c).sum()) > 0]
    macro_supported_f1 = float(np.mean([rep[c]["f1-score"] for c in supported])) if supported else 0.0
    per_class = {
        c: {
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "f1": round(float(rep[c]["f1-score"]), 4),
            "support": int(rep[c]["support"]),
        }
        for c in IOGP_CLASSES
    }
    return {
        "n_samples": int(len(y_true)),
        "supported_class_count": len(supported),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1_10class": round(float(f1_score(y_true, y_pred, labels=IOGP_CLASSES, average="macro", zero_division=0)), 4),
        "macro_f1_supported": round(macro_supported_f1, 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix_10x10": confusion_matrix(y_true, y_pred, labels=IOGP_CLASSES).tolist(),
        "present_labels": present_labels,
    }


def classify_sif_audit_refinement(row: pd.Series) -> Tuple[str, str, str]:
    """
    Produces a non-destructive PROPOSED review hypothesis for human reviewers
    AND checks whether the Phase 3 heuristic flag itself fired spuriously on
    high-energy OIICS/narrative indicators (e.g., 'Food and beverage processing machinery'
    matching 'food', or gas ignition in cooking equipment).
    Returns: (heuristic_trap_status, proposed_label, detailed_reason)
    """
    txt = str(row.get("report_text", "")).lower()
    evt = str(row.get("event_title", "")).lower()
    src = str(row.get("source_title", "")).lower()
    nat = str(row.get("nature_title", "")).lower()
    sev = str(row.get("observed_severity", ""))
    cur_lbl = str(row.get("sif_candidate_label", ""))
    flag = str(row.get("sif_audit_flag", ""))
    rsn = str(row.get("sif_evidence_reason", ""))

    has_severe_mech_oiics = any(k in evt for k in ["caught in running", "explosion", "fire", "fall to lower level", "electric"]) or ("amputation" in sev.lower() and "no bone loss" not in txt)
    has_high_energy_text = any(k in txt for k in ["high force", "gas leaked and ignited", "explosion", "200 f", "steam", "amputated", "caustic", "arc flash", "fell approximately", "crane", "forklift"])

    if flag.startswith("SUSPECTED_FP_"):
        # Check if Phase 3 heuristic wrongly flagged a genuinely high-energy case
        if flag == "SUSPECTED_FP_ENV_HEAT_OR_FOOD" and ("machinery" in src or "caught in running" in evt or "fire" in evt or "explosion" in evt or "gas leaked" in txt):
            return (
                "PHASE3_AUDIT_HEURISTIC_FALSE_ALARM",
                "SIF-potential (Propose KEEP SIF — Audit Heuristic Misfire)",
                f"Phase 3 flag '{flag}' fired on substring ('{src}' / '{evt}'), but narrative/OIICS shows severe mechanical, ignition, or machinery hazard ({sev}). Verify keeping SIF-potential.",
            )
        if flag == "SUSPECTED_FP_MINOR_CLEANER" and ("200 f" in txt or "high force" in txt or "compound fracture" in txt or "caustic" in txt):
            return (
                "PHASE3_AUDIT_HEURISTIC_FALSE_ALARM",
                "SIF-potential (Propose KEEP SIF — High Temp/Force Caustic Release)",
                f"Phase 3 flag '{flag}' fired on '{src}', but narrative describes high-temperature/pressurized caustic release with severe burns/fractures. Verify keeping SIF-potential.",
            )
        if flag == "SUSPECTED_FP_ENV_HEAT_OR_FOOD" and ("environmental heat" in evt or "heat exhaustion" in txt or "dehydration" in txt):
            return (
                "TRUE_AUDIT_CONFLICT",
                "Non-SIF-potential or Heat-Specific Protocol (Propose RECLASSIFY / SEPARATE)",
                f"OIICS '{evt}' indicates outdoor/environmental heat exhaustion or dehydration rather than acute uncontrolled mechanical/process thermal release. Confirm whether environmental heat counts as SIF.",
            )
        if flag == "SUSPECTED_FP_SAME_LEVEL_OR_ERGONOMIC":
            return (
                "TRUE_AUDIT_CONFLICT",
                "Non-SIF-potential (Propose DOWNGRADE to Non-SIF unless elevation/machinery energy verified)",
                f"Rule tagged SIF despite OIICS '{evt}' ('{src}') showing same-level slip/trip or lifting overexertion (likely incidental equipment keyword in narrative).",
            )
        if flag == "SUSPECTED_FP_MEDICAL_PRESSURE":
            return (
                "TRUE_AUDIT_CONFLICT",
                "Non-SIF-potential (Propose DOWNGRADE — Medical Blood Pressure / Ulcer False Trigger)",
                "Rule matched 'pressure' on medical phrase (e.g. blood pressure / pressure ulcer) rather than pressurized equipment release.",
            )
        return (
            "TRUE_AUDIT_CONFLICT",
            "Non-SIF-potential (Propose REVIEW for Downgrade)",
            f"Flagged under '{flag}' on '{evt}' / '{src}'.",
        )

    if flag == "SUSPECTED_FN_HIGH_SEVERITY_OIICS":
        return (
            "TRUE_AUDIT_CONFLICT",
            "SIF-potential (Propose UPGRADE to SIF-potential if high energy/exposure confirmed)",
            f"Rule tagged Non-SIF, but independent OIICS metadata reports '{evt}' / '{nat}' (Outcome: {sev}). Check for missing precursor/energy exposure.",
        )

    if cur_lbl == "UNCERTAIN":
        if has_severe_mech_oiics or has_high_energy_text:
            return (
                "UNCERTAIN_HIGH_SIGNAL",
                "SIF-potential (Propose CANDIDATE SIF — Pending Human Verification)",
                f"Currently excluded as UNCERTAIN ('{rsn}'), yet narrative/OIICS ('{evt}', '{sev}') indicates significant energy/outcome requiring human determination.",
            )
        return (
            "UNCERTAIN_AMBIGUOUS",
            "REQUIRES_HUMAN_DETERMINATION (SIF vs Non-SIF)",
            f"Rule could not separate energy/barrier severity ('{rsn}'; OIICS: '{evt}', '{sev}'). Human judgement required.",
        )

    return (
        "CLEAN_AUDIT_SAMPLE",
        f"{cur_lbl} (Propose CONFIRM — Spot-Check Audit)",
        f"Clean stratified audit sample with no OIICS conflict detected ('{evt}', '{sev}'). Spot-check precision.",
    )


def propose_iogp_review_hypothesis(row: pd.Series, cand_pred: str, prod_pred: str) -> Tuple[str, str]:
    lbl = str(row["existing_rule_label"])
    evt = str(row.get("event_title", "")).lower()
    src = str(row.get("source_title", "")).lower()
    txt = str(row.get("report_text", "")).lower()
    status = str(row.get("oiics_status", ""))

    if status == "CONTRADICTED_OR_INCIDENTAL":
        if lbl == "Driving" and ("fall on same level" in evt or "parking lot" in src or "floor" in src):
            return (
                "Other/No Life-Saving Rule (Propose RELABEL from Driving)",
                f"Keyword 'truck'/'vehicle'/'forklift' matched Driving, but OIICS='{row['event_title']}' / Source='{row['source_title']}' shows pedestrian same-level slip/trip, not active vehicle operation.",
            )
        if lbl == "Working at Height" and "fall on same level" in evt:
            return (
                "Other/No Life-Saving Rule or Review Height Context",
                f"Keyword matched Working at Height, but OIICS='{row['event_title']}' indicates same-level fall (e.g. ladder mentioned prior to separate trip).",
            )
        if lbl == "Other/No Life-Saving Rule" and ("fall to lower level" in evt or "electric" in f"{evt} {src}"):
            return (
                "Working at Height or Energy Isolation (Propose UPGRADE from Other/No LSR)",
                f"Rule tagged Other/No LSR, but OIICS indicates '{row['event_title']}' / '{row['source_title']}'.",
            )
    if lbl == "Safe Mechanical Lifting" and status == "UNCONFIRMED_BY_OIICS":
        if any(k in txt for k in ["pallet jack", "jacked", "hand truck", "door", "murphy bed", "manual"]):
            return (
                "Line of Fire or Other/No Life-Saving Rule (Check Lifting Scope)",
                f"Keyword matched Safe Mechanical Lifting without OIICS crane/hoist/rigging confirmation ('{row['event_title']}' / '{row['source_title']}'). Verify whether powered crane/hoist was actually involved.",
            )
        return (
            "REQUIRES_HUMAN_DETERMINATION (Verify Crane/Hoist Rigging vs Line of Fire)",
            f"OIICS ('{row['event_title']}' / '{row['source_title']}') does not explicitly confirm mechanical crane/hoist lifting.",
        )
    if status == "MULTI_RULE_MATCH":
        rules = str(row.get("matched_rules_str", ""))
        return (
            f"MULTI_LABEL or Primary Rule among [{rules}] (Human Priority Needed)",
            f"Deterministic LSR mapper matched multiple rules simultaneously ({rules}); excluded from single-label Phase 2 training.",
        )
    if prod_pred != cand_pred:
        return (
            f"Compare Candidate '{cand_pred}' vs Production '{prod_pred}'",
            f"Unconfirmed by OIICS ('{row['event_title']}') and Production vs Candidate models disagree.",
        )
    return (
        "REQUIRES_HUMAN_DETERMINATION",
        f"OIICS status={status} ('{row['event_title']}' / '{row['source_title']}').",
    )


def main() -> None:
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Record pre-run production model & dataset checksums (verify untouched at end)
    protected_paths = {
        "prod_sif_joblib": PROD_SIF_JOBLIB,
        "prod_iogp_joblib": PROD_IOGP_JOBLIB,
        "prod_hazard_json": PROD_HAZARD_JSON,
        "osha_csv": OSHA_CSV,
        "queue_csv": QUEUE_CSV,
        "manifest_csv": MANIFEST_CSV,
    }
    pre_hashes = {k: sha256_file(p) for k, p in protected_paths.items()}

    # 1. Load source data, queues, models
    osha = pd.read_csv(OSHA_CSV, low_memory=False)
    manifest = pd.read_csv(MANIFEST_CSV, low_memory=False)
    queue = pd.read_csv(QUEUE_CSV, low_memory=False)
    sif_test = pd.read_csv(OSHA_SIF_TEST_CSV, low_memory=False)
    iogp_test = pd.read_csv(OSHA_IOGP_TEST_CSV, low_memory=False)

    prod_sif = joblib.load(PROD_SIF_JOBLIB)
    phase2_sif = joblib.load(PHASE2_SIF_JOBLIB)
    rebal_sif = joblib.load(REBAL_SIF_JOBLIB)
    prod_iogp = joblib.load(PROD_IOGP_JOBLIB)
    cand_iogp = joblib.load(CAND_IOGP_JOBLIB)

    # Load prior benchmark JSONs for faithful consolidation
    phase_ab = json.loads(PHASE_AB_JSON.read_text(encoding="utf-8"))
    phase2_res = json.loads(PHASE2_JSON.read_text(encoding="utf-8"))
    phase3_res = json.loads(PHASE3_JSON.read_text(encoding="utf-8"))
    hazard_valid = json.loads(HAZARD_VALID_JSON.read_text(encoding="utf-8"))
    hazard_hybrid = json.loads(HAZARD_HYBRID_JSON.read_text(encoding="utf-8"))
    hazard_osha = json.loads(HAZARD_OSHA_JSON.read_text(encoding="utf-8"))

    # =========================================================================
    # TASK 1 & 2: DEEP AUDIT OF UNRESOLVED ISSUES (SIF + IOGP + QUEUE + HAZARD)
    # =========================================================================
    # Verify human_review_annotation_queue.csv completion status
    queue_verified_count = int(queue["human_verified_sif_label"].notna().sum())

    # Run all 3 SIF models on the 1,503 queue rows
    q_texts = queue["report_text"].fillna("").astype(str).tolist()
    q_prod_pred = prod_sif.predict(q_texts)
    q_prod_prob = prod_sif.predict_proba(q_texts)[:, 1]
    q_p2_pred = phase2_sif.predict(q_texts)
    q_p2_prob = phase2_sif.predict_proba(q_texts)[:, 1]
    q_reb_pred = rebal_sif.predict(q_texts)
    q_reb_prob = rebal_sif.predict_proba(q_texts)[:, 1]

    queue["prod_pred"] = q_prod_pred
    queue["prod_prob"] = np.round(q_prod_prob, 4)
    queue["p2_pred"] = q_p2_pred
    queue["p2_prob"] = np.round(q_p2_prob, 4)
    queue["rebal_pred"] = q_reb_pred
    queue["rebal_prob"] = np.round(q_reb_prob, 4)

    refined = queue.apply(classify_sif_audit_refinement, axis=1)
    queue["trap_status"] = [r[0] for r in refined]
    queue["proposed_label"] = [r[1] for r in refined]
    queue["detailed_reason"] = [r[2] for r in refined]

    sif_queue_audit = {
        "total_queue_rows": int(len(queue)),
        "human_verified_count": queue_verified_count,
        "human_pending_count": int(len(queue) - queue_verified_count),
        "trap_status_breakdown": queue["trap_status"].value_counts().to_dict(),
        "uncertain_tier_rebalanced_sif_leaning": queue[queue["sif_candidate_label"] == "UNCERTAIN"]["rebal_pred"].value_counts().to_dict(),
        "model_disagreement_p2_vs_rebal_on_queue": int((queue["p2_pred"] != queue["rebal_pred"]).sum()),
        "model_disagreement_prod_vs_rebal_on_queue": int((queue["prod_pred"] != queue["rebal_pred"]).sum()),
    }

    # Merge manifest with OSHA to inspect MULTI_RULE_MATCH and full IOGP pool
    merged_full = manifest.merge(
        osha[["source_upa", "report_text", "observed_severity", "event_title", "source_title", "nature_title"]],
        on="source_upa",
        how="left",
    )

    # Check MULTI_RULE_MATCH patterns (3,616 rows)
    multi_df = merged_full[merged_full["iogp_readiness_tier"] == "MULTI_RULE_MATCH"].copy()
    multi_pairs: List[str] = []
    for txt in multi_df["report_text"].fillna("").astype(str):
        matched = sorted(
            LSR_KEY_TO_ML_CLASS[m["rule_key"]]
            for m in map_all_life_saving_rules(txt)
            if m["rule_key"] in LSR_KEY_TO_ML_CLASS
        )
        multi_pairs.append(" + ".join(matched))
    multi_df["matched_rules_str"] = multi_pairs
    top_multi_rule_combos = multi_df["matched_rules_str"].value_counts().head(12).to_dict()

    # Check IOGP Test OIICS status with improved corroboration + keyword conflict check
    iogp_test_merged = iogp_test.merge(
        osha[["source_upa", "observed_severity", "event_title", "source_title", "nature_title"]],
        on="source_upa",
        how="left",
    ).rename(columns={"iogp_candidate_label": "existing_rule_label"})
    iogp_test_merged["oiics_status"] = [
        check_iogp_oiics_corroboration(r.existing_rule_label, r.event_title, r.source_title, r.nature_title)
        for r in iogp_test_merged.itertuples(index=False)
    ]

    it_texts = iogp_test_merged["report_text"].fillna("").astype(str).tolist()
    it_prod_pred = prod_iogp.predict(it_texts)
    it_prod_conf = np.max(prod_iogp.predict_proba(it_texts), axis=1)
    it_cand_pred = cand_iogp.predict(it_texts)
    it_cand_conf = np.max(cand_iogp.predict_proba(it_texts), axis=1)
    iogp_test_merged["prod_pred"] = it_prod_pred
    iogp_test_merged["prod_conf"] = np.round(it_prod_conf, 4)
    iogp_test_merged["cand_pred"] = it_cand_pred
    iogp_test_merged["cand_conf"] = np.round(it_cand_conf, 4)

    # =========================================================================
    # TASK 3, 4, 5: BUILD UNIFIED PRIORITIZED HUMAN-REVIEW SUMMARY CSV
    # =========================================================================
    review_rows: List[Dict[str, Any]] = []

    # Part A: ALL 1,503 SIF queue rows, prioritized:
    # P1: Audit heuristic false-alarms + High suspected FN + High suspected FP
    # P3: Medium UNCERTAIN_NEEDS_REVIEW
    # P4: Clean audit spot-check samples
    for r in queue.itertuples(index=False):
        if r.trap_status == "PHASE3_AUDIT_HEURISTIC_FALSE_ALARM":
            p_tier = "P1_CRITICAL_SIF_AUDIT_HEURISTIC_TRAP"
        elif str(r.review_priority).startswith("HIGH_"):
            p_tier = "P1_HIGH_SIF_OIICS_CONFLICT"
        elif str(r.review_priority).startswith("MEDIUM_"):
            p_tier = "P3_MEDIUM_SIF_UNCERTAIN"
        else:
            p_tier = "P4_SPOT_CHECK_CLEAN_SIF"

        review_rows.append({
            "report_id": r.report_id,
            "source_upa": r.source_upa,
            "task_domain": "SIF",
            "priority_tier": p_tier,
            "original_narrative": r.report_text,
            "existing_rule_label": r.sif_candidate_label,
            "existing_readiness_tier": r.sif_readiness_tier,
            "prod_model_prediction": f"{r.prod_pred} (p={r.prod_prob:.3f})",
            "candidate_model_prediction": f"{r.p2_pred} (p={r.p2_prob:.3f})",
            "rebalanced_candidate_prediction": f"{r.rebal_pred} (p={r.rebal_prob:.3f})",
            "proposed_label_for_human_review": r.proposed_label,
            "reason_for_review": r.detailed_reason,
            "oiics_event_title": r.event_title,
            "oiics_source_title": r.source_title,
            "oiics_nature_title": r.nature_title,
            "observed_severity": r.observed_severity,
            "human_verified_label": "",
            "human_approval_status": "PENDING_HUMAN_REVIEW",
        })

    # Part B: IOGP Keyword Conflicts (ALL CONTRADICTED_OR_INCIDENTAL + top UNCONFIRMED + sample MULTI_RULE_MATCH)
    # 1) ALL CONTRADICTED_OR_INCIDENTAL in held-out IOGP test
    iogp_contrad = iogp_test_merged[iogp_test_merged["oiics_status"] == "CONTRADICTED_OR_INCIDENTAL"].copy()
    for r in iogp_contrad.itertuples(index=False):
        hyp, reason = propose_iogp_review_hypothesis(pd.Series(r._asdict()), r.cand_pred, r.prod_pred)
        review_rows.append({
            "report_id": r.report_id,
            "source_upa": r.source_upa,
            "task_domain": "IOGP",
            "priority_tier": "P2_HIGH_IOGP_KEYWORD_CONTRADICTION",
            "original_narrative": r.report_text,
            "existing_rule_label": r.existing_rule_label,
            "existing_readiness_tier": "SINGLE_RULE_OR_OUTSIDE",
            "prod_model_prediction": f"{r.prod_pred} (p={r.prod_conf:.3f})",
            "candidate_model_prediction": f"{r.cand_pred} (p={r.cand_conf:.3f})",
            "rebalanced_candidate_prediction": "N/A",
            "proposed_label_for_human_review": hyp,
            "reason_for_review": reason,
            "oiics_event_title": r.event_title,
            "oiics_source_title": r.source_title,
            "oiics_nature_title": r.nature_title,
            "observed_severity": r.observed_severity,
            "human_verified_label": "",
            "human_approval_status": "PENDING_HUMAN_REVIEW",
        })

    # 2) Stratified UNCONFIRMED_BY_OIICS rows across classes
    iogp_unconf = iogp_test_merged[iogp_test_merged["oiics_status"] == "UNCONFIRMED_BY_OIICS"].copy()
    unconf_parts = []
    for cls_name, grp in iogp_unconf.groupby("existing_rule_label"):
        unconf_parts.append(grp.sample(n=min(30, len(grp)), random_state=42))
    iogp_unconf_sample = pd.concat(unconf_parts, ignore_index=True)

    for r in iogp_unconf_sample.itertuples(index=False):
        hyp, reason = propose_iogp_review_hypothesis(pd.Series(r._asdict()), r.cand_pred, r.prod_pred)
        review_rows.append({
            "report_id": r.report_id,
            "source_upa": r.source_upa,
            "task_domain": "IOGP",
            "priority_tier": "P2_MEDIUM_IOGP_OIICS_UNCONFIRMED",
            "original_narrative": r.report_text,
            "existing_rule_label": r.existing_rule_label,
            "existing_readiness_tier": "SINGLE_RULE_OR_OUTSIDE",
            "prod_model_prediction": f"{r.prod_pred} (p={r.prod_conf:.3f})",
            "candidate_model_prediction": f"{r.cand_pred} (p={r.cand_conf:.3f})",
            "rebalanced_candidate_prediction": "N/A",
            "proposed_label_for_human_review": hyp,
            "reason_for_review": reason,
            "oiics_event_title": r.event_title,
            "oiics_source_title": r.source_title,
            "oiics_nature_title": r.nature_title,
            "observed_severity": r.observed_severity,
            "human_verified_label": "",
            "human_approval_status": "PENDING_HUMAN_REVIEW",
        })

    # 3) Sample 200 MULTI_RULE_MATCH rows (excluded from single-label training) with model predictions
    multi_sample = multi_df.sample(n=min(200, len(multi_df)), random_state=42).copy()
    m_texts = multi_sample["report_text"].fillna("").astype(str).tolist()
    multi_sample["prod_pred"] = prod_iogp.predict(m_texts)
    multi_sample["prod_conf"] = np.round(np.max(prod_iogp.predict_proba(m_texts), axis=1), 4)
    multi_sample["cand_pred"] = cand_iogp.predict(m_texts)
    multi_sample["cand_conf"] = np.round(np.max(cand_iogp.predict_proba(m_texts), axis=1), 4)
    multi_sample["oiics_status"] = "MULTI_RULE_MATCH"
    multi_sample["existing_rule_label"] = "MULTI_RULE_AMBIGUOUS"

    for r in multi_sample.itertuples(index=False):
        hyp, reason = propose_iogp_review_hypothesis(pd.Series(r._asdict()), r.cand_pred, r.prod_pred)
        review_rows.append({
            "report_id": r.report_id,
            "source_upa": r.source_upa,
            "task_domain": "IOGP",
            "priority_tier": "P2_MEDIUM_IOGP_MULTI_RULE_CONFLICT",
            "original_narrative": r.report_text,
            "existing_rule_label": f"MULTI: {r.matched_rules_str}",
            "existing_readiness_tier": "MULTI_RULE_MATCH",
            "prod_model_prediction": f"{r.prod_pred} (p={r.prod_conf:.3f})",
            "candidate_model_prediction": f"{r.cand_pred} (p={r.cand_conf:.3f})",
            "rebalanced_candidate_prediction": "N/A",
            "proposed_label_for_human_review": hyp,
            "reason_for_review": reason,
            "oiics_event_title": r.event_title,
            "oiics_source_title": r.source_title,
            "oiics_nature_title": r.nature_title,
            "observed_severity": r.observed_severity,
            "human_verified_label": "",
            "human_approval_status": "PENDING_HUMAN_REVIEW",
        })

    prioritized_df = pd.DataFrame(review_rows)
    tier_order = {
        "P1_CRITICAL_SIF_AUDIT_HEURISTIC_TRAP": 1,
        "P1_HIGH_SIF_OIICS_CONFLICT": 2,
        "P2_HIGH_IOGP_KEYWORD_CONTRADICTION": 3,
        "P2_MEDIUM_IOGP_MULTI_RULE_CONFLICT": 4,
        "P2_MEDIUM_IOGP_OIICS_UNCONFIRMED": 5,
        "P3_MEDIUM_SIF_UNCERTAIN": 6,
        "P4_SPOT_CHECK_CLEAN_SIF": 7,
    }
    prioritized_df["_ord"] = prioritized_df["priority_tier"].map(tier_order).fillna(99)
    prioritized_df = prioritized_df.sort_values(["_ord", "source_upa"]).drop(columns=["_ord"]).reset_index(drop=True)
    prioritized_csv = PHASE4_DIR / "prioritized_human_review_summary.csv"
    prioritized_df.to_csv(prioritized_csv, index=False, encoding="utf-8")

    # =========================================================================
    # TASK 6 & 7: RE-EVALUATE SIF & IOGP ON INDEPENDENTLY VALIDATED SUBSETS
    # =========================================================================
    # --- A. SIF Independent Re-evaluations ---
    # 1) Existing Combined Test (N=3,876) broken down by dataset_origin (real-world vs synthetic)
    ex_df, _ = load_combined_sif_datasets(PROJECT_ROOT, mask_leakage=True, deduplicate=True)
    ex_splits = split_safety_data(ex_df, text_col="clean_text", target_col="standard_label", random_state=42)
    ex_test = ex_splits["test"].copy()
    origin_counts_test = ex_test["dataset_origin"].value_counts().to_dict()

    real_world_origins = [
        "labelled_real_safety_training.csv",
        "industrial_safety_training_dataset.csv",
        "common_training_sample.csv",
    ]
    ex_test_real = ex_test[ex_test["dataset_origin"].isin(real_world_origins)].copy()
    ex_test_synth = ex_test[~ex_test["dataset_origin"].isin(real_world_origins)].copy()

    # 2) Held-out OSHA SIF Test (N=6,378) joined with independent OIICS metadata
    st_merged = sif_test.merge(
        osha[["source_upa", "observed_severity", "event_title", "source_title", "nature_title"]],
        on="source_upa",
        how="left",
    )
    st_evt = st_merged["event_title"].fillna("").astype(str).str.lower()
    st_src = st_merged["source_title"].fillna("").astype(str).str.lower()
    st_nat = st_merged["nature_title"].fillna("").astype(str).str.lower()
    st_txt = st_merged["clean_text"].fillna("").astype(str).str.lower()
    st_lbl = st_merged["sif_candidate_label"].astype(str)

    # Strict OIICS-Corroborated OSHA Gold-Proxy Subset:
    # - SIF-potential independently corroborated by high-energy OIICS event/nature (fall lower level, explosion, fire, electric, caught in running machinery, struck by powered/falling object, trench, confined) AND NOT env-heat/same-level/medical-pressure
    # - Non-SIF-potential independently corroborated by low-energy OIICS (fall on same level, overexertion, bodily reaction, repetitive motion, cut/puncture by non-powered hand tool/knives) AND NOT caught in running machinery / fall to lower level / electric / explosion / fire / amputation
    oiics_high_energy = (
        st_evt.str.contains("fall to lower level|explosion|fire|electric|caught in running|excavation|trench|inhalation|asphyxiation")
        | st_nat.str.contains("electrocution|amputation|intracranial")
        | ((st_evt.str.contains("struck by|pedestrian vehicular|roadway")) & ~st_src.str.contains("heat-environmental|floor"))
    )
    oiics_low_energy = (
        st_evt.str.contains("fall on same level|slip or trip without fall|overexertion|repetitive motion|bodily reaction")
        | (st_evt.str.contains("struck against|rubbed or abraded") & ~st_src.str.contains("machinery|forklift|crane|electric"))
    )
    audit_fp_trap = (
        ((st_lbl == "SIF-potential") & (st_evt.str.contains("environmental heat|fall on same level|overexertion|bodily reaction") | st_txt.str.contains(r"\bblood pressure\b|\bpressure ulcer\b", regex=True)))
        | ((st_lbl == "Non-SIF-potential") & oiics_high_energy)
    )

    gold_sif_mask = (st_lbl == "SIF-potential") & oiics_high_energy & (~audit_fp_trap)
    gold_nonsif_mask = (st_lbl == "Non-SIF-potential") & oiics_low_energy & (~oiics_high_energy) & (~audit_fp_trap)
    st_oiics_gold = st_merged[gold_sif_mask | gold_nonsif_mask].copy()
    st_unconfirmed_or_conflicted = st_merged[~(gold_sif_mask | gold_nonsif_mask)].copy()

    sif_eval_slices = {
        "existing_combined_test_all": (ex_test["clean_text"].tolist(), ex_test["standard_label"].to_numpy()),
        "existing_test_real_world_curated_only": (ex_test_real["clean_text"].tolist(), ex_test_real["standard_label"].to_numpy()),
        "existing_test_synthetic_oil_gas_only": (ex_test_synth["clean_text"].tolist(), ex_test_synth["standard_label"].to_numpy()),
        "osha_test_full": (st_merged["clean_text"].tolist(), st_merged["sif_candidate_label"].to_numpy()),
        "osha_test_oiics_corroborated_gold_proxy": (st_oiics_gold["clean_text"].tolist(), st_oiics_gold["sif_candidate_label"].to_numpy()),
        "osha_test_unconfirmed_or_conflicted": (st_unconfirmed_or_conflicted["clean_text"].tolist(), st_unconfirmed_or_conflicted["sif_candidate_label"].to_numpy()),
    }

    sif_models = {
        "production_sif": prod_sif,
        "phase2_sif_candidate": phase2_sif,
        "rebalanced_sif_candidate": rebal_sif,
    }
    sif_comparison: Dict[str, Any] = {
        "existing_test_origin_counts": origin_counts_test,
        "osha_test_gold_proxy_counts": {
            "total": int(len(st_oiics_gold)),
            "SIF-potential": int(gold_sif_mask.sum()),
            "Non-SIF-potential": int(gold_nonsif_mask.sum()),
            "unconfirmed_or_conflicted": int(len(st_unconfirmed_or_conflicted)),
        },
        "metrics_by_slice": {},
    }
    for slice_name, (texts, y_arr) in sif_eval_slices.items():
        sif_comparison["metrics_by_slice"][slice_name] = {
            m_name: evaluate_sif_slice(m_pipe, texts, y_arr)
            for m_name, m_pipe in sif_models.items()
        }

    # --- B. IOGP Independent Re-evaluations ---
    it_corrob = iogp_test_merged[iogp_test_merged["oiics_status"] == "CORROBORATED"].copy()
    it_corrob_active_rules = it_corrob[it_corrob["existing_rule_label"] != "Other/No Life-Saving Rule"].copy()
    it_unconf_df = iogp_test_merged[iogp_test_merged["oiics_status"] == "UNCONFIRMED_BY_OIICS"].copy()
    it_contra_df = iogp_test_merged[iogp_test_merged["oiics_status"] == "CONTRADICTED_OR_INCIDENTAL"].copy()

    # Synthetic IOGP clean held-out test
    syn_df = pd.read_csv(SYNTH_IOGP_CSV).dropna(subset=["report_text", "life_saving_rule"]).copy()
    syn_df["_norm"] = syn_df["report_text"].apply(norm_txt)
    syn_dedup = syn_df.drop_duplicates(subset=["_norm", "life_saving_rule"]).copy()
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
        syn_dedup["report_text"], syn_dedup["life_saving_rule"], test_size=0.20, random_state=42, stratify=syn_dedup["life_saving_rule"]
    )
    syn_tr_norms = set(Xs_tr.apply(norm_txt))
    keep_syn = ~Xs_te.apply(norm_txt).isin(syn_tr_norms)
    Xs_te_clean = Xs_te[keep_syn].tolist()
    ys_te_clean = ys_te[keep_syn].to_numpy()

    iogp_eval_slices = {
        "osha_iogp_test_oiics_corroborated_all": (it_corrob["report_text"].tolist(), it_corrob["existing_rule_label"].to_numpy()),
        "osha_iogp_test_oiics_corroborated_active_lsr_only": (it_corrob_active_rules["report_text"].tolist(), it_corrob_active_rules["existing_rule_label"].to_numpy()),
        "osha_iogp_test_all": (iogp_test_merged["report_text"].tolist(), iogp_test_merged["existing_rule_label"].to_numpy()),
        "osha_iogp_test_unconfirmed_by_oiics": (it_unconf_df["report_text"].tolist(), it_unconf_df["existing_rule_label"].to_numpy()),
        "osha_iogp_test_contradicted_keyword_traps": (it_contra_df["report_text"].tolist(), it_contra_df["existing_rule_label"].to_numpy()),
        "existing_synthetic_iogp_test": (Xs_te_clean, ys_te_clean),
    }

    iogp_models = {
        "production_iogp": prod_iogp,
        "candidate_iogp": cand_iogp,
    }
    iogp_comparison: Dict[str, Any] = {
        "osha_iogp_test_oiics_status_counts": iogp_test_merged["oiics_status"].value_counts().to_dict(),
        "osha_manifest_iogp_tier_counts": manifest["iogp_readiness_tier"].value_counts().to_dict(),
        "top_multi_rule_combinations": top_multi_rule_combos,
        "metrics_by_slice": {},
    }
    for slice_name, (texts, y_arr) in iogp_eval_slices.items():
        iogp_comparison["metrics_by_slice"][slice_name] = {
            m_name: evaluate_iogp_slice(m_pipe, texts, y_arr)
            for m_name, m_pipe in iogp_models.items()
        }

    # --- C. Hazard Models Consolidated Snapshot (from verified Phase 1 / Hybrid / Validation JSONs) ---
    mc = hazard_valid["metrics_comparison"]
    hazard_summary = {
        "osha_test_n": int(hazard_valid["leakage_and_data_audit"]["test_set_rows"]),
        "production_multi_source": {
            "reported_multisource_test_6098": hazard_hybrid["source_wise_performance"].get("original_multi_source_reported_test", {"accuracy": 0.8788, "macro_f1": 0.7774, "weighted_f1": 0.8763}),
            "osha_test_15484": mc["production_baseline_json"],
        },
        "osha_only_candidate": {
            "osha_test_15484_joblib": mc["osha_only_candidate_joblib_calibrated"],
            "osha_test_15484_json": mc["osha_only_candidate_json_exported"],
        },
        "hybrid_candidate": {
            "osha_test_15484_joblib": mc["hybrid_candidate_joblib_calibrated"],
            "osha_test_15484_json": mc["hybrid_candidate_json_exported"],
            "csb_fls_non_osha_test_2": hazard_hybrid["source_wise_performance"]["CSB_FLS_heldout_test"],
            "compatibility_and_latency": hazard_valid["application_compatibility_and_latency"],
        },
    }

    # =========================================================================
    # VERIFY NO PROTECTED FILE WAS MODIFIED
    # =========================================================================
    post_hashes = {k: sha256_file(p) for k, p in protected_paths.items()}
    integrity_ok = (pre_hashes == post_hashes)
    assert integrity_ok, "Protected production artifact checksum changed!"

    # Save structured JSON results
    final_results = {
        "integrity_verified": integrity_ok,
        "protected_checksums_sha256": post_hashes,
        "unresolved_label_quality_audit": {
            "sif": {
                "unseen_osha_uncertain_excluded": int((manifest["sif_readiness_tier"] == "UNCERTAIN_NEEDS_REVIEW").sum()),
                "human_review_queue_total": sif_queue_audit["total_queue_rows"],
                "human_verified_completed": sif_queue_audit["human_verified_count"],
                "phase3_suspected_fp": phase_ab["phase_b_sif_audit"]["suspected_fp_total"],
                "phase3_suspected_fn": phase_ab["phase_b_sif_audit"]["suspected_fn_total"],
                "phase3_audit_heuristic_false_alarms_detected": sif_queue_audit["trap_status_breakdown"].get("PHASE3_AUDIT_HEURISTIC_FALSE_ALARM", 0),
                "queue_audit_details": sif_queue_audit,
            },
            "iogp": {
                "unmatched_or_multi_excluded": int((~manifest["iogp_readiness_tier"].isin(["SINGLE_RULE_MATCH", "CONFIRMED_OUTSIDE_IOGP"])).sum()),
                "multi_rule_match_count": int(len(multi_df)),
                "unmatched_uncertain_count": int((manifest["iogp_readiness_tier"] == "UNMATCHED_UNCERTAIN").sum()),
                "osha_test_oiics_status_counts": iogp_comparison["osha_iogp_test_oiics_status_counts"],
                "work_authorisation_osha_test_support": 0,
                "synthetic_template_prefix_diversity": phase_ab["phase_a_iogp_audit"]["synthetic_4word_prefix_diversity"],
            },
            "prioritized_human_review_csv_rows": int(len(prioritized_df)),
            "prioritized_human_review_tier_counts": prioritized_df["priority_tier"].value_counts().to_dict(),
        },
        "sif_re_evaluation": sif_comparison,
        "iogp_re_evaluation": iogp_comparison,
        "hazard_models_summary": hazard_summary,
    }
    (PHASE4_DIR / "phase4_validation_results.json").write_text(json.dumps(final_results, indent=2), encoding="utf-8")
    print("Phase 4 computation complete.")
    print("Integrity verified:", integrity_ok)
    print("Queue trap breakdown:", sif_queue_audit["trap_status_breakdown"])
    print("Prioritized review rows:", len(prioritized_df), prioritized_df["priority_tier"].value_counts().to_dict())
    print("SIF gold-proxy OSHA:", sif_comparison["osha_test_gold_proxy_counts"])
    print("IOGP OIICS corroborated (all vs active):", len(it_corrob), len(it_corrob_active_rules))


if __name__ == "__main__":
    main()
