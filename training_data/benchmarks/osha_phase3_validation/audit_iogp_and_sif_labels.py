"""
Phase A & Phase B (Steps 1-4): Deep Audit of IOGP Candidate & OSHA SIF Labels
===========================================================================
1. Audits IOGP candidate (`0.9840` OSHA / `1.0000` synthetic):
   - Leakage & duplicate checks (text_hash, normalized text, synthetic template uniqueness)
   - Cross-checks pseudo-labels against independent OSHA OIICS metadata (`event_title`, `source_title`)
   - Measures independent OIICS corroboration rate and concrete false-positive examples
2. Audits OSHA SIF rule-triaged labels (`27,605` SIF / `14,941` Non-SIF / `63,226` Uncertain):
   - Flags OIICS-contradicted / edge-case labels (e.g. "blood pressure", "heat exhaustion",
     "forklift operator fell at home/office", same-level slips tagged SIF, or powered/fall
     incidents tagged Non-SIF)
   - Exports `human_review_annotation_queue.csv` (stratified across suspected FP, suspected FN,
     and high-priority UNCERTAIN records)
   - Compares OSHA vs Existing Oil & Gas training distributions
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

PHASE3_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE3_DIR.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from training.data_pipeline import load_combined_sif_datasets, split_safety_data

OSHA_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
MANIFEST_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "osha_annotation_manifest.csv"
IOGP_TEST_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "iogp_candidate" / "osha_iogp_test.csv"
SIF_TEST_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "sif_candidate" / "osha_sif_test.csv"
SYNTH_IOGP_CSV = PROJECT_ROOT / "ml" / "data" / "SafetyAI_Synthetic_15000_dataset1.csv"

PROD_IOGP_JOBLIB = PROJECT_ROOT / "ml" / "models" / "iogp_lsr_model.joblib"
CAND_IOGP_JOBLIB = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_phase2_sif_iogp" / "iogp_candidate" / "iogp_lsr_candidate.joblib"


def norm_txt(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def sha_hash(s: Any) -> str:
    c = re.sub(r"[^a-z0-9\s]", "", norm_txt(s))
    return hashlib.sha256(c.encode("utf-8")).hexdigest()


def check_iogp_oiics_corroboration(row: pd.Series) -> str:
    """
    Independent corroboration check using OSHA OIICS `event_title`, `source_title`,
    and `nature_title` (NOT narrative keywords).
    """
    lbl = str(row["iogp_candidate_label"])
    evt = str(row.get("event_title", "")).lower()
    src = str(row.get("source_title", "")).lower()
    nat = str(row.get("nature_title", "")).lower()
    comb = f"{evt} {src} {nat}"

    if evt == "nonclassifiable" and src == "nonclassifiable":
        return "OIICS_NONCLASSIFIABLE"

    if lbl == "Driving":
        if any(k in comb for k in ["forklift", "truck", "vehicle", "tractor", "loader", "pallet jack", "cart", "roadway", "transportation", "motorized", "highway"]):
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


def main() -> None:
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    osha = pd.read_csv(OSHA_CSV, low_memory=False)
    manifest = pd.read_csv(MANIFEST_CSV, low_memory=False)
    iogp_test = pd.read_csv(IOGP_TEST_CSV, low_memory=False)
    sif_test = pd.read_csv(SIF_TEST_CSV, low_memory=False)

    # Merge manifest with OSHA OIICS columns via source_upa
    merged = manifest.merge(
        osha[["source_upa", "report_text", "observed_severity", "primary_naics", "event_title", "source_title", "nature_title", "part_of_body_title"]],
        on="source_upa",
        how="left",
    )

    # =========================================================================
    # PHASE A: IOGP AUDIT
    # =========================================================================
    iogp_test_merged = iogp_test.merge(
        osha[["source_upa", "event_title", "source_title", "nature_title", "employer", "date"]],
        on="source_upa",
        how="left",
    )
    iogp_test_merged["oiics_status"] = iogp_test_merged.apply(check_iogp_oiics_corroboration, axis=1)
    oiics_summary = iogp_test_merged["oiics_status"].value_counts().to_dict()
    oiics_by_class = pd.crosstab(iogp_test_merged["iogp_candidate_label"], iogp_test_merged["oiics_status"]).to_dict(orient="index")

    # Check synthetic IOGP dataset template structure & leakage
    syn_df = pd.read_csv(SYNTH_IOGP_CSV).dropna(subset=["report_text", "life_saving_rule"]).copy()
    syn_raw_len = len(syn_df)
    syn_df["_norm"] = syn_df["report_text"].apply(norm_txt)
    syn_dedup = syn_df.drop_duplicates(subset=["_norm", "life_saving_rule"]).copy()
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(syn_dedup["report_text"], syn_dedup["life_saving_rule"], test_size=0.20, random_state=42, stratify=syn_dedup["life_saving_rule"])
    syn_tr_norms = set(Xs_tr.apply(norm_txt))
    syn_te_norms = set(Xs_te.apply(norm_txt))
    syn_overlap_dropped = len(syn_tr_norms & syn_te_norms)
    Xs_te_clean = Xs_te[~Xs_te.apply(norm_txt).isin(syn_tr_norms)]

    # Check 3-word prefix diversity in synthetic dataset (template check)
    syn_prefixes = syn_dedup["_norm"].str.split().str[:4].str.join(" ").nunique()
    osha_prefixes = iogp_test_merged["report_text"].apply(norm_txt).str.split().str[:4].str.join(" ").nunique()

    # Check OSHA IOGP train vs test overlap & cross-dataset overlap
    iogp_test_hashes = set(iogp_test_merged["report_text"].apply(sha_hash))
    osha_iogp_eligible = merged[merged["iogp_readiness_tier"].isin(["SINGLE_RULE_MATCH", "CONFIRMED_OUTSIDE_IOGP"])].copy()
    osha_iogp_eligible["_hash"] = osha_iogp_eligible["report_text"].apply(sha_hash)
    osha_iogp_train_hashes = set(osha_iogp_eligible[~osha_iogp_eligible["_hash"].isin(iogp_test_hashes)]["_hash"])

    # Evaluate IOGP candidate ONLY on independently OIICS-corroborated OSHA test subset
    cand_iogp = joblib.load(CAND_IOGP_JOBLIB)
    prod_iogp = joblib.load(PROD_IOGP_JOBLIB)
    corrob_df = iogp_test_merged[iogp_test_merged["oiics_status"] == "CORROBORATED"].copy()
    corrob_preds_cand = cand_iogp.predict(corrob_df["report_text"].tolist())
    corrob_preds_prod = prod_iogp.predict(corrob_df["report_text"].tolist())
    corrob_acc_cand = float((corrob_preds_cand == corrob_df["iogp_candidate_label"]).mean())
    corrob_acc_prod = float((corrob_preds_prod == corrob_df["iogp_candidate_label"]).mean())

    # Contradicted examples in IOGP
    contrad_examples = iogp_test_merged[iogp_test_merged["oiics_status"] == "CONTRADICTED_OR_INCIDENTAL"][
        ["report_id", "source_upa", "iogp_candidate_label", "event_title", "source_title", "report_text"]
    ].head(10).to_dict(orient="records")

    # =========================================================================
    # PHASE B (1-4): AUDIT OSHA SIF LABELS & BUILD HUMAN-REVIEW QUEUE
    # =========================================================================
    # Detect suspicious / potentially mislabelled OSHA SIF records via independent OIICS + text traps
    t_low = merged["report_text"].fillna("").astype(str).str.lower()
    evt_low = merged["event_title"].fillna("").astype(str).str.lower()
    src_low = merged["source_title"].fillna("").astype(str).str.lower()
    nat_low = merged["nature_title"].fillna("").astype(str).str.lower()

    # Suspicious SIF-potential False Positives:
    # 1) Thermal triggered on environmental heat / dehydration / food/beverage burn (not fire/explosion/steam)
    fp_env_heat = (merged["sif_candidate_label"] == "SIF-potential") & (
        evt_low.str.contains("environmental heat|environmental cold") | src_low.str.contains("heat-environmental|food|beverage")
    )
    # 2) Pressure triggered on medical blood pressure / pressure ulcer / pressure sore / air pressure tire? (exclude medical blood pressure!)
    fp_med_pressure = (merged["sif_candidate_label"] == "SIF-potential") & (
        t_low.str.contains(r"\bblood pressure\b|\bpressure ulcer\b|\bpressure sore\b|\bbarometric\b", regex=True)
    )
    # 3) Same-level slip/trip or overexertion tagged SIF because narrative incidentally mentioned "truck driver" or "chemical" or "hot"
    fp_same_level = (merged["sif_candidate_label"] == "SIF-potential") & (
        evt_low.str.contains("fall on same level|slip or trip without fall|overexertion|repetitive motion|bodily reaction")
    )
    # 4) Chemical triggered by non-hazardous cleaner / bleach / soap / sanitizer irritation without severe toxic release
    fp_minor_chem = (merged["sif_candidate_label"] == "SIF-potential") & (
        t_low.str.contains(r"\bdish soap\b|\bhand sanitizer\b|\bcleaning solution\b|\bbleach\b", regex=True) & ~t_low.str.contains(r"\bexplosion\b|\bchlorine gas\b|\bconfined\b", regex=True)
    )

    # Suspicious Non-SIF-potential False Negatives:
    # 1) Non-SIF label where OIICS says Fall to lower level, Struck by powered vehicle, Electric shock, Fire/Explosion, Confined space
    fn_oiics_high = (merged["sif_candidate_label"] == "Non-SIF-potential") & (
        evt_low.str.contains("fall to lower level|electric|explosion|fire|caught in running|struck by")
        | nat_low.str.contains("electrocution|intracranial|amputation")
    )

    merged["sif_audit_flag"] = "CLEAN"
    merged.loc[fp_env_heat, "sif_audit_flag"] = "SUSPECTED_FP_ENV_HEAT_OR_FOOD"
    merged.loc[fp_med_pressure, "sif_audit_flag"] = "SUSPECTED_FP_MEDICAL_PRESSURE"
    merged.loc[fp_same_level, "sif_audit_flag"] = "SUSPECTED_FP_SAME_LEVEL_OR_ERGONOMIC"
    merged.loc[fp_minor_chem, "sif_audit_flag"] = "SUSPECTED_FP_MINOR_CLEANER"
    merged.loc[fn_oiics_high, "sif_audit_flag"] = "SUSPECTED_FN_HIGH_SEVERITY_OIICS"

    audit_flag_counts = merged.groupby(["sif_candidate_label", "sif_audit_flag"]).size().to_dict()

    # Build stratified Human-Review Annotation Queue (~1,500 rows)
    q_parts = []
    # 1. All/up to 400 suspected FP rows
    sus_fp = merged[merged["sif_audit_flag"].str.startswith("SUSPECTED_FP")].copy()
    if len(sus_fp) > 0:
        sus_fp["review_priority"] = "HIGH_SUSPECTED_FALSE_POSITIVE"
        q_parts.append(sus_fp.sample(n=min(400, len(sus_fp)), random_state=42))

    # 2. All/up to 300 suspected FN rows
    sus_fn = merged[merged["sif_audit_flag"] == "SUSPECTED_FN_HIGH_SEVERITY_OIICS"].copy()
    if len(sus_fn) > 0:
        sus_fn["review_priority"] = "HIGH_SUSPECTED_FALSE_NEGATIVE"
        q_parts.append(sus_fn.sample(n=min(300, len(sus_fn)), random_state=42))

    # 3. Stratified sample from UNCERTAIN_NEEDS_REVIEW (machinery, fall elevation, insufficient detail, short/unknown sev)
    unc = merged[merged["sif_readiness_tier"] == "UNCERTAIN_NEEDS_REVIEW"].copy()
    if len(unc) > 0:
        unc["review_priority"] = "MEDIUM_UNCERTAIN_" + unc["sif_evidence_reason"].astype(str)
        # Take up to 200 from top 3 uncertain reasons + all observed_severity==UNKNOWN
        unk_sev = unc[unc["observed_severity"] == "UNKNOWN"]
        q_parts.append(unk_sev)
        for rsn in ["machinery_or_pinch_needs_energy_barrier_review", "fall_elevation_or_barrier_ambiguous", "insufficient_energy_exposure_or_barrier_detail"]:
            sub = unc[unc["sif_evidence_reason"] == rsn]
            q_parts.append(sub.sample(n=min(200, len(sub)), random_state=42))

    # 4. Random audit sample of CLEAN SIF & CLEAN Non-SIF (100 each) for precision verification
    for lbl in ["SIF-potential", "Non-SIF-potential"]:
        sub = merged[(merged["sif_candidate_label"] == lbl) & (merged["sif_audit_flag"] == "CLEAN")].copy()
        sub["review_priority"] = f"AUDIT_SAMPLE_{lbl}"
        q_parts.append(sub.sample(n=min(100, len(sub)), random_state=42))

    queue_df = pd.concat(q_parts, ignore_index=True).drop_duplicates(subset=["source_upa"], keep="first")
    queue_df["human_verified_sif_label"] = ""
    queue_df["human_reviewer_notes"] = ""
    q_cols = [
        "report_id", "source_upa", "review_priority", "sif_readiness_tier", "sif_candidate_label",
        "sif_evidence_reason", "sif_audit_flag", "observed_severity", "event_title", "source_title",
        "nature_title", "report_text", "human_verified_sif_label", "human_reviewer_notes",
    ]
    queue_df[q_cols].to_csv(PHASE3_DIR / "human_review_annotation_queue.csv", index=False, encoding="utf-8")

    # Compare OSHA vs Existing Oil & Gas training distributions
    ex_df, _ = load_combined_sif_datasets(PROJECT_ROOT, mask_leakage=True, deduplicate=True)
    ex_splits = split_safety_data(ex_df, text_col="clean_text", target_col="standard_label", random_state=42)
    ex_tr = ex_splits["train"]
    ex_wc = ex_tr["clean_text"].str.split().str.len()
    osha_clean_sub = merged[merged["sif_candidate_label"].isin(["SIF-potential", "Non-SIF-potential"])]
    osha_wc = osha_clean_sub["report_text"].str.split().str.len()

    audit_report = {
        "phase_a_iogp_audit": {
            "synthetic_dataset_raw_rows": syn_raw_len,
            "synthetic_dataset_dedup_rows": len(syn_dedup),
            "synthetic_train_test_overlap_before_filter": syn_overlap_dropped,
            "synthetic_clean_test_rows": len(Xs_te_clean),
            "synthetic_4word_prefix_diversity": int(syn_prefixes),
            "osha_iogp_test_4word_prefix_diversity": int(osha_prefixes),
            "osha_train_test_hash_overlap": len(osha_iogp_train_hashes & iogp_test_hashes),
            "osha_iogp_test_oiics_corroboration": oiics_summary,
            "osha_iogp_test_oiics_by_class": oiics_by_class,
            "corroborated_subset_accuracy_candidate": round(corrob_acc_cand, 4),
            "corroborated_subset_accuracy_production": round(corrob_acc_prod, 4),
            "corroborated_subset_count": len(corrob_df),
            "contradicted_examples_sample": contrad_examples,
        },
        "phase_b_sif_audit": {
            "osha_sif_label_counts": merged["sif_candidate_label"].value_counts().to_dict(),
            "audit_flag_breakdown": {f"{k[0]} | {k[1]}": int(v) for k, v in audit_flag_counts.items()},
            "suspected_fp_total": int((merged["sif_audit_flag"].str.startswith("SUSPECTED_FP")).sum()),
            "suspected_fn_total": int((merged["sif_audit_flag"] == "SUSPECTED_FN_HIGH_SEVERITY_OIICS").sum()),
            "human_review_queue_rows": len(queue_df),
            "human_review_queue_breakdown": queue_df["review_priority"].value_counts().to_dict(),
            "distribution_comparison": {
                "existing_train_size": len(ex_tr),
                "existing_train_class_dist": ex_tr["standard_label"].value_counts().to_dict(),
                "existing_train_median_words": float(ex_wc.median()),
                "existing_train_mean_words": round(float(ex_wc.mean()), 1),
                "osha_eligible_size": len(osha_clean_sub),
                "osha_eligible_class_dist": osha_clean_sub["sif_candidate_label"].value_counts().to_dict(),
                "osha_eligible_median_words": float(osha_wc.median()),
                "osha_eligible_mean_words": round(float(osha_wc.mean()), 1),
            },
        },
    }
    (PHASE3_DIR / "phase_ab_audit_results.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print("Audit complete. IOGP OIICS:", oiics_summary)
    print("IOGP corroborated subset acc: cand=", round(corrob_acc_cand, 4), "prod=", round(corrob_acc_prod, 4))
    print("SIF suspected FP:", audit_report["phase_b_sif_audit"]["suspected_fp_total"], "| suspected FN:", audit_report["phase_b_sif_audit"]["suspected_fn_total"])
    print("Human review queue rows:", len(queue_df))


if __name__ == "__main__":
    main()
