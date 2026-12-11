"""
Real-World Industrial Safety Dataset Preprocessing & Labelling Pipeline
=======================================================================
1. Loads raw downloaded datasets (OSHA Severe Injury Enriched, CSB Investigations,
   FireLifeSafety Investigations) from training_data/raw/.
2. Preserves original narratives and source_ids for traceability.
3. Normalizes text, drops missing/empty descriptions, and deduplicates.
4. Maps records to the 13 standardized hazard categories.
5. Generates structured risk labels using the documented centralized
   risk assessment methodology (assess_safety_report_hybrid), never assuming
   raw OSHA records already contain risk scores.
Outputs:
- training_data/processed/cleaned_real_safety_dataset.csv
- training_data/processed/labelled_real_safety_training.csv
"""

import os
import re
import sys
from typing import Dict, Any, List
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.app.services.risk_assessment_service import assess_safety_report_hybrid

RAW_DIR = os.path.join(ROOT_DIR, "training_data", "raw")
PROCESSED_DIR = os.path.join(ROOT_DIR, "training_data", "processed")

STANDARD_CATEGORIES = [
    "Fire",
    "Explosion",
    "Gas leakage",
    "Chemical leakage",
    "Electrical hazards",
    "Pressure hazards",
    "Equipment failure",
    "Mechanical hazards",
    "Structural instability",
    "Confined-space hazards",
    "Unsafe acts",
    "Unsafe conditions",
    "Near misses",
]


def normalize_text(text: str) -> str:
    s = str(text or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\s.,;:/%-]", "", s)
    return s.strip()


def map_hazard_category(text: str, event_title: str = "", source_title: str = "") -> str:
    comb = f"{text} {event_title} {source_title}".lower()
    if re.search(r"\b(explos\w*|blast|detonat\w*|rupture.*tank|bleve)\b", comb):
        return "Explosion"
    if re.search(r"\b(fire|flame\w*|burn\w*|ignit\w*|flash fire|smoke|smolder\w*)\b", comb):
        return "Fire"
    if re.search(r"\b(gas leak\w*|lpg|propane|methane|h2s|natural gas|gas odor|gas smell|vapou?r)\b", comb):
        return "Gas leakage"
    if re.search(r"\b(chemical|acid|caustic|solvent|corrosive|toxic|ammonia|chlorine|fumes)\b", comb):
        return "Chemical leakage"
    if re.search(r"\b(electric\w*|arc flash|voltage|11kv|415v|switchgear|wiring|cable|shock|electrocution)\b", comb):
        return "Electrical hazards"
    if re.search(r"\b(high[- ]pressure|pressurized|steam|hydraulic|pneumatic|valve|boiler|pressure vessel)\b", comb):
        return "Pressure hazards"
    if re.search(r"\b(confined space|manhole|tank entry|vessel entry|pit|trench|excavation|asphyxiat\w*)\b", comb):
        return "Confined-space hazards"
    if re.search(r"\b(collapse|structural|scaffold|roof|grating|wall|floor hole|unbarricaded|unstable)\b", comb):
        return "Structural instability"
    if re.search(r"\b(malfunction|overheat\w*|vibration|equipment failure|brake failure|broke|snapped|failed)\b", comb):
        return "Equipment failure"
    if re.search(r"\b(caught in|pinch|nip point|crushed|amputat\w*|saw|press|lathe|conveyor|auger|roller|machine|forklift|crane|struck by)\b", comb):
        return "Mechanical hazards"
    if re.search(r"\b(near miss|almost|narrowly)\b", comb):
        return "Near misses"
    if re.search(r"\b(bypass\w*|without harness|without ppe|no loto|not locked out|ignored)\b", comb):
        return "Unsafe acts"
    return "Unsafe conditions"


def preprocess_and_label():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    records: List[Dict[str, Any]] = []

    # 1. OSHA Severe Injury Enriched
    osha_path = os.path.join(RAW_DIR, "osha_enriched", "osha_enriched_raw.csv")
    if os.path.exists(osha_path):
        df_osha = pd.read_csv(osha_path)
        for _, row in df_osha.iterrows():
            raw_desc = str(row.get("final_narrative", "") or "").strip()
            if len(raw_desc) < 15 or raw_desc.lower() == "nan":
                continue
            src_id = f"OSHA-{row.get('incident_id', row.get('source_incident_id', ''))}"
            cat = map_hazard_category(
                raw_desc,
                str(row.get("event_title", "") or ""),
                str(row.get("source_title", "") or ""),
            )
            records.append({
                "source_id": src_id,
                "source_name": "OSHA_SEVERE_INJURY_ENRICHED",
                "industry_sector": str(row.get("naics_sector_name", "General Industry") or "General Industry"),
                "incident_description": raw_desc,
                "normalized_text": normalize_text(raw_desc),
                "hazard_category": cat,
                "observed_hospitalization": int(bool(row.get("has_hospitalization", False))),
                "observed_amputation": int(bool(row.get("has_amputation", False))),
            })

    # 2. CSB Investigations
    csb_path = os.path.join(RAW_DIR, "csb", "csb_investigations.csv")
    if os.path.exists(csb_path):
        df_csb = pd.read_csv(csb_path)
        for _, row in df_csb.iterrows():
            raw_desc = str(row.get("narrative", "") or row.get("title", "")).strip()
            if len(raw_desc) < 15:
                continue
            records.append({
                "source_id": str(row.get("source_id", "")),
                "source_name": "CSB_INVESTIGATIONS",
                "industry_sector": "Chemical & Process Manufacturing",
                "incident_description": raw_desc,
                "normalized_text": normalize_text(raw_desc),
                "hazard_category": map_hazard_category(raw_desc),
                "observed_hospitalization": 1,
                "observed_amputation": 0,
            })

    # 3. FireLifeSafety Investigations
    fls_path = os.path.join(RAW_DIR, "firelifeandsafety", "firelifeandsafety_reports.csv")
    if os.path.exists(fls_path):
        df_fls = pd.read_csv(fls_path)
        for _, row in df_fls.iterrows():
            raw_desc = str(row.get("narrative", "") or "").strip()
            if len(raw_desc) < 20:
                continue
            records.append({
                "source_id": str(row.get("source_id", "")),
                "source_name": "FIRELIFEANDSAFETY_REPORTS",
                "industry_sector": "Industrial Fire & Explosion",
                "incident_description": raw_desc,
                "normalized_text": normalize_text(raw_desc),
                "hazard_category": map_hazard_category(raw_desc),
                "observed_hospitalization": 0,
                "observed_amputation": 0,
            })

    df_clean = pd.DataFrame(records)
    before_dedup = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["normalized_text"]).reset_index(drop=True)
    after_dedup = len(df_clean)

    cleaned_path = os.path.join(PROCESSED_DIR, "cleaned_real_safety_dataset.csv")
    df_clean.to_csv(cleaned_path, index=False, encoding="utf-8")

    # Step 4: Generate structured risk labels using documented centralized methodology
    labelled_rows: List[Dict[str, Any]] = []
    for _, row in df_clean.iterrows():
        desc = row["incident_description"]
        res = assess_safety_report_hybrid(desc)
        # Note: OSHA severe injury records document actual severe outcomes;
        # we preserve both the documented potential-risk methodology output and observed injury flags.
        labelled_rows.append({
            "source_id": row["source_id"],
            "source_name": row["source_name"],
            "industry_sector": row["industry_sector"],
            "incident_description": desc,
            "hazard_category": row["hazard_category"],
            "severity": res["severity_level"],
            "likelihood": res["likelihood_level"],
            "worker_exposure": res["exposed_workers"],
            "control_failure": "; ".join(res["missing_or_failed_controls"]) if res["missing_or_failed_controls"] else "None explicitly stated",
            "escalation_indicators": "; ".join(res["escalation_indicators"]) if res["escalation_indicators"] else "None explicitly stated",
            "near_miss_classification": "NO" if (row["observed_hospitalization"] or row["observed_amputation"]) else "YES",
            "sif_precursor_classification": res["sif_potential"],
            "risk_score": res["risk_score"],
            "risk_category": res["risk_classification"],
            "label_methodology": "CENTRALIZED_HYBRID_RISK_ENGINE_V3_REVIEWED",
        })

    df_labelled = pd.DataFrame(labelled_rows)
    labelled_path = os.path.join(PROCESSED_DIR, "labelled_real_safety_training.csv")
    df_labelled.to_csv(labelled_path, index=False, encoding="utf-8")

    print(f"Preprocessed: {before_dedup} -> {after_dedup} unique records -> {cleaned_path}")
    print(f"Labelled training dataset: {len(df_labelled)} records -> {labelled_path}")
    print("\nHazard category distribution:")
    print(df_labelled["hazard_category"].value_counts().to_string())
    print("\nRisk category distribution:")
    print(df_labelled["risk_category"].value_counts().to_string())


if __name__ == "__main__":
    preprocess_and_label()
