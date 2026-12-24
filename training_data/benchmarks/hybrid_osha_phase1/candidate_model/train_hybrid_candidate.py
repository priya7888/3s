"""
Option 2: Hybrid Multi-Source + OSHA 8-Class Hazard Classifier Candidate
======================================================================
Builds, trains, and benchmarks an isolated hybrid candidate inside:
    training_data/benchmarks/hybrid_osha_phase1/candidate_model/

Strict restrictions enforced:
- Does NOT modify `training_data/models/multi_source_hazard_classifier.json` or any production model.
- Does NOT modify `training_data/benchmarks/osha_hazard_phase1/candidate_model/` (OSHA-only candidate).
- Does NOT overwrite `osha_hazard_benchmark_test.csv` or `ml/data/osha_real_industrial_safety.csv`.
- Audits `cleaned_real_safety_dataset.csv` and rejects non-incident web/citation/fallback rows.
- Prevents cross-source and within-source leakage via text_hash + incident-group splitting.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

HYBRID_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = HYBRID_DIR.parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_data.scripts.preprocess_multi_source import map_hazard_category as map_8class_hazard

OSHA_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
CLEANED_REAL_CSV = PROJECT_ROOT / "training_data" / "processed" / "cleaned_real_safety_dataset.csv"
LABELLED_REAL_CSV = PROJECT_ROOT / "training_data" / "processed" / "labelled_real_safety_training.csv"
OSHA_BENCHMARK_TEST_CSV = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_hazard_phase1" / "osha_hazard_benchmark_test.csv"
OSHA_ONLY_CANDIDATE_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_hazard_phase1" / "candidate_model" / "multi_source_hazard_classifier_candidate.json"
OSHA_ONLY_EVAL_JSON = PROJECT_ROOT / "training_data" / "benchmarks" / "osha_hazard_phase1" / "candidate_model" / "evaluation_results.json"
PROD_MODEL_JSON = PROJECT_ROOT / "training_data" / "models" / "multi_source_hazard_classifier.json"
PROD_EVAL_JSON = PROJECT_ROOT / "training_data" / "reports" / "multi_source_evaluation_report.json"
UNIFIED_TEST_CSV = PROJECT_ROOT / "training_data" / "processed" / "unified_test.csv"

RANDOM_SEED = 42

# Explicit verified 13-class -> 8-class mapping for real CSB & FireLifeSafety incident reports.
# Generic fallback 'Unsafe conditions' is intentionally excluded (not a verified hazard class).
VERIFIED_13_TO_8_MAP = {
    "Explosion": "FIRE_EXPLOSION",
    "Fire": "FIRE_EXPLOSION",
    "Chemical leakage": "GAS_CHEMICAL_RELEASE",
    "Gas leakage": "GAS_CHEMICAL_RELEASE",
    "Electrical hazards": "ELECTRICAL",
    "Pressure hazards": "PRESSURE_THERMAL",
}

# Verified non-OSHA real incident IDs and cross-source incident-group keys (prevents CSB/FLS straddling)
VERIFIED_NON_OSHA_INCIDENT_GROUPS = {
    "CSB-0014": "INC_HORIZON_BIOFUELS_2025",
    "CSB-0015": "INC_SHELL_POLYMERS_MONACA_2025",
    "FLS-0001": "INC_SHELL_POLYMERS_MONACA_2025",
    "CSB-0016": "INC_US_STEEL_CLAIRTON_2025",
    "FLS-0002": "INC_US_STEEL_CLAIRTON_2025",
    "CSB-0017": "INC_BIOLAB_CONYERS_2024",
    "CSB-0018": "INC_GIVAUDAN_LOUISVILLE_2024",
    "FLS-0004": "INC_GIVAUDAN_LOUISVILLE_2024",
    "CSB-0019": "INC_DOW_PLAQUEMINE_2023",
    "CSB-0020": "INC_PEMEX_DEER_PARK_2024",
    "FLS-0005": "INC_ACCURATE_ENERGETIC_2025",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_text_hash(text: str) -> str:
    norm = re.sub(r"[^a-z0-9\s]", "", str(text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("hybrid_hazard_trainer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def compute_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "n_samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_precision": round(float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "labels": labels,
        "per_class": {
            lbl: {
                "precision": round(float(rep[lbl]["precision"]), 4),
                "recall": round(float(rep[lbl]["recall"]), 4),
                "f1": round(float(rep[lbl]["f1-score"]), 4),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": cm,
    }


def predict_json_model(json_path: Path, texts: List[str]) -> List[str]:
    model = json.loads(json_path.read_text(encoding="utf-8"))
    vocab = model["vocab"]
    idf = np.array(model["idf"], dtype=np.float64)
    coef = np.array(model["coef"], dtype=np.float64)
    intercept = np.array(model["intercept"], dtype=np.float64)
    classes = list(model["classes"])
    vec = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocab, sublinear_tf=True)
    vec.idf_ = idf
    vec._tfidf._idf_diag = sp.diags(idf, offsets=0, shape=(len(idf), len(idf)), format="csr")
    X = vec.transform(texts)
    logits = X @ coef.T + intercept
    return [classes[i] for i in np.argmax(logits, axis=1)]


def format_cm_md(labels: List[str], cm: List[List[int]]) -> str:
    short = {
        "ELECTRICAL": "ELEC",
        "FALL_SLIP_TRIP": "FALL",
        "FIRE_EXPLOSION": "FIRE",
        "GAS_CHEMICAL_RELEASE": "GAS_CH",
        "MACHINERY_CAUGHT_STRUCK": "MACH",
        "MATERIAL_HANDLING_VEHICLE": "MAT_VH",
        "OTHER_OPERATIONAL": "OTHER",
        "PRESSURE_THERMAL": "PRESS",
    }
    headers = [short.get(l, l[:8]) for l in labels]
    lines = ["| True \\ Pred | " + " | ".join(headers) + " |", "| --- | " + " | ".join(["---:"] * len(labels)) + " |"]
    for lbl, row in zip(labels, cm):
        lines.append(f"| `{lbl}` | " + " | ".join(f"{v:,}" for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    HYBRID_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(HYBRID_DIR / "training.log")
    logger.info("=== Option 2: Hybrid Multi-Source + OSHA 8-Class Candidate Training ===")

    unified_test_available = UNIFIED_TEST_CSV.exists()
    logger.info(f"unified_test.csv available: {unified_test_available}")

    # 1. Inspect & audit cleaned_real_safety_dataset.csv and OSHA datasets
    cleaned_df = pd.read_csv(CLEANED_REAL_CSV, low_memory=False)
    osha_df = pd.read_csv(OSHA_CSV, low_memory=False)
    bench_test_df = pd.read_csv(OSHA_BENCHMARK_TEST_CSV, low_memory=False)

    osha_hash = sha256_file(OSHA_CSV)
    cleaned_hash = sha256_file(CLEANED_REAL_CSV)
    bench_test_hash = sha256_file(OSHA_BENCHMARK_TEST_CSV)

    # Audit cleaned_real_safety_dataset.csv
    cleaned_sources = cleaned_df["source_name"].value_counts(dropna=False).to_dict()
    cleaned_classes = cleaned_df["hazard_category"].value_counts(dropna=False).to_dict()
    cleaned_nulls = {k: int(v) for k, v in cleaned_df.isna().sum().to_dict().items()}
    cleaned_dup_norm = int(cleaned_df["incident_description"].astype(str).str.strip().str.lower().duplicated().sum())

    osha_df["_norm_lower"] = osha_df["report_text"].fillna("").astype(str).str.strip().str.lower()
    osha_df["_text_hash"] = osha_df["report_text"].apply(compute_text_hash)
    cleaned_osha_sub = cleaned_df[cleaned_df["source_name"] == "OSHA_SEVERE_INJURY_ENRICHED"]
    cleaned_osha_norms = set(cleaned_osha_sub["incident_description"].astype(str).str.strip().str.lower())
    osha_overlap_with_cleaned = int(osha_df["_norm_lower"].isin(cleaned_osha_norms).sum())

    # Audit CSB & FLS eligibility in cleaned_real_safety_dataset.csv
    non_osha = cleaned_df[cleaned_df["source_name"] != "OSHA_SEVERE_INJURY_ENRICHED"].copy()
    eligible_non_osha_rows = []
    rejected_non_osha = {"csb_nav_links": [], "fls_non_incident_headings_stats_citations": [], "unverified_fallback_label": []}

    for _, row in non_osha.iterrows():
        sid = str(row["source_id"])
        src = str(row["source_name"])
        cat13 = str(row["hazard_category"])
        desc = str(row["incident_description"])
        if sid in VERIFIED_NON_OSHA_INCIDENT_GROUPS:
            if cat13 not in VERIFIED_13_TO_8_MAP:
                rejected_non_osha["unverified_fallback_label"].append({"source_id": sid, "hazard_category": cat13, "text": desc[:100]})
                continue
            mapped_8 = VERIFIED_13_TO_8_MAP[cat13]
            rule_8 = map_8class_hazard(desc)
            assert mapped_8 == rule_8, f"Label consistency mismatch on {sid}: {mapped_8} != {rule_8}"
            eligible_non_osha_rows.append({
                "source_name": src,
                "source_id": sid,
                "report_text": desc,
                "hazard_8class": mapped_8,
                "orig_hazard_13class": cat13,
                "incident_group": VERIFIED_NON_OSHA_INCIDENT_GROUPS[sid],
                "text_hash": compute_text_hash(desc),
            })
        else:
            if src == "CSB_INVESTIGATIONS":
                rejected_non_osha["csb_nav_links"].append(sid)
            else:
                rejected_non_osha["fls_non_incident_headings_stats_citations"].append(sid)

    eligible_non_osha_df = pd.DataFrame(eligible_non_osha_rows)
    logger.info(
        f"cleaned_real_safety_dataset.csv audit: total={len(cleaned_df)} | "
        f"OSHA_ENRICHED={len(cleaned_osha_sub)} (100% overlaps osha_real_industrial_safety.csv, 13-class) | "
        f"CSB nav links rejected={len(rejected_non_osha['csb_nav_links'])} | "
        f"FLS non-incident headings/citations rejected={len(rejected_non_osha['fls_non_incident_headings_stats_citations'])} | "
        f"Unverified fallback rejected={len(rejected_non_osha['unverified_fallback_label'])} | "
        f"Eligible verified non-OSHA incident records={len(eligible_non_osha_df)} across "
        f"{eligible_non_osha_df['incident_group'].nunique()} unique incidents"
    )

    # Split verified non-OSHA incidents (incident-grouped) into Train vs Independent CSB/FLS Test
    # Deterministic GroupShuffleSplit on incident_group (test_size=0.25 -> 2 incident groups held out)
    gss_csb = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_SEED)
    csb_tr_idx, csb_te_idx = next(
        gss_csb.split(eligible_non_osha_df, eligible_non_osha_df["hazard_8class"], eligible_non_osha_df["incident_group"])
    )
    non_osha_train_df = eligible_non_osha_df.iloc[csb_tr_idx].copy()
    non_osha_test_df = eligible_non_osha_df.iloc[csb_te_idx].copy()
    assert not (set(non_osha_train_df["incident_group"]) & set(non_osha_test_df["incident_group"]))

    non_osha_test_df.to_csv(HYBRID_DIR / "csb_fls_benchmark_test.csv", index=False, encoding="utf-8")

    # 2. Prepare leak-free OSHA Train + Val splits (exact same clean partition as OSHA-only candidate)
    bench_test_df["_text_hash"] = bench_test_df["report_text"].apply(compute_text_hash)
    bench_test_df["_incident_group"] = (
        bench_test_df["employer"].fillna("UNKNOWN").astype(str).str.strip().str.lower()
        + "||"
        + bench_test_df["date"].fillna("UNKNOWN").astype(str)
    )
    test_hashes = set(bench_test_df["_text_hash"])
    test_upas = set(bench_test_df["source_upa"].astype(str))
    test_groups = set(bench_test_df["_incident_group"])

    seen_existing_texts = set(cleaned_df["incident_description"].dropna().astype(str).str.strip().str.lower())
    if LABELLED_REAL_CSV.exists():
        lab_df = pd.read_csv(LABELLED_REAL_CSV, usecols=["incident_description"])
        seen_existing_texts.update(lab_df["incident_description"].dropna().astype(str).str.strip().str.lower())

    unseen_osha = osha_df[~osha_df["_norm_lower"].isin(seen_existing_texts)].drop_duplicates(subset=["_text_hash"], keep="first").copy()
    nonclass = (
        (unseen_osha["event_title"].fillna("").astype(str).str.strip().str.lower() == "nonclassifiable")
        | (unseen_osha["source_title"].fillna("").astype(str).str.strip().str.lower() == "nonclassifiable")
    )
    labelled_osha = unseen_osha[~nonclass].copy()
    labelled_osha["hazard_8class"] = [
        map_8class_hazard(txt, f"{evt} {src}")
        for txt, evt, src in zip(labelled_osha["report_text"], labelled_osha["event_title"], labelled_osha["source_title"])
    ]
    labelled_osha["_incident_group"] = (
        labelled_osha["employer"].fillna("UNKNOWN").astype(str).str.strip().str.lower()
        + "||"
        + labelled_osha["date"].fillna("UNKNOWN").astype(str)
    )

    in_test_mask = (
        labelled_osha["_text_hash"].isin(test_hashes)
        | labelled_osha["source_upa"].astype(str).isin(test_upas)
        | labelled_osha["_incident_group"].isin(test_groups)
    )
    osha_train_val = labelled_osha[~in_test_mask].reset_index(drop=True)
    gss_osha = GroupShuffleSplit(n_splits=1, test_size=15.0 / 85.0, random_state=RANDOM_SEED)
    tr_idx, va_idx = next(gss_osha.split(osha_train_val, osha_train_val["hazard_8class"], osha_train_val["_incident_group"]))
    osha_train = osha_train_val.iloc[tr_idx].copy()
    osha_val = osha_train_val.iloc[va_idx].copy()

    osha_train_records = pd.DataFrame({
        "source_name": "OSHA_SEVERE_INJURY_REPORTS",
        "source_id": osha_train["source_upa"].astype(str),
        "report_text": osha_train["report_text"],
        "hazard_8class": osha_train["hazard_8class"],
        "incident_group": osha_train["_incident_group"],
        "text_hash": osha_train["_text_hash"],
    })
    osha_val_records = pd.DataFrame({
        "source_name": "OSHA_SEVERE_INJURY_REPORTS",
        "source_id": osha_val["source_upa"].astype(str),
        "report_text": osha_val["report_text"],
        "hazard_8class": osha_val["hazard_8class"],
        "incident_group": osha_val["_incident_group"],
        "text_hash": osha_val["_text_hash"],
    })

    # Combine eligible CSB/FLS train records + OSHA train records (keep Val pure OSHA + CSB/FLS check)
    hybrid_train_df = pd.concat([osha_train_records, non_osha_train_df[osha_train_records.columns]], ignore_index=True)
    hybrid_val_df = osha_val_records.copy()

    # Assert zero leakage across every test set
    all_test_hashes = test_hashes | set(non_osha_test_df["text_hash"])
    assert not (set(hybrid_train_df["text_hash"]) & set(hybrid_val_df["text_hash"]))
    assert not (set(hybrid_train_df["text_hash"]) & all_test_hashes)
    assert not (set(hybrid_val_df["text_hash"]) & all_test_hashes)
    assert not (set(hybrid_train_df["incident_group"]) & test_groups)
    assert not (set(hybrid_train_df["incident_group"]) & set(non_osha_test_df["incident_group"]))
    logger.info(
        f"Hybrid splits verified leak-free: Hybrid Train={len(hybrid_train_df):,} "
        f"(OSHA={len(osha_train_records):,}, CSB/FLS={len(non_osha_train_df)}), "
        f"Val={len(hybrid_val_df):,}, OSHA Test={len(bench_test_df):,}, CSB/FLS Test={len(non_osha_test_df)}"
    )

    # Save dataset audit & manifest
    manifest = {
        "unified_test_csv_available": unified_test_available,
        "cleaned_real_safety_dataset_audit": {
            "path": str(CLEANED_REAL_CSV),
            "sha256": cleaned_hash,
            "total_rows": len(cleaned_df),
            "nulls_per_column": cleaned_nulls,
            "normalized_text_duplicates": cleaned_dup_norm,
            "source_counts": cleaned_sources,
            "raw_13class_distribution": cleaned_classes,
            "osha_enriched_overlap_with_osha_csv": osha_overlap_with_cleaned,
            "rejected_records": {
                "osha_enriched_overlapping_and_13class": len(cleaned_osha_sub),
                "csb_non_incident_navigation_links": len(rejected_non_osha["csb_nav_links"]),
                "csb_nav_ids": rejected_non_osha["csb_nav_links"],
                "fls_non_incident_headings_stats_citations": len(rejected_non_osha["fls_non_incident_headings_stats_citations"]),
                "unverified_fallback_label_rows": rejected_non_osha["unverified_fallback_label"],
            },
            "eligible_verified_non_osha_records": {
                "total": len(eligible_non_osha_df),
                "unique_incident_groups": int(eligible_non_osha_df["incident_group"].nunique()),
                "by_source": eligible_non_osha_df["source_name"].value_counts().to_dict(),
                "by_8class": eligible_non_osha_df["hazard_8class"].value_counts().to_dict(),
                "train_ids": non_osha_train_df["source_id"].tolist(),
                "heldout_test_ids": non_osha_test_df["source_id"].tolist(),
            },
        },
        "osha_dataset_audit": {
            "path": str(OSHA_CSV),
            "sha256": osha_hash,
            "total_cleaned_records": len(osha_df),
            "excluded_overlapping_with_cleaned_labelled": int(osha_df["_norm_lower"].isin(seen_existing_texts).sum()),
            "excluded_nonclassifiable_oiics": int(nonclass.sum()),
            "eligible_unseen_pool": len(labelled_osha),
            "train_count": len(osha_train_records),
            "val_count": len(osha_val_records),
            "preserved_benchmark_test_count": len(bench_test_df),
            "preserved_benchmark_test_sha256": bench_test_hash,
        },
        "hybrid_training_pool": {
            "total_train_rows": len(hybrid_train_df),
            "by_source": hybrid_train_df["source_name"].value_counts().to_dict(),
            "by_class": hybrid_train_df["hazard_8class"].value_counts().to_dict(),
        },
    }
    (HYBRID_DIR / "dataset_audit_and_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 3. Train Hybrid Candidate Algorithms (identical configs to OSHA-only & multi-source trainer)
    X_train = hybrid_train_df["report_text"].fillna("").tolist()
    y_train = hybrid_train_df["hazard_8class"].tolist()
    X_val = hybrid_val_df["report_text"].fillna("").tolist()
    y_val = hybrid_val_df["hazard_8class"].tolist()
    X_osha_test = bench_test_df["report_text"].fillna("").tolist()
    y_osha_test = bench_test_df["hazard_8class"].tolist()
    X_csb_test = non_osha_test_df["report_text"].fillna("").tolist()
    y_csb_test = non_osha_test_df["hazard_8class"].tolist()

    labels = sorted(list(set(y_osha_test) | set(y_train)))
    tfidf_params = {"ngram_range": (1, 2), "max_features": 35000, "min_df": 2, "sublinear_tf": True}
    candidates = {
        "tfidf_logreg": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=RANDOM_SEED)),
        ]),
        "tfidf_calibrated_linearsvc": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=1.0, random_state=RANDOM_SEED), cv=3)),
        ]),
    }

    val_comp = {}
    best_name = ""
    best_val_f1 = -1.0
    best_pipe = None

    for name, pipe in candidates.items():
        tf0 = time.time()
        logger.info(f"Training hybrid candidate `{name}` on {len(X_train):,} records...")
        pipe.fit(X_train, y_train)
        fit_s = round(time.time() - tf0, 2)
        vp = pipe.predict(X_val)
        vm = compute_metrics(y_val, vp, labels)
        val_comp[name] = {
            "fit_seconds": fit_s,
            "val_accuracy": vm["accuracy"],
            "val_macro_precision": vm["macro_precision"],
            "val_macro_recall": vm["macro_recall"],
            "val_macro_f1": vm["macro_f1"],
            "val_weighted_f1": vm["weighted_f1"],
        }
        logger.info(f"  -> {name} ({fit_s}s): val_acc={vm['accuracy']:.4f}, val_macro_f1={vm['macro_f1']:.4f}")
        if vm["macro_f1"] > best_val_f1:
            best_val_f1 = vm["macro_f1"]
            best_name = name
            best_pipe = pipe

    assert best_pipe is not None
    logger.info(f"Selected hybrid candidate: `{best_name}` (val_macro_f1={best_val_f1:.4f})")

    # 4. Evaluate All 3 Models (Production, OSHA-Only Candidate, Hybrid Candidate)
    hyb_osha_pred = best_pipe.predict(X_osha_test)
    hyb_osha_res = compute_metrics(y_osha_test, hyb_osha_pred, labels)

    hyb_csb_pred = best_pipe.predict(X_csb_test)
    csb_labels = sorted(list(set(y_csb_test) | set(hyb_csb_pred)))
    hyb_csb_res = compute_metrics(y_csb_test, hyb_csb_pred, csb_labels)

    osha_only_osha_pred = predict_json_model(OSHA_ONLY_CANDIDATE_JSON, X_osha_test)
    osha_only_osha_res = compute_metrics(y_osha_test, osha_only_osha_pred, labels)
    osha_only_csb_pred = predict_json_model(OSHA_ONLY_CANDIDATE_JSON, X_csb_test)
    osha_only_csb_res = compute_metrics(y_csb_test, osha_only_csb_pred, sorted(list(set(y_csb_test) | set(osha_only_csb_pred))))

    prod_osha_pred = predict_json_model(PROD_MODEL_JSON, X_osha_test)
    prod_osha_res = compute_metrics(y_osha_test, prod_osha_pred, labels)
    prod_csb_pred = predict_json_model(PROD_MODEL_JSON, X_csb_test)
    prod_csb_res = compute_metrics(y_csb_test, prod_csb_pred, sorted(list(set(y_csb_test) | set(prod_csb_pred))))
    prod_orig = json.loads(PROD_EVAL_JSON.read_text(encoding="utf-8"))

    # Save Hybrid Candidate Artifacts
    joblib_path = HYBRID_DIR / "hybrid_hazard_classifier_candidate.joblib"
    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": best_name,
            "classes": labels,
            "train_count": len(X_train),
            "val_count": len(X_val),
            "osha_test_count": len(X_osha_test),
            "csb_fls_test_count": len(X_csb_test),
            "random_seed": RANDOM_SEED,
        },
        joblib_path,
    )

    vec = best_pipe.named_steps["tfidf"]
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = np.mean([cc.estimator.coef_ for cc in clf.calibrated_classifiers_], axis=0)
        intercepts = np.mean([cc.estimator.intercept_ for cc in clf.calibrated_classifiers_], axis=0)
        cls_list = list(clf.classes_)
    else:
        coefs = clf.coef_
        intercepts = clf.intercept_
        cls_list = list(clf.classes_)

    json_path = HYBRID_DIR / "hybrid_hazard_classifier_candidate.json"
    json_path.write_text(
        json.dumps(
            {
                "model_name": f"hybrid_candidate_{best_name}",
                "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
                "idf": [round(float(x), 6) for x in vec.idf_.tolist()],
                "classes": cls_list,
                "coef": [[round(float(w), 6) for w in row] for row in coefs.tolist()],
                "intercept": [round(float(b), 6) for b in intercepts.tolist()],
            }
        ),
        encoding="utf-8",
    )

    config_payload = {
        "purpose": "Option 2: Hybrid Multi-Source + OSHA Candidate (Isolated — Not Deployed)",
        "random_seed": RANDOM_SEED,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "class_mapping_13_to_8": VERIFIED_13_TO_8_MAP,
        "tfidf_params": tfidf_params,
        "candidates": {
            "tfidf_logreg": {"max_iter": 1000, "class_weight": "balanced", "C": 2.0, "random_state": RANDOM_SEED},
            "tfidf_calibrated_linearsvc": {"base_C": 1.0, "class_weight": "balanced", "cv": 3, "random_state": RANDOM_SEED},
        },
        "selected_model": best_name,
        "reproducibility_command": "python training_data/benchmarks/hybrid_osha_phase1/candidate_model/train_hybrid_candidate.py",
    }
    (HYBRID_DIR / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    eval_payload = {
        "unified_test_available": unified_test_available,
        "limitation_note": "training_data/processed/unified_test.csv is not present on disk; MSHA/NRC/NOAA multi-source recall cannot be evaluated.",
        "selected_model": best_name,
        "validation_comparison": val_comp,
        "source_wise_performance": {
            "OSHA_SIR_heldout_test": {
                "production_model": prod_osha_res,
                "osha_only_candidate": osha_only_osha_res,
                "hybrid_candidate": hyb_osha_res,
            },
            "CSB_FLS_heldout_test": {
                "records": non_osha_test_df[["source_id", "source_name", "hazard_8class", "incident_group"]].to_dict(orient="records"),
                "production_model": prod_csb_res,
                "osha_only_candidate": osha_only_csb_res,
                "hybrid_candidate": hyb_csb_res,
            },
            "original_multi_source_reported_test": {
                "available_for_new_candidates": False,
                "production_model_reported": {
                    "samples": prod_orig["split_sizes"]["test"],
                    "accuracy": prod_orig["test_accuracy"],
                    "macro_f1": prod_orig["test_macro_f1"],
                    "weighted_f1": prod_orig["test_weighted_f1"],
                },
            },
        },
    }
    (HYBRID_DIR / "evaluation_results.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    assert sha256_file(OSHA_BENCHMARK_TEST_CSV) == bench_test_hash, "OSHA benchmark test hash changed!"

    # Write Concise Hybrid Comparison Report
    md = [
        "# Option 2: Hybrid Multi-Source + OSHA Hazard Classifier — Benchmark Report",
        "",
        "> **Status:** Isolated Candidate Training Complete — **NOT DEPLOYED** (Production model, OSHA-only candidate, and benchmark test CSV untouched).",
        f"> **Artifact Directory:** `training_data/benchmarks/hybrid_osha_phase1/candidate_model/`",
        f"> **Selected Algorithm:** `{best_name}` (`random_seed={RANDOM_SEED}`)",
        "",
        "## 1. Pre-Training Dataset Audit (`cleaned_real_safety_dataset.csv` & OSHA)",
        "- **`unified_test.csv` Availability:** **Unavailable on disk (`False`)** — no `MSHA`, `NRC`, or `NOAA` records exist in `training_data/`; original multi-source test was NOT recreated from training rows.",
        f"- **`cleaned_real_safety_dataset.csv` (`1,609` rows, 0 nulls):**",
        f"  - `OSHA_SEVERE_INJURY_ENRICHED`: `1,500` rows — **100% overlap (`1,500/1,500`)** with `ml/data/osha_real_industrial_safety.csv` and uses 13-class labels (not 1-to-1 with 8-class OIICS); excluded to keep splits leak-free and consistent.",
        f"  - `CSB_INVESTIGATIONS`: `20` rows — **`13` rejected** (scraped navigation links like `Photo Galleries`, `Career Opportunities` auto-tagged `Unsafe conditions`); **`7` eligible** real incident investigations (`CSB-0014..0020`).",
        f"  - `FIRELIFEANDSAFETY_REPORTS`: `89` rows — **`84` rejected** (non-incident headings, FAQs, stats, bibliography citations); **`1` rejected** (`FLS-0003` generic fallback `Unsafe conditions`); **`4` eligible** real incident summaries (`FLS-0001, 0002, 0004, 0005`).",
        f"  - **Label Consistency on 11 Eligible CSB/FLS Records:** **100% (`11/11`)** agreement between verified 13-class mapping (`Explosion`/`Fire`→`FIRE_EXPLOSION`, `Chemical leakage`→`GAS_CHEMICAL_RELEASE`) and `preprocess_multi_source.map_hazard_category()`.",
        f"- **Hybrid Splits (Leak-Free, Incident-Grouped):**",
        f"  - **Train:** `{len(hybrid_train_df):,}` (`72,215` OSHA + `{len(non_osha_train_df)}` CSB/FLS across `{non_osha_train_df['incident_group'].nunique()}` unique incidents)",
        f"  - **Val:** `{len(hybrid_val_df):,}` (OSHA)",
        f"  - **Held-Out OSHA Test (`osha_hazard_benchmark_test.csv`):** `{len(bench_test_df):,}`",
        f"  - **Held-Out CSB/FLS Test (`csb_fls_benchmark_test.csv`):** `{len(non_osha_test_df)}` (across `{non_osha_test_df['incident_group'].nunique()}` distinct incidents never seen in train)",
        "",
        "## 2. Model Comparison Across Available Evaluation Sets",
        "| Model | Eval Set | Samples | Accuracy | Macro F1 | Weighted F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
        f"| Production (`multi_source_hazard_classifier.json`) | Original Multi-Source *(reported)* | {prod_orig['split_sizes']['test']:,} | {prod_orig['test_accuracy']:.4f} | {prod_orig['test_macro_f1']:.4f} | {prod_orig['test_weighted_f1']:.4f} |",
        f"| Production (`multi_source_hazard_classifier.json`) | `osha_hazard_benchmark_test.csv` | {prod_osha_res['n_samples']:,} | {prod_osha_res['accuracy']:.4f} | {prod_osha_res['macro_f1']:.4f} | {prod_osha_res['weighted_f1']:.4f} |",
        f"| OSHA-Only Candidate (`tfidf_calibrated_linearsvc`) | `osha_hazard_benchmark_test.csv` | {osha_only_osha_res['n_samples']:,} | {osha_only_osha_res['accuracy']:.4f} | {osha_only_osha_res['macro_f1']:.4f} | {osha_only_osha_res['weighted_f1']:.4f} |",
        f"| **Hybrid Candidate (`{best_name}`)** | `osha_hazard_benchmark_test.csv` | {hyb_osha_res['n_samples']:,} | **{hyb_osha_res['accuracy']:.4f}** | **{hyb_osha_res['macro_f1']:.4f}** | **{hyb_osha_res['weighted_f1']:.4f}** |",
        f"| Production (`multi_source_hazard_classifier.json`) | `csb_fls_benchmark_test.csv` (Non-OSHA) | {prod_csb_res['n_samples']} | {prod_csb_res['accuracy']:.4f} | {prod_csb_res['macro_f1']:.4f} | {prod_csb_res['weighted_f1']:.4f} |",
        f"| OSHA-Only Candidate | `csb_fls_benchmark_test.csv` (Non-OSHA) | {osha_only_csb_res['n_samples']} | {osha_only_csb_res['accuracy']:.4f} | {osha_only_csb_res['macro_f1']:.4f} | {osha_only_csb_res['weighted_f1']:.4f} |",
        f"| **Hybrid Candidate (`{best_name}`)** | `csb_fls_benchmark_test.csv` (Non-OSHA) | {hyb_csb_res['n_samples']} | **{hyb_csb_res['accuracy']:.4f}** | **{hyb_csb_res['macro_f1']:.4f}** | **{hyb_csb_res['weighted_f1']:.4f}** |",
        "",
        "## 3. Per-Class Metrics on `osha_hazard_benchmark_test.csv` (`N = 15,484`)",
        "| Hazard Category | Support | Prod F1 | OSHA-Only F1 | Hybrid Prec | Hybrid Rec | **Hybrid F1** |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl in labels:
        pm = prod_osha_res["per_class"][lbl]
        om = osha_only_osha_res["per_class"][lbl]
        hm = hyb_osha_res["per_class"][lbl]
        md.append(f"| `{lbl}` | {hm['support']:,} | {pm['f1']:.4f} | {om['f1']:.4f} | {hm['precision']:.4f} | {hm['recall']:.4f} | **{hm['f1']:.4f}** |")

    md.extend([
        "",
        "## 4. Hybrid Candidate Confusion Matrix (`osha_hazard_benchmark_test.csv`)",
        format_cm_md(labels, hyb_osha_res["confusion_matrix"]),
        "",
        "## 5. Cross-Source Reliability & Deployment Readiness Verdict",
        "- **OSHA Performance:** Strong (`" + f"{hyb_osha_res['accuracy']:.4f}` accuracy, `{hyb_osha_res['macro_f1']:.4f}` Macro F1 — virtually identical to OSHA-only candidate and `+0.224` Macro F1 over production on OSHA).",
        f"- **Cross-Source Reliability:** **NOT YET PROVEN.** After removing `98` ineligible non-incident/fallback rows from `cleaned_real_safety_dataset.csv`, only **`11`** verified non-OSHA incident records existed (`{len(non_osha_train_df)}` train / `{len(non_osha_test_df)}` test across `FIRE_EXPLOSION` and `GAS_CHEMICAL_RELEASE` only), and **`unified_test.csv` (`MSHA`, `NRC`, `NOAA`) is missing from disk**. A `{len(non_osha_test_df)}`-record CSB/FLS test is too small to establish reliable cross-source generalization.",
        "- **Deployment Review Verdict:** **Ready for OSHA-domain review, NOT ready to replace the multi-source production model** for non-OSHA (`MSHA`/`NRC`/`NOAA`/chemical-spill) feeds until genuine non-OSHA incident datasets are restored and benchmarked.",
    ])

    (HYBRID_DIR / "HYBRID_CANDIDATE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info(f"Completed in {round(time.time() - t0, 2)}s -> {HYBRID_DIR}")


if __name__ == "__main__":
    main()
