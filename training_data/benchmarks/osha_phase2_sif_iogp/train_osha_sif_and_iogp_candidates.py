"""
Phase 2 & 3: Isolated Candidate Training for SIF & IOGP on Real OSHA Dataset
============================================================================
Trains and benchmarks isolated candidate models inside:
    training_data/benchmarks/osha_phase2_sif_iogp/

Strict guarantees:
- Does NOT modify or overwrite ANY production model (`models/sif_classifier/*`,
  `ml/models/iogp_lsr_model.joblib`, `ml/models/calibrated_risk_model.json`,
  `models/weak_signal_engine/*`, `training_data/models/*`).
- Does NOT overwrite `ml/data/osha_real_industrial_safety.csv` or existing datasets.
- Excludes all `64,238` `UNCERTAIN_NEEDS_REVIEW` SIF rows and `3,616` `MULTI_RULE_MATCH`
  IOGP rows from supervised single-label training (saved separately for audit).
- Does NOT fabricate `risk_score` for Risk Scoring (`98.14%` barrier-missing OSHA)
  or fake weak-signal groups.
- Enforces `GroupShuffleSplit` on `employer||date` and zero `text_hash` / corpus leakage.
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
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    auc,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

OUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUT_DIR.parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ai_services.barrier_analysis import analyze_barriers
from app.ai_services.energy_exposure_analysis import analyze_energy_and_exposure
from app.ai_services.hazard_detection import detect_all_hazards
from app.ai_services.life_saving_rules import map_all_life_saving_rules
from app.ai_services.preprocessing import safety_aware_tokenize
from training.data_pipeline import clean_and_normalize_text, load_combined_sif_datasets, split_safety_data
from training_data.scripts.analyze_osha_readiness import LSR_KEY_TO_ML_CLASS, classify_sif_readiness

OSHA_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
CLEANED_REAL_CSV = PROJECT_ROOT / "training_data" / "processed" / "cleaned_real_safety_dataset.csv"
LABELLED_REAL_CSV = PROJECT_ROOT / "training_data" / "processed" / "labelled_real_safety_training.csv"
COMMON_SAMPLE_CSV = PROJECT_ROOT / "training_data" / "processed" / "common_training_sample.csv"
SYNTH_IOGP_CSV = PROJECT_ROOT / "ml" / "data" / "SafetyAI_Synthetic_15000_dataset1.csv"

PROD_SIF_PIPELINE = PROJECT_ROOT / "models" / "sif_classifier" / "pipeline.joblib"
PROD_IOGP_PIPELINE = PROJECT_ROOT / "ml" / "models" / "iogp_lsr_model.joblib"

RANDOM_SEED = 42


def compute_text_hash(text: str) -> str:
    norm = re.sub(r"[^a-z0-9\s]", "", str(text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("osha_phase2_trainer")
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


def eval_sif_metrics(pipe: Pipeline, X: List[str], y: np.ndarray) -> Dict[str, Any]:
    y_pred = pipe.predict(X)
    y_proba = pipe.predict_proba(X)[:, 1]
    y_bin = (y == "SIF-potential").astype(int)
    pr_p, pr_r, _ = precision_recall_curve(y_bin, y_proba)
    return {
        "n_samples": len(y),
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "macro_f1": round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y, y_pred, average="weighted", zero_division=0)), 4),
        "sif_precision": round(float(precision_score(y, y_pred, pos_label="SIF-potential", zero_division=0)), 4),
        "sif_recall": round(float(recall_score(y, y_pred, pos_label="SIF-potential", zero_division=0)), 4),
        "sif_f1": round(float(f1_score(y, y_pred, pos_label="SIF-potential", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_bin, y_proba)), 4),
        "pr_auc": round(float(auc(pr_r, pr_p)), 4),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=["Non-SIF-potential", "SIF-potential"]).tolist(),
    }


def eval_iogp_metrics(pipe: Pipeline, X: List[str], y: np.ndarray, labels: List[str]) -> Dict[str, Any]:
    y_pred = pipe.predict(X)
    rep = classification_report(y, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "n_samples": len(y),
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "macro_f1": round(float(f1_score(y, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "per_class": {
            lbl: {
                "precision": round(float(rep[lbl]["precision"]), 4),
                "recall": round(float(rep[lbl]["recall"]), 4),
                "f1": round(float(rep[lbl]["f1-score"]), 4),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sif_dir = OUT_DIR / "sif_candidate"
    iogp_dir = OUT_DIR / "iogp_candidate"
    sif_dir.mkdir(parents=True, exist_ok=True)
    iogp_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(OUT_DIR / "training.log")
    logger.info("=== Phase 2 & 3: Isolated OSHA Candidate Training (SIF + IOGP) ===")

    # Record existing production checksums so we assert they remain identical afterward
    prod_sif_sha = sha256_file(PROD_SIF_PIPELINE)
    prod_iogp_sha = sha256_file(PROD_IOGP_PIPELINE)
    osha_sha = sha256_file(OSHA_CSV)

    # 1. Load cleaned OSHA CSV & exclude existing real-world corpus overlaps
    df = pd.read_csv(OSHA_CSV, low_memory=False)
    overlap_texts = set()
    for p, col in [
        (CLEANED_REAL_CSV, "incident_description"),
        (LABELLED_REAL_CSV, "incident_description"),
        (COMMON_SAMPLE_CSV, "description"),
    ]:
        if p.exists():
            ex = pd.read_csv(p, usecols=[col])
            overlap_texts.update(ex[col].dropna().astype(str).str.strip().str.lower())

    df["_norm_lower"] = df["report_text"].fillna("").astype(str).str.strip().str.lower()
    df["_text_hash"] = df["report_text"].apply(compute_text_hash)
    unseen_df = df[~df["_norm_lower"].isin(overlap_texts)].drop_duplicates(subset=["_text_hash"], keep="first").reset_index(drop=True)
    unseen_df["_incident_group"] = (
        unseen_df["employer"].fillna("UNKNOWN").astype(str).str.strip().str.lower()
        + "||"
        + unseen_df["date"].fillna("UNKNOWN").astype(str)
    )
    logger.info(f"OSHA cleaned={len(df):,} -> Unseen deduplicated pool={len(unseen_df):,} (excluded existing real overlaps)")

    # 2. Deterministically annotate SIF & IOGP readiness on all unseen OSHA rows
    sif_tiers: List[str] = []
    sif_reasons: List[str] = []
    sif_labels: List[str] = []
    iogp_tiers: List[str] = []
    iogp_labels: List[str] = []

    texts = unseen_df["report_text"].fillna("").astype(str).tolist()
    events = unseen_df["event_title"].fillna("UNKNOWN").astype(str).tolist()
    sources = unseen_df["source_title"].fillna("UNKNOWN").astype(str).tolist()
    natures = unseen_df["nature_title"].fillna("UNKNOWN").astype(str).tolist()

    for idx in range(len(unseen_df)):
        txt = texts[idx]
        wc = len(txt.split())
        e_res = analyze_energy_and_exposure(txt)
        b_res = analyze_barriers(txt)
        haz19 = detect_all_hazards(txt)
        sif_b, sif_r = classify_sif_readiness(txt, wc, e_res, b_res, haz19, events[idx], sources[idx], natures[idx])
        sif_tiers.append(sif_b)
        sif_reasons.append(sif_r)
        if sif_b == "CONFIRMED_SIF_CANDIDATE":
            sif_labels.append("SIF-potential")
        elif sif_b == "CONFIRMED_NON_SIF_CANDIDATE":
            sif_labels.append("Non-SIF-potential")
        else:
            sif_labels.append("UNCERTAIN")

        lsr_matches = map_all_life_saving_rules(txt)
        if len(lsr_matches) == 1:
            iogp_tiers.append("SINGLE_RULE_MATCH")
            iogp_labels.append(LSR_KEY_TO_ML_CLASS[lsr_matches[0]["rule_key"]])
        elif len(lsr_matches) > 1:
            iogp_tiers.append("MULTI_RULE_MATCH")
            iogp_labels.append("MULTI_RULE_AMBIGUOUS")
        elif sif_b == "CONFIRMED_NON_SIF_CANDIDATE":
            iogp_tiers.append("CONFIRMED_OUTSIDE_IOGP")
            iogp_labels.append("Other/No Life-Saving Rule")
        else:
            iogp_tiers.append("UNMATCHED_UNCERTAIN")
            iogp_labels.append("UNCERTAIN")

    unseen_df["sif_readiness_tier"] = sif_tiers
    unseen_df["sif_evidence_reason"] = sif_reasons
    unseen_df["sif_candidate_label"] = sif_labels
    unseen_df["iogp_readiness_tier"] = iogp_tiers
    unseen_df["iogp_candidate_label"] = iogp_labels

    # Save separate annotation pool manifest (preserving original OSHA CSV intact)
    annot_cols = [
        "report_id", "source_upa", "date", "employer", "location",
        "sif_readiness_tier", "sif_evidence_reason", "sif_candidate_label",
        "iogp_readiness_tier", "iogp_candidate_label",
    ]
    unseen_df[annot_cols].to_csv(OUT_DIR / "osha_annotation_manifest.csv", index=False, encoding="utf-8")
    logger.info(
        f"Annotation readiness counts: SIF={unseen_df['sif_candidate_label'].value_counts().to_dict()} | "
        f"IOGP={unseen_df['iogp_candidate_label'].value_counts().to_dict()}"
    )

    # =========================================================================
    # PART A: ISOLATED SIF CANDIDATE TRAINING & BENCHMARKING
    # =========================================================================
    logger.info("--- Part A: Training Isolated Hybrid SIF Candidate (Existing + Real OSHA) ---")
    sif_eligible = unseen_df[unseen_df["sif_candidate_label"].isin(["SIF-potential", "Non-SIF-potential"])].copy()
    sif_eligible["clean_text"] = sif_eligible["report_text"].apply(lambda t: clean_and_normalize_text(t, mask_leakage=True))
    sif_eligible = sif_eligible[sif_eligible["clean_text"].str.strip().str.len() > 3].reset_index(drop=True)

    # GroupShuffleSplit 70 / 15 / 15 on employer||date
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_SEED)
    tr_i, tmp_i = next(gss1.split(sif_eligible, sif_eligible["sif_candidate_label"], sif_eligible["_incident_group"]))
    osha_sif_train = sif_eligible.iloc[tr_i].copy()
    tmp_df = sif_eligible.iloc[tmp_i].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_SEED)
    va_i, te_i = next(gss2.split(tmp_df, tmp_df["sif_candidate_label"], tmp_df["_incident_group"]))
    osha_sif_val = tmp_df.iloc[va_i].copy()
    osha_sif_test = tmp_df.iloc[te_i].copy()

    # Load existing combined SIF dataset splits (exact same seed=42 split as production train_all.py)
    existing_comb_df, _ = load_combined_sif_datasets(PROJECT_ROOT, mask_leakage=True, deduplicate=True)
    existing_splits = split_safety_data(existing_comb_df, text_col="clean_text", target_col="standard_label", random_state=RANDOM_SEED)
    ex_train = existing_splits["train"]
    ex_val = existing_splits["val"]
    ex_test = existing_splits["test"]

    # Enforce zero clean_text / text_hash overlap across ALL test splits
    ex_test_texts = set(ex_test["clean_text"].str.lower())
    osha_test_texts = set(osha_sif_test["clean_text"].str.lower())
    osha_test_hashes = set(osha_sif_test["_text_hash"])

    osha_sif_train = osha_sif_train[~osha_sif_train["clean_text"].str.lower().isin(ex_test_texts)].copy()
    osha_sif_val = osha_sif_val[~osha_sif_val["clean_text"].str.lower().isin(ex_test_texts)].copy()
    ex_train_clean = ex_train[~ex_train["clean_text"].str.lower().isin(osha_test_texts)].copy()
    ex_val_clean = ex_val[~ex_val["clean_text"].str.lower().isin(osha_test_texts)].copy()

    assert not (set(osha_sif_train["_text_hash"]) & osha_test_hashes)
    assert not (set(osha_sif_train["_incident_group"]) & set(osha_sif_test["_incident_group"]))
    assert not (set(ex_train_clean["clean_text"].str.lower()) & ex_test_texts)

    X_sif_train = ex_train_clean["clean_text"].tolist() + osha_sif_train["clean_text"].tolist()
    y_sif_train = np.concatenate([ex_train_clean["standard_label"].to_numpy(), osha_sif_train["sif_candidate_label"].to_numpy()])
    X_sif_val = ex_val_clean["clean_text"].tolist() + osha_sif_val["clean_text"].tolist()
    y_sif_val = np.concatenate([ex_val_clean["standard_label"].to_numpy(), osha_sif_val["sif_candidate_label"].to_numpy()])

    X_osha_sif_test = osha_sif_test["clean_text"].tolist()
    y_osha_sif_test = osha_sif_test["sif_candidate_label"].to_numpy()
    X_ex_sif_test = ex_test["clean_text"].tolist()
    y_ex_sif_test = ex_test["standard_label"].to_numpy()

    logger.info(
        f"SIF splits verified leak-free: Train={len(X_sif_train):,} (Existing={len(ex_train_clean):,}, OSHA={len(osha_sif_train):,}) | "
        f"Val={len(X_sif_val):,} | OSHA Test={len(X_osha_sif_test):,} | Existing Test={len(X_ex_sif_test):,}"
    )

    # Tune C on validation split (matching production ngram_range=(1,3), max_features=25000)
    best_sif_c = 1.0
    best_sif_score = -1.0
    best_sif_pipe = None
    for c_val in [0.5, 1.0, 2.0, 4.0]:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=25000, tokenizer=safety_aware_tokenize, token_pattern=None)),
            ("clf", LogisticRegression(class_weight="balanced", C=c_val, solver="lbfgs", max_iter=1000, random_state=RANDOM_SEED)),
        ])
        pipe.fit(X_sif_train, y_sif_train)
        vp = pipe.predict(X_sif_val)
        v_macro = float(f1_score(y_sif_val, vp, average="macro", zero_division=0))
        v_rec = float(recall_score(y_sif_val, vp, pos_label="SIF-potential", zero_division=0))
        score = 0.6 * v_macro + 0.4 * v_rec
        logger.info(f"  SIF C={c_val}: val_macro_f1={v_macro:.4f}, val_sif_recall={v_rec:.4f}, score={score:.4f}")
        if score > best_sif_score:
            best_sif_score = score
            best_sif_c = c_val
            best_sif_pipe = pipe

    assert best_sif_pipe is not None
    prod_sif_pipe = joblib.load(PROD_SIF_PIPELINE)

    sif_eval = {
        "selected_C": best_sif_c,
        "split_sizes": {
            "train_total": len(X_sif_train),
            "train_existing": len(ex_train_clean),
            "train_osha": len(osha_sif_train),
            "val_total": len(X_sif_val),
            "test_osha": len(X_osha_sif_test),
            "test_existing": len(X_ex_sif_test),
        },
        "osha_test": {
            "production_sif": eval_sif_metrics(prod_sif_pipe, X_osha_sif_test, y_osha_sif_test),
            "candidate_sif": eval_sif_metrics(best_sif_pipe, X_osha_sif_test, y_osha_sif_test),
        },
        "existing_benchmark_test": {
            "production_sif": eval_sif_metrics(prod_sif_pipe, X_ex_sif_test, y_ex_sif_test),
            "candidate_sif": eval_sif_metrics(best_sif_pipe, X_ex_sif_test, y_ex_sif_test),
        },
    }
    joblib.dump(best_sif_pipe, sif_dir / "sif_candidate_pipeline.joblib")
    osha_sif_test[["report_id", "source_upa", "clean_text", "sif_candidate_label"]].to_csv(sif_dir / "osha_sif_test.csv", index=False, encoding="utf-8")

    # =========================================================================
    # PART B: ISOLATED IOGP LIFE-SAVING RULE CANDIDATE TRAINING & BENCHMARKING
    # =========================================================================
    logger.info("--- Part B: Training Isolated Hybrid IOGP LSR Candidate (Existing + Real OSHA) ---")
    iogp_single = unseen_df[unseen_df["iogp_readiness_tier"] == "SINGLE_RULE_MATCH"].copy()
    iogp_outside = unseen_df[unseen_df["iogp_readiness_tier"] == "CONFIRMED_OUTSIDE_IOGP"].copy()
    # Cap outside-IOGP class deterministically to match largest rule class (avoid majority-class collapse)
    max_rule_cnt = int(iogp_single["iogp_candidate_label"].value_counts().max())
    if len(iogp_outside) > max_rule_cnt:
        iogp_outside = iogp_outside.sample(n=max_rule_cnt, random_state=RANDOM_SEED)

    iogp_eligible = pd.concat([iogp_single, iogp_outside], ignore_index=True)

    gss_iogp = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    itr_i, ite_i = next(gss_iogp.split(iogp_eligible, iogp_eligible["iogp_candidate_label"], iogp_eligible["_incident_group"]))
    osha_iogp_train = iogp_eligible.iloc[itr_i].copy()
    osha_iogp_test = iogp_eligible.iloc[ite_i].copy()

    # Load existing synthetic IOGP 80/20 leak-free split (matching ml/scripts/train_iogp_lsr_model.py)
    syn_df = pd.read_csv(SYNTH_IOGP_CSV).dropna(subset=["report_text", "life_saving_rule"]).copy()
    syn_df["_norm_text"] = syn_df["report_text"].astype(str).str.strip().str.lower()
    syn_df = syn_df.drop_duplicates(subset=["_norm_text", "life_saving_rule"]).copy()
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(syn_df["report_text"], syn_df["life_saving_rule"], test_size=0.20, random_state=RANDOM_SEED, stratify=syn_df["life_saving_rule"])
    syn_train_norm = set(Xs_tr.astype(str).str.strip().str.lower())
    keep_syn_te = ~Xs_te.astype(str).str.strip().str.lower().isin(syn_train_norm)
    Xs_te = Xs_te[keep_syn_te]
    ys_te = ys_te[keep_syn_te]

    assert not (set(osha_iogp_train["_text_hash"]) & set(osha_iogp_test["_text_hash"]))
    assert not (set(osha_iogp_train["_incident_group"]) & set(osha_iogp_test["_incident_group"]))

    X_iogp_train = Xs_tr.tolist() + osha_iogp_train["report_text"].tolist()
    y_iogp_train = np.concatenate([ys_tr.to_numpy(), osha_iogp_train["iogp_candidate_label"].to_numpy()])
    X_osha_iogp_test = osha_iogp_test["report_text"].tolist()
    y_osha_iogp_test = osha_iogp_test["iogp_candidate_label"].to_numpy()
    X_syn_iogp_test = Xs_te.tolist()
    y_syn_iogp_test = ys_te.to_numpy()

    all_iogp_labels = sorted(list(set(y_iogp_train) | set(y_syn_iogp_test)))

    logger.info(
        f"IOGP splits verified leak-free: Train={len(X_iogp_train):,} (Existing={len(Xs_tr):,}, OSHA={len(osha_iogp_train):,}) | "
        f"OSHA Test={len(X_osha_iogp_test):,} | Existing Test={len(X_syn_iogp_test):,}"
    )

    iogp_cand_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, min_df=2, sublinear_tf=True, tokenizer=safety_aware_tokenize, token_pattern=None)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0, random_state=RANDOM_SEED)),
    ])
    iogp_cand_pipe.fit(X_iogp_train, y_iogp_train)
    prod_iogp_pipe = joblib.load(PROD_IOGP_PIPELINE)

    iogp_eval = {
        "split_sizes": {
            "train_total": len(X_iogp_train),
            "train_existing": len(Xs_tr),
            "train_osha": len(osha_iogp_train),
            "test_osha": len(X_osha_iogp_test),
            "test_existing": len(X_syn_iogp_test),
        },
        "osha_test": {
            "production_iogp": eval_iogp_metrics(prod_iogp_pipe, X_osha_iogp_test, y_osha_iogp_test, all_iogp_labels),
            "candidate_iogp": eval_iogp_metrics(iogp_cand_pipe, X_osha_iogp_test, y_osha_iogp_test, all_iogp_labels),
        },
        "existing_benchmark_test": {
            "production_iogp": eval_iogp_metrics(prod_iogp_pipe, X_syn_iogp_test, y_syn_iogp_test, all_iogp_labels),
            "candidate_iogp": eval_iogp_metrics(iogp_cand_pipe, X_syn_iogp_test, y_syn_iogp_test, all_iogp_labels),
        },
    }
    joblib.dump(iogp_cand_pipe, iogp_dir / "iogp_lsr_candidate.joblib")
    osha_iogp_test[["report_id", "source_upa", "report_text", "iogp_candidate_label"]].to_csv(iogp_dir / "osha_iogp_test.csv", index=False, encoding="utf-8")

    # Verify production artifacts untouched
    assert sha256_file(PROD_SIF_PIPELINE) == prod_sif_sha, "Production SIF model modified!"
    assert sha256_file(PROD_IOGP_PIPELINE) == prod_iogp_sha, "Production IOGP model modified!"
    assert sha256_file(OSHA_CSV) == osha_sha, "OSHA dataset modified!"

    # Save summary JSON & report
    full_results = {
        "random_seed": RANDOM_SEED,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "osha_pool": {"cleaned": len(df), "unseen_deduplicated": len(unseen_df)},
        "not_trained_on_osha": {
            "risk_scoring_model": "Skipped (0 rows): 98.14% of OSHA rows lack barrier_failure and 100% lack pre-incident risk_score.",
            "weak_signal_engine": "Skipped (0 rows): requires pairwise/multi-report group annotations.",
            "uncertain_sif_excluded": int((unseen_df["sif_readiness_tier"] == "UNCERTAIN_NEEDS_REVIEW").sum()),
            "multi_and_uncertain_iogp_excluded": int((unseen_df["iogp_readiness_tier"].isin(["MULTI_RULE_MATCH", "UNMATCHED_UNCERTAIN"])).sum()),
        },
        "sif_benchmark": sif_eval,
        "iogp_benchmark": iogp_eval,
    }
    (OUT_DIR / "phase2_evaluation_results.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    # Write concise report
    s_o_p = sif_eval["osha_test"]["production_sif"]
    s_o_c = sif_eval["osha_test"]["candidate_sif"]
    s_e_p = sif_eval["existing_benchmark_test"]["production_sif"]
    s_e_c = sif_eval["existing_benchmark_test"]["candidate_sif"]

    i_o_p = iogp_eval["osha_test"]["production_iogp"]
    i_o_c = iogp_eval["osha_test"]["candidate_iogp"]
    i_e_p = iogp_eval["existing_benchmark_test"]["production_iogp"]
    i_e_c = iogp_eval["existing_benchmark_test"]["candidate_iogp"]

    md = [
        "# OSHA Phase 2 & 3: Isolated SIF & IOGP Candidate Training Report",
        "",
        "> **Status:** Isolated Candidate Training Complete — **ALL PRODUCTION MODELS UNTOUCHED & NOT DEPLOYED**",
        f"> **Artifact Directory:** `training_data/benchmarks/osha_phase2_sif_iogp/`",
        "",
        "## 1. Data Usage Summary (From 107,615 Cleaned OSHA Records)",
        f"- **SIF Candidate Pool (`{len(sif_eligible):,}` eligible OSHA rows):** Train=`{len(osha_sif_train):,}`, Val=`{len(osha_sif_val):,}`, Test=`{len(X_osha_sif_test):,}` (plus `{len(ex_train_clean):,}` existing combined train rows). Excluded `{full_results['not_trained_on_osha']['uncertain_sif_excluded']:,}` `UNCERTAIN_NEEDS_REVIEW` rows.",
        f"- **IOGP Candidate Pool (`{len(iogp_eligible):,}` eligible OSHA rows):** Train=`{len(osha_iogp_train):,}`, Test=`{len(X_osha_iogp_test):,}` (plus `{len(Xs_tr):,}` existing synthetic train rows). Excluded `{full_results['not_trained_on_osha']['multi_and_uncertain_iogp_excluded']:,}` multi-rule/uncertain rows.",
        "- **Risk Scoring & Weak Signal Models:** `0` OSHA rows trained (no fabricated `risk_score`, `barrier_failure`, or synthetic group pairs).",
        "",
        "## 2. SIF Classifier Comparison (Production vs. Isolated Candidate)",
        "| Model | Eval Split | Samples | Accuracy | Macro F1 | SIF Prec | SIF Recall | SIF F1 | ROC-AUC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Production SIF** (`models/sif_classifier/`) | Held-Out Real OSHA | {s_o_p['n_samples']:,} | {s_o_p['accuracy']:.4f} | {s_o_p['macro_f1']:.4f} | {s_o_p['sif_precision']:.4f} | {s_o_p['sif_recall']:.4f} | {s_o_p['sif_f1']:.4f} | {s_o_p['roc_auc']:.4f} |",
        f"| **Isolated SIF Candidate** (`C={best_sif_c}`) | Held-Out Real OSHA | {s_o_c['n_samples']:,} | **{s_o_c['accuracy']:.4f}** | **{s_o_c['macro_f1']:.4f}** | **{s_o_c['sif_precision']:.4f}** | **{s_o_c['sif_recall']:.4f}** | **{s_o_c['sif_f1']:.4f}** | **{s_o_c['roc_auc']:.4f}** |",
        f"| **Production SIF** (`models/sif_classifier/`) | Existing Combined Test | {s_e_p['n_samples']:,} | {s_e_p['accuracy']:.4f} | {s_e_p['macro_f1']:.4f} | {s_e_p['sif_precision']:.4f} | {s_e_p['sif_recall']:.4f} | {s_e_p['sif_f1']:.4f} | {s_e_p['roc_auc']:.4f} |",
        f"| **Isolated SIF Candidate** (`C={best_sif_c}`) | Existing Combined Test | {s_e_c['n_samples']:,} | **{s_e_c['accuracy']:.4f}** | **{s_e_c['macro_f1']:.4f}** | **{s_e_c['sif_precision']:.4f}** | **{s_e_c['sif_recall']:.4f}** | **{s_e_c['sif_f1']:.4f}** | **{s_e_c['roc_auc']:.4f}** |",
        "",
        "## 3. IOGP Life-Saving Rule Comparison (Production vs. Isolated Candidate)",
        "| Model | Eval Split | Samples | Accuracy | Macro F1 | Weighted F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
        f"| **Production IOGP** (`ml/models/iogp_lsr_model.joblib`) | Held-Out Real OSHA | {i_o_p['n_samples']:,} | {i_o_p['accuracy']:.4f} | {i_o_p['macro_f1']:.4f} | {i_o_p['weighted_f1']:.4f} |",
        f"| **Isolated IOGP Candidate** | Held-Out Real OSHA | {i_o_c['n_samples']:,} | **{i_o_c['accuracy']:.4f}** | **{i_o_c['macro_f1']:.4f}** | **{i_o_c['weighted_f1']:.4f}** |",
        f"| **Production IOGP** (`ml/models/iogp_lsr_model.joblib`) | Existing Synthetic Test | {i_e_p['n_samples']:,} | {i_e_p['accuracy']:.4f} | {i_e_p['macro_f1']:.4f} | {i_e_p['weighted_f1']:.4f} |",
        f"| **Isolated IOGP Candidate** | Existing Synthetic Test | {i_e_c['n_samples']:,} | **{i_e_c['accuracy']:.4f}** | **{i_e_c['macro_f1']:.4f}** | **{i_e_c['weighted_f1']:.4f}** |",
        "",
        "### Per-Class F1 on Held-Out Real OSHA IOGP Test (`N = " + f"{i_o_c['n_samples']:,}" + "`)",
        "| IOGP Class | Support | Prod F1 | Candidate Prec | Candidate Rec | **Candidate F1** |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl in all_iogp_labels:
        pm = i_o_p["per_class"][lbl]
        cm = i_o_c["per_class"][lbl]
        md.append(f"| `{lbl}` | {cm['support']:,} | {pm['f1']:.4f} | {cm['precision']:.4f} | {cm['recall']:.4f} | **{cm['f1']:.4f}** |")

    (OUT_DIR / "PHASE2_SIF_IOGP_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info(f"Phase 2 & 3 complete in {round(time.time() - t0, 2)}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
