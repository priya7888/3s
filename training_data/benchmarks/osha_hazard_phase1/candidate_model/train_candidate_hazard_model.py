"""
Phase 1 Candidate Model Training: Isolated 8-Class OSHA Hazard Classifier
=========================================================================
Trains and evaluates an isolated candidate 8-class hazard classifier strictly
inside `training_data/benchmarks/osha_hazard_phase1/candidate_model/`.

Strict guarantees:
- Preserves all production models, checkpoints, configs, and existing datasets.
- Does NOT overwrite `osha_hazard_benchmark_test.csv`.
- Uses identical `train_and_evaluate_multi_source.py` model families & selection
  criterion (validation Macro F1) on `report_text` ONLY (never OIICS labels as features).
- Asserts zero `text_hash`, zero `source_upa`, zero `(employer, date)` group
  leakage across train/val/test and zero overlap with existing training corpora.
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

CANDIDATE_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = CANDIDATE_DIR.parent
PROJECT_ROOT = CANDIDATE_DIR.parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_data.scripts.preprocess_multi_source import map_hazard_category as map_8class_hazard

OSHA_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
BENCHMARK_TEST_CSV = BENCHMARK_DIR / "osha_hazard_benchmark_test.csv"
EXISTING_CLEANED_CSV = PROJECT_ROOT / "training_data" / "processed" / "cleaned_real_safety_dataset.csv"
EXISTING_LABELLED_CSV = PROJECT_ROOT / "training_data" / "processed" / "labelled_real_safety_training.csv"
EXISTING_MULTI_MODEL_JSON = PROJECT_ROOT / "training_data" / "models" / "multi_source_hazard_classifier.json"
EXISTING_MULTI_EVAL_JSON = PROJECT_ROOT / "training_data" / "reports" / "multi_source_evaluation_report.json"

RANDOM_SEED = 42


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
    logger = logging.getLogger("candidate_hazard_trainer")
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


def predict_existing_json_model(json_path: Path, texts: List[str]) -> List[str]:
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
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(CANDIDATE_DIR / "training.log")
    logger.info("=== Phase 1 Candidate 8-Class Hazard Model Training (Isolated) ===")

    # 1. Load preserved benchmark test set & compute source hashes
    osha_hash = sha256_file(OSHA_CSV)
    bench_test_hash = sha256_file(BENCHMARK_TEST_CSV)
    logger.info(f"OSHA dataset: {OSHA_CSV} (sha256={osha_hash[:12]}...)")
    logger.info(f"Preserved benchmark test set: {BENCHMARK_TEST_CSV} (sha256={bench_test_hash[:12]}...)")

    test_df = pd.read_csv(BENCHMARK_TEST_CSV, low_memory=False)
    test_df["_text_hash"] = test_df["report_text"].apply(compute_text_hash)
    test_df["_norm_lower"] = test_df["report_text"].fillna("").astype(str).str.strip().str.lower()
    test_df["_incident_group"] = (
        test_df["employer"].fillna("UNKNOWN").astype(str).str.strip().str.lower()
        + "||"
        + test_df["date"].fillna("UNKNOWN").astype(str)
    )
    test_hashes = set(test_df["_text_hash"])
    test_upas = set(test_df["source_upa"].astype(str))
    test_groups = set(test_df["_incident_group"])

    # 2. Load cleaned OSHA store and apply identical filtering + leakage exclusions
    df = pd.read_csv(OSHA_CSV, low_memory=False)
    seen_existing_texts = set()
    for p in [EXISTING_CLEANED_CSV, EXISTING_LABELLED_CSV]:
        if p.exists():
            ex = pd.read_csv(p, usecols=["incident_description"])
            seen_existing_texts.update(ex["incident_description"].dropna().astype(str).str.strip().str.lower())

    df["_norm_lower"] = df["report_text"].fillna("").astype(str).str.strip().str.lower()
    df["_text_hash"] = df["report_text"].apply(compute_text_hash)

    unseen_df = df[~df["_norm_lower"].isin(seen_existing_texts)].drop_duplicates(subset=["_text_hash"], keep="first").copy()
    nonclass = (
        (unseen_df["event_title"].fillna("").astype(str).str.strip().str.lower() == "nonclassifiable")
        | (unseen_df["source_title"].fillna("").astype(str).str.strip().str.lower() == "nonclassifiable")
    )
    labelled_df = unseen_df[~nonclass].copy()
    labelled_df["hazard_8class"] = [
        map_8class_hazard(txt, f"{evt} {src}")
        for txt, evt, src in zip(labelled_df["report_text"], labelled_df["event_title"], labelled_df["source_title"])
    ]
    labelled_df["_incident_group"] = (
        labelled_df["employer"].fillna("UNKNOWN").astype(str).str.strip().str.lower()
        + "||"
        + labelled_df["date"].fillna("UNKNOWN").astype(str)
    )

    # Exclude ALL benchmark test rows (by text_hash, source_upa, OR incident_group)
    in_test_mask = (
        labelled_df["_text_hash"].isin(test_hashes)
        | labelled_df["source_upa"].astype(str).isin(test_upas)
        | labelled_df["_incident_group"].isin(test_groups)
    )
    train_val_pool = labelled_df[~in_test_mask].reset_index(drop=True)
    logger.info(
        f"Unseen labelled pool: {len(labelled_df):,} | Preserved test: {len(test_df):,} | "
        f"Train+Val pool (after excluding test & incident groups): {len(train_val_pool):,}"
    )

    # Split Train (70/85 ~ 82.35%) vs Val (15/85 ~ 17.65%) using GroupShuffleSplit on incident_group
    val_ratio = 15.0 / 85.0
    gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=RANDOM_SEED)
    tr_idx, va_idx = next(gss.split(train_val_pool, train_val_pool["hazard_8class"], train_val_pool["_incident_group"]))
    train_df = train_val_pool.iloc[tr_idx].copy()
    val_df = train_val_pool.iloc[va_idx].copy()

    # Strict leakage assertions
    assert not (set(train_df["_text_hash"]) & set(val_df["_text_hash"])), "Train/Val text_hash overlap!"
    assert not (set(train_df["_text_hash"]) & test_hashes), "Train/Test text_hash overlap!"
    assert not (set(val_df["_text_hash"]) & test_hashes), "Val/Test text_hash overlap!"
    assert not (set(train_df["_incident_group"]) & set(val_df["_incident_group"])), "Train/Val group overlap!"
    assert not (set(train_df["_incident_group"]) & test_groups), "Train/Test group overlap!"
    assert not (set(val_df["_incident_group"]) & test_groups), "Val/Test group overlap!"
    assert not (set(train_df["source_upa"].astype(str)) & test_upas), "Train/Test UPA overlap!"
    assert not (set(val_df["source_upa"].astype(str)) & test_upas), "Val/Test UPA overlap!"
    assert not (set(train_df["_norm_lower"]) & seen_existing_texts), "Train/Existing corpus overlap!"
    logger.info(f"Leakage assertions passed: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}")

    # Record class distribution & imbalance check
    train_dist = train_df["hazard_8class"].value_counts().to_dict()
    val_dist = val_df["hazard_8class"].value_counts().to_dict()
    test_dist = test_df["hazard_8class"].value_counts().to_dict()
    max_cls_cnt = max(train_dist.values())
    min_cls_cnt = min(train_dist.values())
    imbalance_ratio = round(max_cls_cnt / max(1, min_cls_cnt), 2)
    logger.info(f"Train class distribution: {train_dist} (imbalance max/min = {imbalance_ratio}:1)")

    X_train = train_df["report_text"].fillna("").tolist()
    y_train = train_df["hazard_8class"].tolist()
    X_val = val_df["report_text"].fillna("").tolist()
    y_val = val_df["hazard_8class"].tolist()
    X_test = test_df["report_text"].fillna("").tolist()
    y_test = test_df["hazard_8class"].tolist()

    labels = sorted(list(set(y_test) | set(y_train)))

    # 3. Train & compare candidate pipelines (identical model configs to train_and_evaluate_multi_source.py)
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

    val_comparison: Dict[str, Any] = {}
    test_comparison: Dict[str, Any] = {}
    best_name = ""
    best_val_macro_f1 = -1.0
    best_pipe = None

    for name, pipe in candidates.items():
        t_fit0 = time.time()
        logger.info(f"Fitting candidate `{name}` on {len(X_train):,} OSHA train narratives (report_text only)...")
        pipe.fit(X_train, y_train)
        fit_sec = round(time.time() - t_fit0, 2)

        val_pred = pipe.predict(X_val)
        val_m = compute_metrics(y_val, val_pred, labels)
        val_comparison[name] = {
            "fit_seconds": fit_sec,
            "val_accuracy": val_m["accuracy"],
            "val_macro_precision": val_m["macro_precision"],
            "val_macro_recall": val_m["macro_recall"],
            "val_macro_f1": val_m["macro_f1"],
            "val_weighted_f1": val_m["weighted_f1"],
        }
        logger.info(
            f"  -> {name} ({fit_sec}s): val_acc={val_m['accuracy']:.4f}, "
            f"val_macro_f1={val_m['macro_f1']:.4f}, val_weighted_f1={val_m['weighted_f1']:.4f}"
        )

        # Also record test metrics for transparency (selection remains strictly on validation Macro F1)
        t_pred = pipe.predict(X_test)
        test_comparison[name] = compute_metrics(y_test, t_pred, labels)

        if val_m["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_m["macro_f1"]
            best_name = name
            best_pipe = pipe

    assert best_pipe is not None
    logger.info(f"Selected candidate model by validation Macro F1: `{best_name}` (val_macro_f1={best_val_macro_f1:.4f})")

    # 4. Evaluate Selected Candidate & Existing Model identically on preserved osha_hazard_benchmark_test.csv
    cand_pred_8 = best_pipe.predict(X_test)
    cand_res_8 = compute_metrics(y_test, cand_pred_8, labels)

    test_7_mask = test_df["hazard_8class"] != "OTHER_OPERATIONAL"
    X_test_7 = test_df.loc[test_7_mask, "report_text"].fillna("").tolist()
    y_test_7 = test_df.loc[test_7_mask, "hazard_8class"].tolist()
    labels_7 = [c for c in labels if c != "OTHER_OPERATIONAL"]
    cand_pred_7 = best_pipe.predict(X_test_7)
    cand_res_7 = compute_metrics(y_test_7, cand_pred_7, labels)
    cand_res_7["macro_f1_over_7_true_classes"] = round(
        float(np.mean([cand_res_7["per_class"][c]["f1"] for c in labels_7])), 4
    )

    existing_pred_8 = predict_existing_json_model(EXISTING_MULTI_MODEL_JSON, X_test)
    existing_res_8 = compute_metrics(y_test, existing_pred_8, labels)
    existing_eval_orig = json.loads(EXISTING_MULTI_EVAL_JSON.read_text(encoding="utf-8"))

    # 5. Save Candidate Artifacts inside candidate_model/ ONLY
    joblib_path = CANDIDATE_DIR / "multi_source_hazard_classifier_candidate.joblib"
    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": best_name,
            "classes": labels,
            "train_count": len(X_train),
            "val_count": len(X_val),
            "test_count": len(X_test),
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

    json_path = CANDIDATE_DIR / "multi_source_hazard_classifier_candidate.json"
    json_path.write_text(
        json.dumps(
            {
                "model_name": f"candidate_osha_{best_name}",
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
        "purpose": "Isolated Phase 1 Candidate 8-Class Hazard Classifier (Not Deployed)",
        "random_seed": RANDOM_SEED,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "datasets": {
            "osha_source_csv": str(OSHA_CSV),
            "osha_source_sha256": osha_hash,
            "benchmark_test_csv": str(BENCHMARK_TEST_CSV),
            "benchmark_test_sha256": bench_test_hash,
            "excluded_existing_corpora": [str(EXISTING_CLEANED_CSV), str(EXISTING_LABELLED_CSV)],
        },
        "splits": {
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "group_key": "employer||date",
            "leakage_checks_passed": True,
        },
        "class_distribution": {
            "train": train_dist,
            "val": val_dist,
            "test": test_dist,
            "train_imbalance_ratio_max_to_min": imbalance_ratio,
        },
        "hyperparameters": {
            "tfidf": tfidf_params,
            "candidates": {
                "tfidf_logreg": {"max_iter": 1000, "class_weight": "balanced", "C": 2.0, "random_state": RANDOM_SEED},
                "tfidf_calibrated_linearsvc": {"base_C": 1.0, "class_weight": "balanced", "cv": 3, "random_state": RANDOM_SEED},
            },
            "selection_criterion": "validation_macro_f1",
            "selected_model": best_name,
        },
    }
    (CANDIDATE_DIR / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    eval_payload = {
        "selected_candidate_model": best_name,
        "validation_comparison": val_comparison,
        "candidate_test_comparison_by_algorithm": test_comparison,
        "candidate_on_osha_benchmark_test_8class": cand_res_8,
        "candidate_on_osha_benchmark_test_7class_clean": cand_res_7,
        "existing_model_on_osha_benchmark_test_8class": existing_res_8,
        "existing_model_reported_multi_source_test": {
            "split_sizes": existing_eval_orig["split_sizes"],
            "accuracy": existing_eval_orig["test_accuracy"],
            "macro_f1": existing_eval_orig["test_macro_f1"],
            "weighted_f1": existing_eval_orig["test_weighted_f1"],
            "per_class_metrics": existing_eval_orig["per_class_metrics"],
        },
        "artifacts": {
            "joblib": str(joblib_path),
            "json": str(json_path),
            "config": str(CANDIDATE_DIR / "config.json"),
            "training_log": str(CANDIDATE_DIR / "training.log"),
        },
    }
    (CANDIDATE_DIR / "evaluation_results.json").write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    # Verify benchmark test CSV was NOT modified
    assert sha256_file(BENCHMARK_TEST_CSV) == bench_test_hash, "Benchmark test CSV hash changed!"

    # 6. Write Candidate Comparison Report
    md = [
        "# Phase 1 Candidate 8-Class Hazard Model — Comparison Report",
        "",
        "> **Status:** Candidate Training Complete — **NOT DEPLOYED** (All production models and datasets untouched).",
        f"> **Candidate Directory:** `training_data/benchmarks/osha_hazard_phase1/candidate_model/`",
        f"> **Selected Algorithm:** `{best_name}` (chosen on validation Macro F1; `random_seed={RANDOM_SEED}`)",
        "",
        "## 1. Reproducibility, Splits & Class Imbalance Audit",
        f"- **Source OSHA Dataset:** `ml/data/osha_real_industrial_safety.csv` (`sha256: {osha_hash[:16]}...`)",
        f"- **Preserved Benchmark Test Set:** `osha_hazard_benchmark_test.csv` (`15,484` rows, `sha256: {bench_test_hash[:16]}...` verified unchanged)",
        f"- **Leak-Free Incident-Grouped Splits:** Train=`{len(train_df):,}`, Val=`{len(val_df):,}`, Test=`{len(test_df):,}` (grouped on `employer||date`, `0` `text_hash`/`UPA`/incident-group/existing-corpus leakage)",
        f"- **Class Imbalance (Train):** Max/Min ratio = **`{imbalance_ratio}:1`** (`FALL_SLIP_TRIP`: `{train_dist['FALL_SLIP_TRIP']:,}` vs `PRESSURE_THERMAL`: `{train_dist['PRESSURE_THERMAL']:,}`), mitigated via `class_weight='balanced'`.",
        "",
        "| Hazard Class | Train Count | Train % | Val Count | Test Count |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for lbl in labels:
        tc = train_dist.get(lbl, 0)
        vc = val_dist.get(lbl, 0)
        tec = test_dist.get(lbl, 0)
        md.append(f"| `{lbl}` | {tc:,} | {tc/len(train_df)*100:.2f}% | {vc:,} | {tec:,} |")

    md.extend([
        "",
        "## 2. Validation Model Selection (Unseen OSHA Val Split, `N = " + f"{len(val_df):,}" + "`)",
        "| Candidate Algorithm | Fit Time (s) | Val Accuracy | Val Macro Precision | Val Macro Recall | Val Macro F1 | Val Weighted F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cname, cm_res in val_comparison.items():
        mark = " *(Selected)*" if cname == best_name else ""
        md.append(
            f"| `{cname}`{mark} | {cm_res['fit_seconds']:.2f} | {cm_res['val_accuracy']:.4f} | "
            f"{cm_res['val_macro_precision']:.4f} | {cm_res['val_macro_recall']:.4f} | "
            f"**{cm_res['val_macro_f1']:.4f}** | {cm_res['val_weighted_f1']:.4f} |"
        )

    md.extend([
        "",
        "## 3. Side-by-Side Comparison: Existing Model vs. New OSHA Candidate",
        "| Model & Evaluation Condition | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Existing Multi-Source Model** *(Reported Original Multi-Source Test)* | {existing_eval_orig['split_sizes']['test']:,} | {existing_eval_orig['test_accuracy']:.4f} | — | — | {existing_eval_orig['test_macro_f1']:.4f} | {existing_eval_orig['test_weighted_f1']:.4f} |",
        f"| **Existing Multi-Source Model** → `osha_hazard_benchmark_test.csv` (8-Class) | {existing_res_8['n_samples']:,} | {existing_res_8['accuracy']:.4f} | {existing_res_8['macro_precision']:.4f} | {existing_res_8['macro_recall']:.4f} | {existing_res_8['macro_f1']:.4f} | {existing_res_8['weighted_f1']:.4f} |",
        f"| **New OSHA Candidate (`{best_name}`)** → `osha_hazard_benchmark_test.csv` (8-Class) | {cand_res_8['n_samples']:,} | **{cand_res_8['accuracy']:.4f}** | **{cand_res_8['macro_precision']:.4f}** | **{cand_res_8['macro_recall']:.4f}** | **{cand_res_8['macro_f1']:.4f}** | **{cand_res_8['weighted_f1']:.4f}** |",
        f"| **New OSHA Candidate (`{best_name}`)** → `osha_hazard_benchmark_test.csv` (7 Clear Classes) | {cand_res_7['n_samples']:,} | **{cand_res_7['accuracy']:.4f}** | — | — | **{cand_res_7['macro_f1_over_7_true_classes']:.4f}** *(7 true)* | **{cand_res_7['weighted_f1']:.4f}** |",
        "",
        f"- **Delta on Identical `osha_hazard_benchmark_test.csv` (8-Class):** Accuracy **`{cand_res_8['accuracy'] - existing_res_8['accuracy']:+.4f}`**, Macro F1 **`{cand_res_8['macro_f1'] - existing_res_8['macro_f1']:+.4f}`**, Weighted F1 **`{cand_res_8['weighted_f1'] - existing_res_8['weighted_f1']:+.4f}`**.",
        "",
        "## 4. Per-Class Performance Comparison on `osha_hazard_benchmark_test.csv` (`N = " + f"{len(test_df):,}" + "`)",
        "| Hazard Category | Support | Existing Precision | Existing Recall | Existing F1 | Candidate Precision | Candidate Recall | Candidate F1 | F1 Delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lbl in labels:
        em = existing_res_8["per_class"][lbl]
        cm_ = cand_res_8["per_class"][lbl]
        delta = cm_["f1"] - em["f1"]
        md.append(
            f"| `{lbl}` | {cm_['support']:,} | {em['precision']:.4f} | {em['recall']:.4f} | {em['f1']:.4f} | "
            f"{cm_['precision']:.4f} | {cm_['recall']:.4f} | **{cm_['f1']:.4f}** | `{delta:+.4f}` |"
        )

    md.extend([
        "",
        "## 5. Candidate Model Confusion Matrix on `osha_hazard_benchmark_test.csv` (8-Class)",
        format_cm_md(labels, cand_res_8["confusion_matrix"]),
        "",
        "## 6. Important Scope Note Before Deployment Decision",
        f"- The existing `multi_source_hazard_classifier.json` was trained on `MSHA + NRC + NOAA + CSB + OSHA_ENRICHED` (`60.9%` `GAS_CHEMICAL_RELEASE` in its test set), whereas this isolated candidate was trained **solely on real OSHA Severe Injury records** (`train={len(train_df):,}`, `val={len(val_df):,}`).",
        "- Note that `unified_test.csv` from the original multi-source split is not present on disk, so cross-domain evaluation on MSHA/NRC/NOAA was not re-run here; if production serves non-OSHA oil-and-gas/chemical-spill feeds alongside OSHA reports, a **hybrid balanced multi-source + OSHA** retrain should be considered vs deploying an OSHA-only model.",
    ])

    (CANDIDATE_DIR / "CANDIDATE_COMPARISON_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    elapsed = round(time.time() - t0, 2)
    logger.info(f"Candidate training & comparison complete in {elapsed}s. All artifacts saved in {CANDIDATE_DIR}")


if __name__ == "__main__":
    main()
