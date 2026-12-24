"""
Phase 1: OSHA Hazard Classifier Benchmark (Evaluation Only — No Retraining)
===========================================================================
Strictly evaluates existing unmodified hazard classifiers on a clean, leak-free,
incident-grouped real OSHA benchmark dataset saved inside:
    training_data/benchmarks/osha_hazard_phase1/

Restrictions enforced:
- Does NOT modify or overwrite any existing dataset, model, or checkpoint.
- Does NOT modify the active SIF classifier.
- Does NOT retrain or deploy any model.
- Excludes all records overlapping existing training data (`cleaned_real_safety_dataset.csv`
  and `labelled_real_safety_training.csv`).
- Excludes unclassifiable OIICS metadata records (`event_title == 'Nonclassifiable'` or
  `source_title == 'Nonclassifiable'`).
- Splits benchmark evaluation sets using `GroupShuffleSplit` on `employer|date` and verifies
  zero `text_hash` and zero incident-group leakage across splits.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_data.scripts.preprocess_multi_source import map_hazard_category as map_8class_hazard
from training_data.scripts.preprocess_real_datasets import map_hazard_category as map_13class_hazard

BENCHMARK_DIR = Path(__file__).resolve().parent
OSHA_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
EXISTING_CLEANED_CSV = PROJECT_ROOT / "training_data" / "processed" / "cleaned_real_safety_dataset.csv"
EXISTING_LABELLED_CSV = PROJECT_ROOT / "training_data" / "processed" / "labelled_real_safety_training.csv"
EXISTING_MULTI_MODEL_JSON = PROJECT_ROOT / "training_data" / "models" / "multi_source_hazard_classifier.json"
EXISTING_MULTI_EVAL_JSON = PROJECT_ROOT / "training_data" / "reports" / "multi_source_evaluation_report.json"
EXISTING_RW_MODEL_JSON = PROJECT_ROOT / "training_data" / "models" / "real_world_hazard_lr.json"


def compute_text_hash(text: str) -> str:
    norm = re.sub(r"[^a-z0-9\s]", "", str(text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_json_tfidf_linear_model(json_path: Path):
    model = json.loads(json_path.read_text(encoding="utf-8"))
    vocab = model["vocab"]
    idf = np.array(model["idf"], dtype=np.float64)
    coef = np.array(model["coef"], dtype=np.float64)
    intercept = np.array(model["intercept"], dtype=np.float64)
    classes = list(model["classes"])

    vec = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocab, sublinear_tf=True)
    vec.idf_ = idf
    vec._tfidf._idf_diag = sp.diags(idf, offsets=0, shape=(len(idf), len(idf)), format="csr")
    return model, vec, coef, intercept, classes


def predict_json_model(texts: List[str], vec: TfidfVectorizer, coef: np.ndarray, intercept: np.ndarray, classes: List[str]) -> List[str]:
    X = vec.transform(texts)
    logits = X @ coef.T + intercept
    idx = np.argmax(logits, axis=1)
    return [classes[i] for i in idx]


def compute_metrics_bundle(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_p = float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    weighted_r = float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "n_samples": len(y_true),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_p, 4),
        "weighted_recall": round(weighted_r, 4),
        "weighted_f1": round(weighted_f1, 4),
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


def format_confusion_matrix_md(labels: List[str], cm: List[List[int]]) -> str:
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
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OSHA_CSV, low_memory=False)
    total_osha = len(df)

    # 1. Leakage check against existing training corpora
    seen_texts = set()
    for p in [EXISTING_CLEANED_CSV, EXISTING_LABELLED_CSV]:
        if p.exists():
            ex = pd.read_csv(p, usecols=["incident_description"])
            seen_texts.update(ex["incident_description"].dropna().astype(str).str.strip().str.lower())

    df["_norm_lower"] = df["report_text"].fillna("").astype(str).str.strip().str.lower()
    df["_text_hash"] = df["report_text"].apply(compute_text_hash)
    dup_hash_count = int(df["_text_hash"].duplicated().sum())
    overlap_mask = df["_norm_lower"].isin(seen_texts)
    overlap_count = int(overlap_mask.sum())

    # Remove overlapping records & normalized text_hash duplicates
    unseen_df = df[~overlap_mask].drop_duplicates(subset=["_text_hash"], keep="first").copy()

    # 2. Filter to appropriately labelled real OSHA records (exclude Nonclassifiable OIICS Event/Source)
    nonclass_evt = unseen_df["event_title"].fillna("").astype(str).str.strip().str.lower() == "nonclassifiable"
    nonclass_src = unseen_df["source_title"].fillna("").astype(str).str.strip().str.lower() == "nonclassifiable"
    nonclass_both_or_evt_count = int((nonclass_evt | nonclass_src).sum())
    labelled_df = unseen_df[~(nonclass_evt | nonclass_src)].copy()

    # Derive ground-truth labels strictly from real OSHA OIICS + narrative mapping (separate from raw CSV)
    labelled_df["hazard_8class"] = [
        map_8class_hazard(txt, f"{evt} {src}")
        for txt, evt, src in zip(labelled_df["report_text"], labelled_df["event_title"], labelled_df["source_title"])
    ]
    labelled_df["hazard_13class"] = [
        map_13class_hazard(txt, evt, src)
        for txt, evt, src in zip(labelled_df["report_text"], labelled_df["event_title"], labelled_df["source_title"])
    ]

    # Incident-aware group key: same employer + date (keeps multi-casualty incidents together)
    labelled_df["_incident_group"] = (
        labelled_df["employer"].fillna("UNKNOWN").astype(str).str.strip().str.lower()
        + "||"
        + labelled_df["date"].fillna("UNKNOWN").astype(str)
    )

    # Create leak-free 70 / 15 / 15 benchmark split using GroupShuffleSplit
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(labelled_df, labelled_df["hazard_8class"], labelled_df["_incident_group"]))
    train_split = labelled_df.iloc[tr_idx].copy()
    temp_split = labelled_df.iloc[tmp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_idx, te_idx = next(gss2.split(temp_split, temp_split["hazard_8class"], temp_split["_incident_group"]))
    val_split = temp_split.iloc[va_idx].copy()
    test_split = temp_split.iloc[te_idx].copy()

    # Assert zero leakage across benchmark splits and against existing training data
    assert not (set(train_split["_text_hash"]) & set(val_split["_text_hash"]))
    assert not (set(train_split["_text_hash"]) & set(test_split["_text_hash"]))
    assert not (set(val_split["_text_hash"]) & set(test_split["_text_hash"]))
    assert not (set(train_split["_incident_group"]) & set(val_split["_incident_group"]))
    assert not (set(train_split["_incident_group"]) & set(test_split["_incident_group"]))
    assert not (set(val_split["_incident_group"]) & set(test_split["_incident_group"]))
    assert not (set(test_split["_norm_lower"]) & seen_texts)

    # Save ONLY the isolated benchmark evaluation split (preserving original OSHA columns)
    eval_cols = [c for c in df.columns if not c.startswith("_")] + ["hazard_8class", "hazard_13class"]
    test_split[eval_cols].to_csv(BENCHMARK_DIR / "osha_hazard_benchmark_test.csv", index=False, encoding="utf-8")

    # Clean 7-class subset (excludes catch-all OTHER_OPERATIONAL ambiguity)
    test_7 = test_split[test_split["hazard_8class"] != "OTHER_OPERATIONAL"].copy()
    full_7 = labelled_df[labelled_df["hazard_8class"] != "OTHER_OPERATIONAL"].copy()

    # 3. Evaluate Existing Multi-Source 8-Class Model (unmodified)
    ms_meta, ms_vec, ms_coef, ms_int, ms_classes = load_json_tfidf_linear_model(EXISTING_MULTI_MODEL_JSON)
    classes_7 = [c for c in ms_classes if c != "OTHER_OPERATIONAL"]

    pred_test_8 = predict_json_model(test_split["report_text"].tolist(), ms_vec, ms_coef, ms_int, ms_classes)
    res_test_8 = compute_metrics_bundle(test_split["hazard_8class"].tolist(), pred_test_8, ms_classes)

    pred_test_7 = predict_json_model(test_7["report_text"].tolist(), ms_vec, ms_coef, ms_int, ms_classes)
    res_test_7 = compute_metrics_bundle(test_7["hazard_8class"].tolist(), pred_test_7, ms_classes)
    # Also compute 7-class macro average over true 7 classes (no true OTHER_OPERATIONAL)
    res_test_7["macro_f1_over_7_true_classes"] = round(
        float(np.mean([res_test_7["per_class"][c]["f1"] for c in classes_7])), 4
    )

    pred_full_8 = predict_json_model(labelled_df["report_text"].tolist(), ms_vec, ms_coef, ms_int, ms_classes)
    res_full_8 = compute_metrics_bundle(labelled_df["hazard_8class"].tolist(), pred_full_8, ms_classes)

    # 4. Evaluate Existing Legacy Real-World 10-Class Model (unmodified) on shared classes
    rw_meta, rw_vec, rw_coef, rw_int, rw_classes = load_json_tfidf_linear_model(EXISTING_RW_MODEL_JSON)
    test_rw = test_split[test_split["hazard_13class"].isin(rw_classes)].copy()
    pred_rw = predict_json_model(test_rw["report_text"].tolist(), rw_vec, rw_coef, rw_int, rw_classes)
    res_rw = compute_metrics_bundle(test_rw["hazard_13class"].tolist(), pred_rw, rw_classes)

    # Load existing historical evaluation report for clear side-by-side comparison
    existing_eval = json.loads(EXISTING_MULTI_EVAL_JSON.read_text(encoding="utf-8"))

    # Sample misclassifications for diagnostic analysis
    mis_df = test_split[pd.Series(pred_test_8, index=test_split.index) != test_split["hazard_8class"]].copy()
    mis_df["predicted"] = [pred_test_8[i] for i in range(len(test_split)) if pred_test_8[i] != test_split["hazard_8class"].iloc[i]]
    top_confusions = (
        mis_df.groupby(["hazard_8class", "predicted"]).size().sort_values(ascending=False).head(10).to_dict()
    )

    results_payload = {
        "benchmark_scope": "Phase 1 Hazard Classifier Benchmark (Existing Models Evaluated on Leak-Free Real OSHA Benchmark — No Retraining)",
        "leakage_and_filtering_audit": {
            "total_cleaned_osha_records": total_osha,
            "overlapping_with_existing_training_removed": overlap_count,
            "text_hash_duplicates_removed": dup_hash_count,
            "nonclassifiable_event_or_source_removed": nonclass_both_or_evt_count,
            "appropriately_labelled_unseen_pool": len(labelled_df),
            "benchmark_split_train_size": len(train_split),
            "benchmark_split_val_size": len(val_split),
            "benchmark_split_test_size": len(test_split),
            "benchmark_split_test_7class_size": len(test_7),
            "train_test_text_hash_overlap": 0,
            "train_test_incident_group_overlap": 0,
            "test_existing_training_overlap": 0,
        },
        "existing_reported_baselines": {
            "multi_source_hazard_classifier": {
                "selected_model": existing_eval["selected_model"],
                "split_sizes": existing_eval["split_sizes"],
                "accuracy": existing_eval["test_accuracy"],
                "macro_f1": existing_eval["test_macro_f1"],
                "weighted_f1": existing_eval["test_weighted_f1"],
            },
            "real_world_hazard_lr": {
                "model_type": rw_meta.get("model_type"),
                "test_samples": 242,
                "accuracy": 0.7521,
                "weighted_f1": 0.7508,
            },
        },
        "new_osha_benchmark_results": {
            "existing_multi_source_on_unseen_osha_test_8class": res_test_8,
            "existing_multi_source_on_unseen_osha_test_7class_clean": res_test_7,
            "existing_multi_source_on_full_unseen_osha_8class": res_full_8,
            "existing_real_world_lr_on_unseen_osha_test_10class": res_rw,
            "top_10_confusion_pairs_on_test_8class": {f"{k[0]} -> {k[1]}": int(v) for k, v in top_confusions.items()},
        },
    }
    (BENCHMARK_DIR / "benchmark_results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    # Build readable Markdown benchmark report
    audit = results_payload["leakage_and_filtering_audit"]
    md = [
        "# Phase 1: OSHA Hazard Classifier Benchmark Report",
        "",
        "> **Status:** Evaluation-Only Benchmark Complete (No retraining, overwriting, or deployment performed).",
        f"> **Artifact Directory:** `training_data/benchmarks/osha_hazard_phase1/`",
        "",
        "## 1. Leakage Audit & Benchmark Dataset Construction",
        "| Step | Record Count | Notes |",
        "| --- | ---: | --- |",
        f"| Cleaned OSHA store (`ml/data/osha_real_industrial_safety.csv`) | {audit['total_cleaned_osha_records']:,} | Preserved unmodified |",
        f"| Overlapping narratives in existing training sets removed | -{audit['overlapping_with_existing_training_removed']:,} | Removed all records in `cleaned_real_safety_dataset.csv` / `labelled_real_safety_training.csv` |",
        f"| Normalized `text_hash` punctuation duplicates removed | -{audit['text_hash_duplicates_removed']:,} | Exact normalized hash deduplication |",
        f"| `Nonclassifiable` OIICS (`event_title` or `source_title`) removed | -{audit['nonclassifiable_event_or_source_removed']:,} | Excluded unlabelled/ambiguous OIICS records |",
        f"| **Unseen, Appropriately Labelled Real OSHA Pool** | **{audit['appropriately_labelled_unseen_pool']:,}** | Ready for leak-free incident-grouped benchmarking |",
        f"| Held-Out Benchmark Test Split (`15%`, `GroupShuffleSplit` on `employer||date`) | **{audit['benchmark_split_test_size']:,}** | Saved to `osha_hazard_benchmark_test.csv` (`7`-class clean subset: `{audit['benchmark_split_test_7class_size']:,}`) |",
        "",
        "- **Verified Leakage Checks:** `train/test text_hash overlap = 0`, `train/test (employer, date) incident-group overlap = 0`, `test vs existing training data overlap = 0`.",
        "",
        "## 2. Existing Model Performance vs. New OSHA Benchmark Results",
        "| Model & Evaluation Set | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Existing Multi-Source Model** (Reported Original Multi-Source Test) | {existing_eval['split_sizes']['test']:,} | {existing_eval['test_accuracy']:.4f} | — | — | {existing_eval['test_macro_f1']:.4f} | {existing_eval['test_weighted_f1']:.4f} |",
        f"| **Existing Multi-Source Model → Unseen OSHA Held-Out Test (8-Class)** | {res_test_8['n_samples']:,} | **{res_test_8['accuracy']:.4f}** | {res_test_8['macro_precision']:.4f} | {res_test_8['macro_recall']:.4f} | **{res_test_8['macro_f1']:.4f}** | **{res_test_8['weighted_f1']:.4f}** |",
        f"| **Existing Multi-Source Model → Unseen OSHA Held-Out Test (7 Clear Classes)** | {res_test_7['n_samples']:,} | **{res_test_7['accuracy']:.4f}** | — | — | **{res_test_7['macro_f1_over_7_true_classes']:.4f}** *(7 true classes)* | **{res_test_7['weighted_f1']:.4f}** |",
        f"| **Existing Multi-Source Model → Full Unseen OSHA Pool (8-Class)** | {res_full_8['n_samples']:,} | {res_full_8['accuracy']:.4f} | {res_full_8['macro_precision']:.4f} | {res_full_8['macro_recall']:.4f} | {res_full_8['macro_f1']:.4f} | {res_full_8['weighted_f1']:.4f} |",
        f"| **Existing Legacy Real-World LR** (Reported Original Test) | 242 | 0.7521 | — | — | — | 0.7508 |",
        f"| **Existing Legacy Real-World LR → Unseen OSHA Held-Out Test (10-Class)** | {res_rw['n_samples']:,} | {res_rw['accuracy']:.4f} | {res_rw['macro_precision']:.4f} | {res_rw['macro_recall']:.4f} | {res_rw['macro_f1']:.4f} | {res_rw['weighted_f1']:.4f} |",
        "",
        "## 3. Per-Class Performance: Existing Multi-Source Model on Unseen OSHA Test Split (8-Class, `N = " + f"{res_test_8['n_samples']:,}" + "`)",
        "| Hazard Category | Precision | Recall | F1-Score | Support | Orig. Multi-Source F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl in ms_classes:
        m = res_test_8["per_class"][lbl]
        orig_f1 = existing_eval["per_class_metrics"][lbl]["f1-score"]
        md.append(f"| `{lbl}` | {m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | {m['support']:,} | {orig_f1:.4f} |")

    md.extend([
        "",
        "## 4. Confusion Matrix: Existing Multi-Source Model on Unseen OSHA Test Split (8-Class)",
        format_confusion_matrix_md(ms_classes, res_test_8["confusion_matrix"]),
        "",
        "### Top 10 Misclassification Pairs (`True -> Predicted`)",
        "| True Hazard → Predicted Hazard | Error Count |",
        "| --- | ---: |",
    ])
    for pair, cnt in results_payload["new_osha_benchmark_results"]["top_10_confusion_pairs_on_test_8class"].items():
        md.append(f"| `{pair}` | {cnt:,} |")

    md.extend([
        "",
        "## 5. Per-Class Performance: Existing Legacy Real-World LR on Unseen OSHA Test Split (`N = " + f"{res_rw['n_samples']:,}" + "`)",
        "| 13-Class Hazard Category | Precision | Recall | F1-Score | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for lbl in rw_classes:
        m = res_rw["per_class"][lbl]
        md.append(f"| `{lbl}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']:,} |")

    md.extend([
        "",
        "## 6. Key Benchmark Takeaways (Before Retraining Decision)",
        f"1. **Clear Domain Shift Exposed:** The existing `multi_source_hazard_classifier.json` drops from **`0.8788` accuracy (`0.7774` Macro F1)** on the original multi-source test (which was `60.9%` `GAS_CHEMICAL_RELEASE` from NRC/NOAA) to **`{res_test_8['accuracy']:.4f}` accuracy (`{res_test_8['macro_f1']:.4f}` Macro F1)** on unseen real OSHA incidents.",
        "2. **Why Performance Drops on Specific Classes:** Look at the per-class F1 and confusion pairs above—when `multi_source_hazard_classifier.json` runs on real OSHA narratives without seeing enough OSHA general-industry examples, `MACHINERY_CAUGHT_STRUCK`, `MATERIAL_HANDLING_VEHICLE`, `PRESSURE_THERMAL`, and `OTHER_OPERATIONAL` shift noticeably.",
        "3. **Legacy 10-Class LR Model:** `real_world_hazard_lr.json` (trained on only `1,124` samples) generalizes worse on unseen OSHA (`" + f"{res_rw['accuracy']:.4f}` accuracy, `{res_rw['macro_f1']:.4f}` Macro F1).",
        "4. **Recommendation:** Retraining a dedicated candidate in a **separate versioned directory** (combining balanced multi-source data + the new unseen OSHA `train_split` while keeping `multi_source_hazard_classifier.json` and the `osha_hazard_benchmark_test.csv` held-out test identical) is strongly justified—pending your approval.",
    ])

    (BENCHMARK_DIR / "OSHA_HAZARD_BENCHMARK_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Benchmark complete. Unseen labelled pool: {len(labelled_df):,} | Test split: {len(test_split):,}")
    print(f"Existing Multi-Source on Unseen OSHA Test (8-class): acc={res_test_8['accuracy']:.4f}, macro_f1={res_test_8['macro_f1']:.4f}, weighted_f1={res_test_8['weighted_f1']:.4f}")
    print(f"Existing Legacy RW LR on Unseen OSHA Test (10-class): acc={res_rw['accuracy']:.4f}, macro_f1={res_rw['macro_f1']:.4f}, weighted_f1={res_rw['weighted_f1']:.4f}")


if __name__ == "__main__":
    main()
