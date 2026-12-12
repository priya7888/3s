"""
Reproducible Training & Evaluation Pipeline for Weak Signal Correlation Engine
===============================================================================
Trains and evaluates on strictly separated synthetic datasets in
training_data/weak_signals/ using GroupShuffleSplit to prevent data leakage:
  1. Pairwise Relationship Classifier -> models/weak_signal_engine/relation_classifier.joblib
  2. Multi-Label Group Hazard Classifier -> models/weak_signal_engine/group_hazard_classifier.joblib
  3. Entity Extraction Audit on observation_entities_synthetic.jsonl
  4. Saves honest evaluation metrics -> models/weak_signal_engine/evaluation_report.json
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, List

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai_services.weak_signal_engine.entity_extractor import extract_observation_entities
from app.ai_services.weak_signal_engine.relation_classifier import (
    extract_pair_structured_features,
    get_distilbert_status,
)
from app.ai_services.weak_signal_engine.group_hazard_inferrer import HAZARD_LABELS

DATA_DIR = PROJECT_ROOT / "training_data" / "weak_signals"
MODEL_DIR = PROJECT_ROOT / "models" / "weak_signal_engine"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_entity_extractor() -> Dict[str, Any]:
    ent_path = DATA_DIR / "observation_entities_synthetic.jsonl"
    records = [json.loads(line) for line in open(ent_path, encoding="utf-8") if line.strip()]
    hazard_hits = 0
    energy_hits = 0
    loc_hits = 0
    for rec in records:
        pred = extract_observation_entities({"record_id": rec["record_id"], "sentence": rec["sentence"]})
        if pred.get("hazard"):
            hazard_hits += 1
        if rec.get("energy_source") and pred.get("energy_source") == rec.get("energy_source"):
            energy_hits += 1
        if rec.get("location") and pred.get("location"):
            loc_hits += 1

    return {
        "total_records": len(records),
        "hazard_extraction_rate": round(hazard_hits / max(1, len(records)), 4),
        "energy_source_accuracy": round(energy_hits / max(1, len(records)), 4),
        "location_extraction_rate": round(loc_hits / max(1, len(records)), 4),
    }


def train_relation_classifier() -> Dict[str, Any]:
    rel_path = DATA_DIR / "relation_classification_synthetic.csv"
    df = pd.read_csv(rel_path)

    # Leak-free GroupShuffleSplit on group_id (70 / 15 / 15)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss1.split(df, df["relation_label"], df["group_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["relation_label"], temp_df["group_id"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    assert not (set(train_df["group_id"]) & set(val_df["group_id"]))
    assert not (set(train_df["group_id"]) & set(test_df["group_id"]))

    all_texts = train_df["text_a"].tolist() + train_df["text_b"].tolist()
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, sublinear_tf=True)
    tfidf.fit(all_texts)

    def featurize(sub_df: pd.DataFrame) -> np.ndarray:
        rows = []
        for _, r in sub_df.iterrows():
            ent_a = extract_observation_entities({
                "sentence": r["text_a"],
                "location": r.get("location_a"),
                "equipment": r.get("equipment_a"),
            })
            ent_b = extract_observation_entities({
                "sentence": r["text_b"],
                "location": r.get("location_b"),
                "equipment": r.get("equipment_b"),
            })
            svec, _ = extract_pair_structured_features(ent_a, ent_b)
            va = tfidf.transform([r["text_a"]])
            vb = tfidf.transform([r["text_b"]])
            cos_val = float((va.multiply(vb)).sum())
            diff = np.abs(va - vb).toarray()[0][:64]
            if len(diff) < 64:
                diff = np.pad(diff, (0, 64 - len(diff)))
            rows.append(np.hstack([svec, [cos_val], diff]))
        return np.vstack(rows)

    X_train = featurize(train_df)
    y_train = train_df["relation_label"].to_numpy()
    X_val = featurize(val_df)
    y_val = val_df["relation_label"].to_numpy()
    X_test = featurize(test_df)
    y_test = test_df["relation_label"].to_numpy()

    best_c = 1.0
    best_val_f1 = -1.0
    for c_val in [0.5, 1.0, 2.0, 4.0]:
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(X_train, y_train)
        vp = clf.predict(X_val)
        f1_m = float(f1_score(y_val, vp, average="macro", zero_division=0))
        if f1_m > best_val_f1:
            best_val_f1 = f1_m
            best_c = c_val

    final_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=42)
    final_clf.fit(X_train, y_train)
    test_pred = final_clf.predict(X_test)

    hard_neg_mask = test_df["is_hard_negative"].to_numpy() == 1
    hard_neg_acc = float(accuracy_score(y_test[hard_neg_mask], test_pred[hard_neg_mask])) if hard_neg_mask.any() else None

    joblib.dump({"tfidf": tfidf, "clf": final_clf}, MODEL_DIR / "relation_classifier.joblib")

    return {
        "train_pairs": len(train_df),
        "val_pairs": len(val_df),
        "test_pairs": len(test_df),
        "selected_C": best_c,
        "val_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "hard_negative_accuracy": round(hard_neg_acc, 4) if hard_neg_acc is not None else None,
        "distilbert_status": get_distilbert_status(),
        "classification_report": classification_report(y_test, test_pred, output_dict=True, zero_division=0),
    }


def train_group_hazard_classifier() -> Dict[str, Any]:
    grp_path = DATA_DIR / "group_hazard_inference_synthetic.jsonl"
    groups = [json.loads(line) for line in open(grp_path, encoding="utf-8") if line.strip()]
    df = pd.DataFrame({
        "group_id": [g["group_id"] for g in groups],
        "split_group": [g["split_group"] for g in groups],
        "text": [" ".join(r["sentence"] for r in g["records"]) for g in groups],
        "labels": [g["hazard_labels"] for g in groups],
    })

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, te_idx = next(gss1.split(df, groups=df["split_group"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    temp_df = df.iloc[te_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_idx, ts_idx = next(gss2.split(temp_df, groups=temp_df["split_group"]))
    val_df = temp_df.iloc[va_idx].reset_index(drop=True)
    test_df = temp_df.iloc[ts_idx].reset_index(drop=True)

    mlb = MultiLabelBinarizer(classes=HAZARD_LABELS)
    Y_train = mlb.fit_transform(train_df["labels"])
    Y_val = mlb.transform(val_df["labels"])
    Y_test = mlb.transform(test_df["labels"])

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    X_train = tfidf.fit_transform(train_df["text"])
    X_val = tfidf.transform(val_df["text"])
    X_test = tfidf.transform(test_df["text"])

    clf = OneVsRestClassifier(LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42))
    clf.fit(X_train, Y_train)

    val_pred = clf.predict(X_val)
    test_pred = clf.predict(X_test)

    joblib.dump({"tfidf": tfidf, "clf": clf, "labels": HAZARD_LABELS}, MODEL_DIR / "group_hazard_classifier.joblib")

    return {
        "train_groups": len(train_df),
        "val_groups": len(val_df),
        "test_groups": len(test_df),
        "val_micro_f1": round(float(f1_score(Y_val, val_pred, average="micro", zero_division=0)), 4),
        "test_micro_f1": round(float(f1_score(Y_test, test_pred, average="micro", zero_division=0)), 4),
        "test_macro_f1": round(float(f1_score(Y_test, test_pred, average="macro", zero_division=0)), 4),
        "test_subset_accuracy": round(float(accuracy_score(Y_test, test_pred)), 4),
    }


def main() -> None:
    print("=" * 72)
    print("WEAK SIGNAL CORRELATION ENGINE — TRAINING & EVALUATION")
    print("=" * 72)

    ent_metrics = evaluate_entity_extractor()
    print("[1/3] Entity Extraction Audit:", ent_metrics)

    rel_metrics = train_relation_classifier()
    print(
        f"[2/3] Relation Classifier: test_acc={rel_metrics['test_accuracy']}, "
        f"test_macro_f1={rel_metrics['test_macro_f1']}, "
        f"hard_neg_acc={rel_metrics['hard_negative_accuracy']}, "
        f"distilbert={rel_metrics['distilbert_status']}"
    )

    grp_metrics = train_group_hazard_classifier()
    print(
        f"[3/3] Group Hazard Classifier: test_micro_f1={grp_metrics['test_micro_f1']}, "
        f"test_macro_f1={grp_metrics['test_macro_f1']}, "
        f"subset_acc={grp_metrics['test_subset_accuracy']}"
    )

    report = {
        "data_origin": "SYNTHETIC_WEAK_SIGNAL_BENCHMARK (strictly separated from real reports)",
        "entity_extraction": ent_metrics,
        "relation_classification": rel_metrics,
        "group_hazard_inference": grp_metrics,
    }
    with open(MODEL_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[+] Saved evaluation report -> {MODEL_DIR / 'evaluation_report.json'}")


if __name__ == "__main__":
    main()
