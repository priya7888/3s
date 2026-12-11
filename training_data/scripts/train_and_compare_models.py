"""
Real-World Industrial Safety NLP Model Training & Comparison Pipeline
=====================================================================
Compares 3 NLP classification approaches on strictly separated 70/15/15
Train / Validation / Test splits of cleaned, deduplicated real-world records:
1. TF-IDF + Logistic Regression
2. TF-IDF + Random Forest
3. Sentence Embeddings (all-MiniLM-L6-v2) + Logistic Regression

Evaluates:
- Accuracy, Precision, Recall, F1-score (macro & weighted)
- Confusion matrix
- Critical hazard false-negative rate
- Performance on unseen industrial descriptions
"""

import json
import os
import sys
from typing import Dict, Any, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PATH = os.path.join(ROOT_DIR, "training_data", "processed", "labelled_real_safety_training.csv")
MODELS_DIR = os.path.join(ROOT_DIR, "training_data", "models")
REPORTS_DIR = os.path.join(ROOT_DIR, "training_data", "reports")

UNSEEN_DESCRIPTIONS = [
    ("High gas explosion near an industrial pipeline.", "Explosion"),
    ("A worker noticed a slightly loose cable cover.", "Electrical hazards"),
    ("Heavy fire erupted near a lift.", "Fire"),
    ("Chemical leakage from a storage tank.", "Chemical leakage"),
    ("Steam escaping from a high-pressure pipeline.", "Pressure hazards"),
    ("Unusual vibration in a coal conveyor motor.", "Equipment failure"),
    ("Worker almost slipped on an oily floor.", "Unsafe conditions"),
    ("An operator detected a continuous LPG leak from a storage tank connection. A strong gas smell was reported across the surrounding area, and the gas detection system activated an alarm. The isolation valve was not responding properly, and nearby workers were still present.", "Gas leakage"),
]


def eval_metrics(y_true, y_pred, labels: List[str], critical_label: str = None) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    crit_fn_rate = None
    if critical_label and critical_label in list(y_true):
        crit_indices = [i for i, y in enumerate(y_true) if y == critical_label]
        crit_fn = sum(1 for i in crit_indices if y_pred[i] in ["Low", "Medium"])
        crit_fn_rate = round(crit_fn / len(crit_indices), 4) if crit_indices else 0.0

    return {
        "accuracy": round(acc, 4),
        "weighted_precision": round(float(p_w), 4),
        "weighted_recall": round(float(r_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "macro_f1": round(float(f1_m), 4),
        "critical_fn_rate_to_low_med": crit_fn_rate,
        "labels": labels,
        "confusion_matrix": cm,
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH).dropna(subset=["incident_description", "hazard_category", "risk_category"])
    # Filter rare classes with < 4 samples for clean stratified 70/15/15 split on hazard_category
    vc = df["hazard_category"].value_counts()
    valid_cats = vc[vc >= 4].index.tolist()
    df_haz = df[df["hazard_category"].isin(valid_cats)].reset_index(drop=True)

    # 70% train, 15% val, 15% test (strictly separate, zero duplicates)
    X_train, X_temp, y_haz_train, y_haz_temp, y_risk_train, y_risk_temp = train_test_split(
        df_haz["incident_description"].tolist(),
        df_haz["hazard_category"].tolist(),
        df_haz["risk_category"].tolist(),
        test_size=0.30,
        random_state=42,
        stratify=df_haz["hazard_category"].tolist(),
    )
    X_val, X_test, y_haz_val, y_haz_test, y_risk_val, y_risk_test = train_test_split(
        X_temp,
        y_haz_temp,
        y_risk_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_haz_temp,
    )

    haz_labels = sorted(list(set(y_haz_train)))
    risk_labels = ["Low", "Medium", "High", "Critical"]

    # Vectorize TF-IDF
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    X_tr_tfidf = tfidf.fit_transform(X_train)
    X_va_tfidf = tfidf.transform(X_val)
    X_te_tfidf = tfidf.transform(X_test)

    results: Dict[str, Any] = {
        "dataset_path": DATA_PATH,
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "models": {},
    }

    # --- 1. TF-IDF + Logistic Regression ---
    lr_haz = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_haz.fit(X_tr_tfidf, y_haz_train)
    lr_risk = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_risk.fit(X_tr_tfidf, y_risk_train)

    results["models"]["tfidf_logistic_regression"] = {
        "hazard_val": eval_metrics(y_haz_val, lr_haz.predict(X_va_tfidf), haz_labels),
        "hazard_test": eval_metrics(y_haz_test, lr_haz.predict(X_te_tfidf), haz_labels),
        "risk_val": eval_metrics(y_risk_val, lr_risk.predict(X_va_tfidf), risk_labels, "Critical"),
        "risk_test": eval_metrics(y_risk_test, lr_risk.predict(X_te_tfidf), risk_labels, "Critical"),
    }

    # --- 2. TF-IDF + Random Forest ---
    rf_haz = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_haz.fit(X_tr_tfidf, y_haz_train)
    rf_risk = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_risk.fit(X_tr_tfidf, y_risk_train)

    results["models"]["tfidf_random_forest"] = {
        "hazard_val": eval_metrics(y_haz_val, rf_haz.predict(X_va_tfidf), haz_labels),
        "hazard_test": eval_metrics(y_haz_test, rf_haz.predict(X_te_tfidf), haz_labels),
        "risk_val": eval_metrics(y_risk_val, rf_risk.predict(X_va_tfidf), risk_labels, "Critical"),
        "risk_test": eval_metrics(y_risk_test, rf_risk.predict(X_te_tfidf), risk_labels, "Critical"),
    }

    # --- 3. Sentence Embeddings (all-MiniLM-L6-v2) + Logistic Regression ---
    emb_model_name = "all-MiniLM-L6-v2"
    try:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(emb_model_name)
        X_tr_emb = st.encode(X_train, show_progress_bar=False, normalize_embeddings=True)
        X_va_emb = st.encode(X_val, show_progress_bar=False, normalize_embeddings=True)
        X_te_emb = st.encode(X_test, show_progress_bar=False, normalize_embeddings=True)

        emb_haz = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        emb_haz.fit(X_tr_emb, y_haz_train)
        emb_risk = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        emb_risk.fit(X_tr_emb, y_risk_train)

        results["models"]["sentence_embeddings_lr"] = {
            "embedding_model": emb_model_name,
            "hazard_val": eval_metrics(y_haz_val, emb_haz.predict(X_va_emb), haz_labels),
            "hazard_test": eval_metrics(y_haz_test, emb_haz.predict(X_te_emb), haz_labels),
            "risk_val": eval_metrics(y_risk_val, emb_risk.predict(X_va_emb), risk_labels, "Critical"),
            "risk_test": eval_metrics(y_risk_test, emb_risk.predict(X_te_emb), risk_labels, "Critical"),
        }
    except Exception as e:
        results["models"]["sentence_embeddings_lr"] = {"error": str(e)}
        st = None
        emb_haz = None

    # Select best hazard classifier based on validation weighted F1
    best_name = max(
        [k for k, v in results["models"].items() if "hazard_val" in v],
        key=lambda k: results["models"][k]["hazard_val"]["weighted_f1"],
    )
    results["selected_best_model"] = best_name

    # Save best TF-IDF artifact (zero heavy torch runtime needed in backend API)
    joblib.dump(
        {"tfidf": tfidf, "hazard_clf": lr_haz if best_name != "tfidf_random_forest" else rf_haz, "risk_clf": lr_risk, "best_model_name": best_name},
        os.path.join(MODELS_DIR, "real_world_nlp_classifier.joblib"),
    )

    # Evaluate unseen descriptions
    unseen_preds = []
    for txt, exp_haz in UNSEEN_DESCRIPTIONS:
        vec = tfidf.transform([txt])
        pred_lr = str(lr_haz.predict(vec)[0])
        pred_rf = str(rf_haz.predict(vec)[0])
        pred_emb = str(emb_haz.predict(st.encode([txt], show_progress_bar=False, normalize_embeddings=True))[0]) if (st and emb_haz) else "N/A"
        unseen_preds.append({
            "description": txt[:80],
            "expected_hazard": exp_haz,
            "tfidf_lr": pred_lr,
            "tfidf_rf": pred_rf,
            "sentence_emb_lr": pred_emb,
        })
    results["unseen_descriptions"] = unseen_preds

    json_out = os.path.join(REPORTS_DIR, "real_world_model_evaluation.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps({
        "split_sizes": results["split_sizes"],
        "selected_best_model": best_name,
        "comparison": {
            k: {
                "hazard_test_acc": v.get("hazard_test", {}).get("accuracy"),
                "hazard_test_f1": v.get("hazard_test", {}).get("weighted_f1"),
                "risk_test_acc": v.get("risk_test", {}).get("accuracy"),
                "risk_test_f1": v.get("risk_test", {}).get("weighted_f1"),
                "critical_fn_rate": v.get("risk_test", {}).get("critical_fn_rate_to_low_med"),
            }
            for k, v in results["models"].items() if "hazard_test" in v
        },
        "unseen_descriptions": unseen_preds,
    }, indent=2))


if __name__ == "__main__":
    main()
