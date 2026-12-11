"""Train and evaluate NLP hazard classifier on leak-free multi-source splits.

Compares TF-IDF + LogisticRegression and TF-IDF + Calibrated LinearSVC on the
validation split, selects the best model by Macro-F1, and reports per-class
precision, recall, F1-score, and confusion matrix on the held-out test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "unified_train.csv", dtype=str)
    val_df = pd.read_csv(PROCESSED_DIR / "unified_val.csv", dtype=str)
    test_df = pd.read_csv(PROCESSED_DIR / "unified_test.csv", dtype=str)

    # Assert zero leakage across splits
    assert not (set(train_df["text_hash"]) & set(val_df["text_hash"])), "Train/Val text_hash leakage!"
    assert not (set(train_df["text_hash"]) & set(test_df["text_hash"])), "Train/Test text_hash leakage!"
    assert not (set(val_df["text_hash"]) & set(test_df["text_hash"])), "Val/Test text_hash leakage!"
    assert not (set(train_df["dedup_group_id"]) & set(val_df["dedup_group_id"])), "Train/Val group leakage!"
    assert not (set(train_df["dedup_group_id"]) & set(test_df["dedup_group_id"])), "Train/Test group leakage!"

    X_train = train_df["description"].fillna("").tolist()
    y_train = train_df["hazard_category"].fillna("OTHER_OPERATIONAL").tolist()
    X_val = val_df["description"].fillna("").tolist()
    y_val = val_df["hazard_category"].fillna("OTHER_OPERATIONAL").tolist()
    X_test = test_df["description"].fillna("").tolist()
    y_test = test_df["hazard_category"].fillna("OTHER_OPERATIONAL").tolist()

    candidates = {
        "tfidf_logreg": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=35000, min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0)),
        ]),
        "tfidf_calibrated_linearsvc": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=35000, min_df=2, sublinear_tf=True)),
            ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=1.0), cv=3)),
        ]),
    }

    val_results = {}
    best_name = ""
    best_macro_f1 = -1.0
    best_model = None

    for name, pipe in candidates.items():
        print(f"Training {name} on {len(X_train):,} samples...", flush=True)
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        macro_f1 = float(f1_score(y_val, val_pred, average="macro"))
        acc = float(accuracy_score(y_val, val_pred))
        val_results[name] = {"val_accuracy": round(acc, 4), "val_macro_f1": round(macro_f1, 4)}
        print(f"  -> {name}: val_acc={acc:.4f}, val_macro_f1={macro_f1:.4f}", flush=True)
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_name = name
            best_model = pipe

    assert best_model is not None
    y_pred = best_model.predict(X_test)
    labels = sorted(set(y_test) | set(y_pred))
    cls_report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

    model_path = MODELS_DIR / "multi_source_hazard_classifier.joblib"
    joblib.dump(
        {
            "pipeline": best_model,
            "model_name": best_name,
            "classes": labels,
            "train_count": len(X_train),
            "val_count": len(X_val),
            "test_count": len(X_test),
        },
        model_path,
    )

    # Export pure-JSON weights so FastAPI backend (.venv without sklearn) can run inference via NumPy
    vec = best_model.named_steps["tfidf"]
    clf = best_model.named_steps["clf"]
    if hasattr(clf, "calibrated_classifiers_"):
        import numpy as np
        coefs = np.mean([cc.estimator.coef_ for cc in clf.calibrated_classifiers_], axis=0)
        intercepts = np.mean([cc.estimator.intercept_ for cc in clf.calibrated_classifiers_], axis=0)
        cls_list = list(clf.classes_)
    else:
        coefs = clf.coef_
        intercepts = clf.intercept_
        cls_list = list(clf.classes_)

    json_model_path = MODELS_DIR / "multi_source_hazard_classifier.json"
    json_model_path.write_text(
        json.dumps(
            {
                "model_name": best_name,
                "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
                "idf": [round(float(x), 6) for x in vec.idf_.tolist()],
                "classes": cls_list,
                "coef": [[round(float(w), 6) for w in row] for row in coefs.tolist()],
                "intercept": [round(float(b), 6) for b in intercepts.tolist()],
            }
        ),
        encoding="utf-8",
    )

    eval_json = {
        "selected_model": best_name,
        "validation_comparison": val_results,
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "test_weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "per_class_metrics": {k: v for k, v in cls_report.items() if k in labels},
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm,
        "model_artifact": str(model_path),
    }
    (REPORTS_DIR / "multi_source_evaluation_report.json").write_text(json.dumps(eval_json, indent=2), encoding="utf-8")

    md = [
        "# Multi-Source NLP Hazard Classifier Evaluation Report",
        "",
        f"- **Selected Model:** `{best_name}`",
        f"- **Model Artifact:** `{model_path}`",
        f"- **Split Sizes (Leak-Free):** Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}",
        f"- **Test Accuracy:** {eval_json['test_accuracy']:.4f}",
        f"- **Test Macro F1:** {eval_json['test_macro_f1']:.4f}",
        f"- **Test Weighted F1:** {eval_json['test_weighted_f1']:.4f}",
        "",
        "## Validation Comparison",
        "",
        "| Model | Val Accuracy | Val Macro F1 |",
        "|---|---:|---:|",
    ]
    for m_name, m_res in val_results.items():
        md.append(f"| `{m_name}` | {m_res['val_accuracy']:.4f} | {m_res['val_macro_f1']:.4f} |")

    md.extend([
        "",
        "## Held-Out Test Per-Class Metrics",
        "",
        "| Hazard Category | Precision | Recall | F1-Score | Support |",
        "|---|---:|---:|---:|---:|",
    ])
    for lbl in labels:
        m = cls_report[lbl]
        md.append(f"| `{lbl}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support']):,} |")

    (REPORTS_DIR / "multi_source_evaluation_report.md").write_text("\n".join(md), encoding="utf-8")
    print("Evaluation complete. Report written to training_data/reports/multi_source_evaluation_report.md")


if __name__ == "__main__":
    main()
