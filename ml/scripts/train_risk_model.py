"""
Pure-NumPy Calibrated Industrial Risk Scoring & SIF Model Trainer
=================================================================
Trains and evaluates:
1. Ridge-regularized TF-IDF + Structured Feature Regressor for Risk Score (0-100)
2. L2-regularized Logistic Classifier for SIF Precursor probability (0-1)

Zero external ML runtime dependencies beyond NumPy.
Outputs:
- ml/models/calibrated_risk_model.json
- ml/results/risk_model_evaluation.md
"""

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Any
import numpy as np


DOMAIN_LEXICON_GROUPS = {
    "gas_vapour": [
        "gas", "hydrocarbon", "methane", "h2s", "sour gas", "vapour", "vapor",
        "flammable", "leak", "leakage", "seepage", "odor", "smell", "fumes"
    ],
    "chemical": [
        "chemical", "acid", "caustic", "solvent", "corrosive", "corrosion",
        "toxic", "mist", "drum", "outlet valve", "storage tank"
    ],
    "ignition_fire": [
        "welding", "hot work", "sparks", "ignition", "ignited", "fire", "heavy fire",
        "fire erupted", "erupted", "fire outbreak", "uncontrolled flames", "flames",
        "spreading rapidly", "smoke", "smoldering", "combustion", "arc flash", "explosion", "dust"
    ],
    "overheating_equip": [
        "overheating", "overheat", "burning smell", "burning odor", "vibration",
        "grinding", "135c", "hot surface", "motor assembly", "bearing", "conveyor"
    ],
    "electrical": [
        "11kv", "415v", "240v", "switchgear", "busbar", "energized", "live",
        "electrical", "mcc", "transformer", "breaker", "loto", "lockout", "tagout"
    ],
    "pressure_kinetic": [
        "pressure", "mawp", "steam", "steam escaping", "pneumatic", "hydraulic", "8 bar", "relief valve",
        "whip", "crane", "sling", "forklift", "dropped", "suspended", "falling", "height", "fluctuations"
    ],
    "control_failure": [
        "not functioning", "malfunction", "offline", "failed", "failing", "erratic",
        "fluctuating", "fluctuations", "without isolation", "no isolation", "without maintenance",
        "temporarily covered", "temporary", "not inspected", "unverified", "overdue",
        "missing", "bypassed", "circumvented", "ignored", "production continued",
        "remained operational", "kept unit running", "no barricade", "unbarricaded", "no harness", "no loto",
        "inoperable", "stuck", "seized", "damaged", "cracked", "ajar", "clogged", "increasing", "increased"
    ],
    "active_controls_ok": [
        "contained", "drip tray", "absorbent", "caught pre-use", "tagged out",
        "shut down cleanly", "barricaded immediately", "spare unit", "fire watch extinguished",
        "immediately extinguished", "verified zero", "zero gas", "work order logged",
        "steel-toe", "caution tape", "warning cone", "zero exposure", "slightly loose",
        "no exposed wiring", "no electrical malfunction", "no fire or electrical",
        "office corridor", "door hinge"
    ],
    "exposure_workers": [
        "worker", "workers", "crew", "technician", "technicians", "operator",
        "operators", "riggers", "pedestrian", "personnel", "staff", "attendants"
    ],
    "repeated_emergency": [
        "repeated", "consecutive", "prior", "emergency shutdown", "esd", "pull-cord",
        "eyewash", "safety shower", "fire exit", "egress", "alarm"
    ],
}


def _strip_negated_hazards(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"\bno\s+(?:exposed\s+wiring|electrical\s+malfunction|fire\s+or\s+electrical(?:\s+hazard)?|fire|smoke|flames|malfunction|leaks?|structural\s+stress|hot\s+work(?:\s+or\s+ignition\s+source)?|ignition\s+source|sparks|injury|immediate\s+danger)\b", " ", t)
    t = re.sub(r"\b(?:without|zero)\s+(?:exposed\s+wiring|electrical\s+malfunction|fire|injury|exposure|gas\s+readings?)\b", " ", t)
    return t


def extract_domain_features(text: str) -> List[float]:
    t_raw = (text or "").lower()
    t = _strip_negated_hazards(t_raw)
    feats = []
    group_counts = []
    for key in [
        "gas_vapour", "chemical", "ignition_fire", "overheating_equip",
        "electrical", "pressure_kinetic", "control_failure",
        "active_controls_ok", "exposure_workers", "repeated_emergency"
    ]:
        src = t_raw if key == "active_controls_ok" else t
        terms = DOMAIN_LEXICON_GROUPS[key]
        hits = sum(1 for term in terms if term in src)
        group_counts.append(hits)
        feats.append(min(1.0, hits / 3.0))

    # Interaction terms (synergy of hazard + failure + exposure/ignition)
    hazard_groups_active = sum(1 for c in group_counts[:6] if c > 0)
    has_failure = 1.0 if group_counts[6] > 0 else 0.0
    has_exposure = 1.0 if group_counts[8] > 0 else 0.0
    has_mitigation = 1.0 if group_counts[7] > 0 else 0.0

    feats.append(min(1.0, hazard_groups_active / 3.0))  # multi-hazard breadth
    feats.append(1.0 if (group_counts[0] > 0 and group_counts[2] > 0) else 0.0)  # gas + ignition
    feats.append(1.0 if (group_counts[1] > 0 and has_failure > 0) else 0.0)      # chemical + failure
    feats.append(1.0 if (group_counts[3] > 0 and (has_failure > 0 or group_counts[9] > 0)) else 0.0)  # overheat + failure/esd
    feats.append(has_failure * (1.0 - 0.5 * has_mitigation))
    feats.append(has_exposure * has_failure)
    return feats


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def priority_from_score(score: float) -> str:
    s = round(score)
    if s >= 85:
        return "Critical"
    if s >= 60:
        return "High"
    if s >= 30:
        return "Medium"
    return "Low"


def load_dataset(csv_path: str) -> List[Dict[str, Any]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stratified_split(rows: List[Dict[str, Any]], test_ratio: float = 0.2, seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["risk_priority"]].append(r)

    train_rows, test_rows = [], []
    for label, group in sorted(by_label.items()):
        idx = np.arange(len(group))
        rng.shuffle(idx)
        n_test = max(1, int(round(len(group) * test_ratio)))
        test_idx = set(idx[:n_test].tolist())
        for i, item in enumerate(group):
            if i in test_idx:
                test_rows.append(item)
            else:
                train_rows.append(item)
    return train_rows, test_rows


def build_tfidf_vocab(texts: List[str], max_features: int = 350) -> Tuple[Dict[str, int], List[float]]:
    df = Counter()
    for txt in texts:
        for tok in set(tokenize(txt)):
            df[tok] += 1

    # Keep tokens appearing in >= 2 docs
    candidates = [(tok, cnt) for tok, cnt in df.items() if cnt >= 2]
    candidates.sort(key=lambda x: (-x[1], x[0]))
    selected = candidates[:max_features]
    n_docs = len(texts)
    vocab = {tok: i for i, (tok, _) in enumerate(selected)}
    idf = [math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for _, cnt in selected]
    return vocab, idf


def vectorize_texts(texts: List[str], vocab: Dict[str, int], idf: List[float]) -> np.ndarray:
    n_docs = len(texts)
    n_vocab = len(vocab)
    n_dom = 16
    X = np.zeros((n_docs, n_vocab + n_dom), dtype=np.float64)

    for i, txt in enumerate(texts):
        tf = Counter(tokenize(txt))
        row_tfidf = np.zeros(n_vocab, dtype=np.float64)
        for tok, cnt in tf.items():
            idx = vocab.get(tok)
            if idx is not None:
                row_tfidf[idx] = (1.0 + math.log(cnt)) * idf[idx]
        norm = np.linalg.norm(row_tfidf)
        if norm > 0:
            row_tfidf /= norm
        X[i, :n_vocab] = row_tfidf
        X[i, n_vocab:] = np.array(extract_domain_features(txt), dtype=np.float64)
    return X


def train_and_evaluate(
    csv_path: str = "ml/data/industrial_safety_training_dataset.csv",
    model_out: str = "ml/models/calibrated_risk_model.json",
    report_out: str = "ml/results/risk_model_evaluation.md",
) -> Dict[str, Any]:
    rows = load_dataset(csv_path)
    train_rows, test_rows = stratified_split(rows, test_ratio=0.2, seed=42)

    train_texts = [r["incident_description"] for r in train_rows]
    test_texts = [r["incident_description"] for r in test_rows]

    vocab, idf = build_tfidf_vocab(train_texts, max_features=350)
    X_train = vectorize_texts(train_texts, vocab, idf)
    X_test = vectorize_texts(test_texts, vocab, idf)

    y_train = np.array([float(r["risk_score"]) for r in train_rows], dtype=np.float64)
    y_test = np.array([float(r["risk_score"]) for r in test_rows], dtype=np.float64)

    y_sif_train = np.array([1.0 if r["sif_precursor_classification"] == "YES" else 0.0 for r in train_rows], dtype=np.float64)
    y_sif_test = np.array([1.0 if r["sif_precursor_classification"] == "YES" else 0.0 for r in test_rows], dtype=np.float64)

    # 1. Ridge Regression for Risk Score: (X^T X + alpha I)^-1 X^T y (with bias)
    alpha = 0.25
    X_tr_b = np.hstack([X_train, np.ones((X_train.shape[0], 1))])
    X_te_b = np.hstack([X_test, np.ones((X_test.shape[0], 1))])
    reg = np.eye(X_tr_b.shape[1]) * alpha
    reg[-1, -1] = 0.0  # don't regularize bias
    w_ridge = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_train)

    pred_train = np.clip(X_tr_b @ w_ridge, 0.0, 100.0)
    pred_test = np.clip(X_te_b @ w_ridge, 0.0, 100.0)

    train_mae = float(np.mean(np.abs(pred_train - y_train)))
    test_mae = float(np.mean(np.abs(pred_test - y_test)))
    test_rmse = float(np.sqrt(np.mean((pred_test - y_test) ** 2)))
    ss_res = float(np.sum((y_test - pred_test) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    test_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    band_acc = float(np.mean([
        priority_from_score(p) == priority_from_score(t)
        for p, t in zip(pred_test, y_test)
    ]))

    # 2. L2-regularized Logistic Regression for SIF probability
    w_sif = np.zeros(X_tr_b.shape[1], dtype=np.float64)
    lr = 0.5
    l2 = 0.01
    for _ in range(400):
        logits = np.clip(X_tr_b @ w_sif, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (X_tr_b.T @ (probs - y_sif_train)) / len(y_sif_train)
        grad[:-1] += l2 * w_sif[:-1]
        w_sif -= lr * grad

    sif_probs_test = 1.0 / (1.0 + np.exp(-np.clip(X_te_b @ w_sif, -20.0, 20.0)))
    sif_preds_test = (sif_probs_test >= 0.5).astype(np.float64)
    tp = float(np.sum((sif_preds_test == 1) & (y_sif_test == 1)))
    fp = float(np.sum((sif_preds_test == 1) & (y_sif_test == 0)))
    fn = float(np.sum((sif_preds_test == 0) & (y_sif_test == 1)))
    sif_acc = float(np.mean(sif_preds_test == y_sif_test))
    sif_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    metrics = {
        "total_records": len(rows),
        "train_records": len(train_rows),
        "test_records": len(test_rows),
        "vocab_size": len(vocab),
        "train_mae": round(train_mae, 3),
        "test_mae": round(test_mae, 3),
        "test_rmse": round(test_rmse, 3),
        "test_r2": round(test_r2, 4),
        "priority_band_accuracy": round(band_acc, 4),
        "sif_accuracy": round(sif_acc, 4),
        "sif_f1": round(sif_f1, 4),
    }

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    with open(model_out, "w", encoding="utf-8") as f:
        json.dump({
            "model_version": "calibrated_industrial_risk_v2",
            "vocab": vocab,
            "idf": idf,
            "ridge_weights": w_ridge.tolist(),
            "sif_logistic_weights": w_sif.tolist(),
            "metrics": metrics,
        }, f, indent=2)

    os.makedirs(os.path.dirname(report_out), exist_ok=True)
    md = f"""# Industrial Safety Risk Model Evaluation Report

## Dataset Summary
- **Dataset:** `{csv_path}`
- **Total Records:** {metrics['total_records']} (balanced across 8 industries and 12 hazard categories)
- **Train / Test Split:** {metrics['train_records']} / {metrics['test_records']} (80/20 stratified by risk priority)
- **Feature Space:** {metrics['vocab_size']} TF-IDF unigrams/bigrams + 16 domain interaction features

## Held-Out Test Set Metrics
| Metric | Value |
| --- | --- |
| Train MAE (0–100) | {metrics['train_mae']} |
| Test MAE (0–100) | {metrics['test_mae']} |
| Test RMSE (0–100) | {metrics['test_rmse']} |
| Test R² | {metrics['test_r2']} |
| Priority Band Accuracy | {metrics['priority_band_accuracy'] * 100:.1f}% |
| SIF Precursor Accuracy | {metrics['sif_accuracy'] * 100:.1f}% |
| SIF Precursor F1 Score | {metrics['sif_f1']:.4f} |

## Priority Band Configuration
- `0–29`: Low
- `30–59`: Medium
- `60–84`: High
- `85–100`: Critical
"""
    with open(report_out, "w", encoding="utf-8") as f:
        f.write(md)

    print("Evaluation metrics:", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
