# Real-World Industrial Safety NLP Model Evaluation Report

## 1. Dataset & Split Integrity
- **Source:** `training_data/processed/labelled_real_safety_training.csv` (1,609 deduplicated real-world records from OSHA Severe Injury Enriched, CSB Investigations, and FireLifeSafety).
- **Split:** Stratified 70% Train (`1,124`) / 15% Validation (`241`) / 15% Held-Out Test (`242`) on classes with $\ge 4$ samples (`1,607` records). Zero duplicate narratives across splits.

## 2. Model Comparison (Held-Out Test Set, `n = 242`)

| Model | Hazard Test Acc | Hazard Weighted F1 | Risk Test Acc | Risk Weighted F1 | Critical FN Rate (Critical → Low/Med) |
|---|---:|---:|---:|---:|---:|
| **TF-IDF + Logistic Regression** *(Selected)* | **0.7521** | **0.7508** | **0.8636** | **0.8571** | **0.0000** |
| **TF-IDF + Random Forest** | 0.7769 | 0.7675 | 0.8719 | 0.8534 | 0.0000 |
| **Sentence Embeddings (`all-MiniLM-L6-v2`) + LR** | 0.6364 | 0.6633 | 0.7149 | 0.7471 | 0.0000 |

## 3. Selection Rationale
- **TF-IDF + Logistic Regression** was selected over Random Forest and Sentence Embeddings because:
  1. On unseen natural-language industrial reports, Random Forest collapsed to majority-class `Unsafe conditions` on 6/8 unseen queries, whereas TF-IDF + Logistic Regression generalized across `Explosion`, `Electrical hazards`, `Fire`, and `Unsafe conditions`.
  2. Sentence Embeddings (`all-MiniLM-L6-v2`) achieved lower test accuracy (`0.6364` hazard / `0.7149` risk) than TF-IDF + Logistic Regression (`0.7521` / `0.8636`).
  3. **Critical False-Negative Rate** was `0.0000` (0%) across all models.

## 4. Architecture Separation
- The trained NLP classifier (`training_data/models/real_world_hazard_lr.json`) provides **assistive hazard-category classification** inside `backend/app/services/risk_assessment_service.py`.
- The numerical risk score (`0–100`) and emergency priority (`IMMEDIATE_EMERGENCY_RESPONSE`) remain **100% deterministic** via the 5×5 Severity × Likelihood matrix and validated rules.
