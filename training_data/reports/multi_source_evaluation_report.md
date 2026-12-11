# Multi-Source NLP Hazard Classifier Evaluation Report

- **Selected Model:** `tfidf_calibrated_linearsvc`
- **Model Artifact:** `C:\Users\Dell\yagnabotta\training_data\models\multi_source_hazard_classifier.joblib`
- **Split Sizes (Leak-Free):** Train=28,495, Val=6,140, Test=6,098
- **Test Accuracy:** 0.8788
- **Test Macro F1:** 0.7774
- **Test Weighted F1:** 0.8763

## Validation Comparison

| Model | Val Accuracy | Val Macro F1 |
|---|---:|---:|
| `tfidf_logreg` | 0.8550 | 0.7578 |
| `tfidf_calibrated_linearsvc` | 0.8803 | 0.7760 |

## Held-Out Test Per-Class Metrics

| Hazard Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `ELECTRICAL` | 0.8743 | 0.7500 | 0.8074 | 204 |
| `FALL_SLIP_TRIP` | 0.7515 | 0.7560 | 0.7538 | 332 |
| `FIRE_EXPLOSION` | 0.9286 | 0.8228 | 0.8725 | 553 |
| `GAS_CHEMICAL_RELEASE` | 0.9345 | 0.9752 | 0.9544 | 3,713 |
| `MACHINERY_CAUGHT_STRUCK` | 0.7469 | 0.6958 | 0.7205 | 263 |
| `MATERIAL_HANDLING_VEHICLE` | 0.6686 | 0.5876 | 0.6255 | 388 |
| `OTHER_OPERATIONAL` | 0.7106 | 0.7009 | 0.7057 | 438 |
| `PRESSURE_THERMAL` | 0.7816 | 0.7778 | 0.7797 | 207 |