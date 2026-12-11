# Industrial Safety Risk Model Evaluation Report

## Dataset Summary
- **Dataset:** `ml/data/industrial_safety_training_dataset.csv`
- **Total Records:** 384 (balanced across 8 industries and 12 hazard categories)
- **Train / Test Split:** 307 / 77 (80/20 stratified by risk priority)
- **Feature Space:** 350 TF-IDF unigrams/bigrams + 16 domain interaction features

## Held-Out Test Set Metrics
| Metric | Value |
| --- | --- |
| Train MAE (0–100) | 1.526 |
| Test MAE (0–100) | 2.169 |
| Test RMSE (0–100) | 2.846 |
| Test R² | 0.9911 |
| Priority Band Accuracy | 94.8% |
| SIF Precursor Accuracy | 100.0% |
| SIF Precursor F1 Score | 1.0000 |

## Priority Band Configuration
- `0–29`: Low
- `30–59`: Medium
- `60–84`: High
- `85–100`: Critical
