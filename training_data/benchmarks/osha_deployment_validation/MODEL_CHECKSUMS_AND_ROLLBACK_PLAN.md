# Model Checksums & OSHA-Only Rollback Plan

## 1. Verified SHA-256 Checksums & File Sizes
| Artifact | Relative Path | Size (Bytes) | SHA-256 |
| --- | --- | ---: | --- |
| `production_multi_source_json` | `training_data\models\multi_source_hazard_classifier.json` | 3,789,686 | `08a9d610386868e2eb098058a443161b3e15eb902f73791baf8383424cfe2b2e` |
| `osha_benchmark_test_csv` | `training_data\benchmarks\osha_hazard_phase1\osha_hazard_benchmark_test.csv` | 13,046,007 | `d86b79603a0f49bdd6a16d55f0ec0c43830d565d29495c32e2e382170c2dbe88` |
| `osha_cleaned_csv` | `ml\data\osha_real_industrial_safety.csv` | 86,402,481 | `0636461d67eb918075a6909ec43079d0a8bdfd76a7b9bd314935bf191a145950` |
| `osha_only_candidate_joblib` | `training_data\benchmarks\osha_hazard_phase1\candidate_model\multi_source_hazard_classifier_candidate.joblib` | 8,138,266 | `e2c26e02140b8806b31a104a4c284387dca980d50c6d0315b50c75b26b904b90` |
| `osha_only_candidate_json` | `training_data\benchmarks\osha_hazard_phase1\candidate_model\multi_source_hazard_classifier_candidate.json` | 3,987,921 | `758f73f2b8e32567c09367f3380779427e382cbcfc4cf435d873cbc57e89bcd2` |
| `hybrid_candidate_joblib` | `training_data\benchmarks\hybrid_osha_phase1\candidate_model\hybrid_hazard_classifier_candidate.joblib` | 8,138,166 | `0bd088c81f7fe8e387fe0ed30df79e8f3fee2f537e181daf44ed22640e803a41` |
| `hybrid_candidate_json` | `training_data\benchmarks\hybrid_osha_phase1\candidate_model\hybrid_hazard_classifier_candidate.json` | 3,987,723 | `ac92961ee92142791b232ff19f6dd643e17e376ffc4963dc9932345f359b7f34` |

## 2. Controlled OSHA-Only Deployment Procedure (When Explicitly Approved)
1. **Verify Baseline Unchanged:** Confirm `training_data/models/multi_source_hazard_classifier.json` matches SHA-256 `08a9d610386868e2eb098058a443161b3e15eb902f73791baf8383424cfe2b2e`.
2. **Archive Production Baseline (Zero-Loss Backup):**
   ```powershell
   Copy-Item training_data\models\multi_source_hazard_classifier.json training_data\models\multi_source_hazard_classifier.json.bak_multisource
   ```
3. **Note on `.json` vs `.joblib` Calibration Parity:**
   - `hybrid_hazard_classifier_candidate.joblib` (Calibrated LinearSVC) achieves **`0.8787` accuracy / `0.8360` Macro F1**.
   - `hybrid_hazard_classifier_candidate.json` (uncalibrated averaged linear weights matching `risk_assessment_service.py`) achieves **`0.8755` accuracy / `0.8339` Macro F1** (`97.17%` agreement with `.joblib`).
   - Because `risk_assessment_service.py` currently applies raw `softmax(coef @ vec + intercept)` without Platt sigmoid calibration parameters, either keep `.json` weights with this measured parity (still `+0.1312` Acc / `+0.2216` Macro F1 over production) OR update `risk_assessment_service.py` in a future deployment PR to apply Platt calibration slopes/intercepts.
4. **Controlled Activation Scope:** Only route OSHA-domain traffic to the candidate; keep non-OSHA (`MSHA`/`NRC`/`NOAA`/chemical-spill) feeds routed to `multi_source_hazard_classifier.json.bak_multisource`.

## 3. Immediate Rollback Plan (< 10 Seconds)
If accuracy, confidence calibration, or latency degrades in production:
```powershell
Copy-Item -Force training_data\models\multi_source_hazard_classifier.json.bak_multisource training_data\models\multi_source_hazard_classifier.json
```
Then verify SHA-256 equals `08a9d610386868e2eb098058a443161b3e15eb902f73791baf8383424cfe2b2e` and restart the FastAPI backend (`uvicorn backend.app.main:app`) to clear `_REAL_WORLD_NLP_CACHE` in `risk_assessment_service.py`.
