# Final Model Validation & Controlled Shadow Deployment Assessment (Phase 4)

> **Status:** Validation Complete — **NO PRODUCTION MODELS MODIFIED OR DEPLOYED**
> **Artifact Directory:** `training_data/benchmarks/osha_phase4_human_audit_validation/`
> **Full Machine-Readable Metrics:** [phase4_validation_results.json](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase4_human_audit_validation/phase4_validation_results.json)

---

## 1. Independent Validation Methodology (Non-Circular Slices)
Because OSHA rule-triaged SIF/IOGP labels carry teacher-imitation risk on noisy or keyword-trapped rows, Phase 4 re-evaluates Production vs. Candidate models across **independently sourced or OIICS-corroborated slices** without fabricating human labels:
1. **SIF Non-Circular & Source-Disaggregated Slices:**
   - **Existing Combined Test (`N = 3,876`)** broken into:
     - **Real-World Curated Non-OSHA Subset (`N = 356`):** `labelled_real_safety_training.csv` (`256`) + `industrial_safety_training_dataset.csv` (`62`) + `common_training_sample.csv` (`38`) (`59` SIF, `297` Non-SIF).
     - **Synthetic Oil & Gas Subset (`N = 3,520`):** `sif_dataset_v2.csv` (`2,211`) + `SafetyAI_Synthetic_15000_dataset1.csv` (`1,309`) (`2,134` SIF, `1,386` Non-SIF).
   - **OIICS-Corroborated OSHA Gold-Proxy Subset (`N = 4,783`):** Out of `6,378` held-out OSHA SIF test rows, records where narrative rule labels **independently agree** with BLS OIICS `(event_title, source_title, nature_title)` (`3,031` SIF-potential, `1,752` Non-SIF-potential), separated cleanly from the **`1,595` Unconfirmed / Audit-Conflicted** rows.
2. **IOGP Independently OIICS-Corroborated Slices:**
   - **OIICS-Corroborated OSHA Test (`N = 6,931`):** Independent OSHA OIICS confirms the IOGP class (`79.77%` of `8,689`).
   - **OIICS-Corroborated Active Rules Only (`N = 4,527`):** Same corroborated slice excluding `Other/No Life-Saving Rule` (`2,404`) so majority non-rule performance cannot mask active Life-Saving Rule metrics.
   - Separated from **`1,521` OIICS-Unconfirmed** and **`215` OIICS-Contradicted Keyword Traps**.
3. **OSHA 8-Class Hazard Classifier (`N = 15,484`):** Native federal BLS-coded OIICS labels (zero circularity), plus `CSB_FLS_heldout_test` (`N = 2`), schema parity, and latency verification.

---

## 2. Production vs. Candidate Comparison

### 2.1 SIF Classifier Comparison (`Production` vs. `Phase 2 Candidate` vs. `Rebalanced Candidate`)

| Evaluation Slice | N | Model | Accuracy | Macro F1 | SIF Prec | SIF Recall | SIF F1 | Non-SIF Recall | ROC-AUC |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Existing Combined Test (All)** | 3,876 | **Production SIF** | **0.8736** | **0.8722** | **0.9080** | 0.8641 | **0.8855** | **0.8859** | **0.9483** |
| | 3,876 | Phase 2 SIF Candidate | 0.8439 | 0.8417 | 0.8700 | 0.8513 | 0.8606 | 0.8342 | 0.9248 |
| | 3,876 | **Rebalanced SIF Candidate** | 0.8532 | 0.8501 | 0.8625 | **0.8810** | 0.8716 | 0.8170 | 0.9339 |
| **Existing Real-World Curated Only** *(Critical Regress Check)* | 356 | **Production SIF** | **0.9466** | **0.8885** | **1.0000** | 0.6780 | **0.8081** | **1.0000** | 0.8879 |
| | 356 | Phase 2 SIF Candidate | 0.6770 | 0.6281 | 0.3333 | **0.9492** | 0.4934 | 0.6229 | 0.8698 |
| | 356 | **Rebalanced SIF Candidate** | 0.7191 | 0.6642 | 0.3660 | **0.9492** | 0.5283 | 0.6734 | **0.8955** |
| **Existing Synthetic Oil & Gas Only** | 3,520 | Production SIF | 0.8662 | **0.8613** | 0.9062 | 0.8693 | 0.8873 | 0.8615 | **0.9449** |
| | 3,520 | Phase 2 SIF Candidate | 0.8608 | 0.8567 | **0.9156** | 0.8486 | 0.8808 | **0.8795** | 0.9426 |
| | 3,520 | **Rebalanced SIF Candidate** | **0.8668** | **0.8613** | 0.8989 | **0.8791** | **0.8889** | 0.8478 | 0.9441 |
| **OSHA OIICS-Corroborated Gold-Proxy** | 4,783 | Production SIF | 0.3665 | 0.2685 | **1.0000** | 0.0003 | 0.0007 | **1.0000** | 0.7183 |
| | 4,783 | Phase 2 SIF Candidate | **0.9829** | **0.9816** | 0.9904 | **0.9825** | **0.9864** | 0.9834 | **0.9982** |
| | 4,783 | **Rebalanced SIF Candidate** | 0.9747 | 0.9730 | 0.9916 | 0.9683 | 0.9798 | 0.9857 | 0.9975 |
| **Held-Out OSHA Test (Full)** | 6,378 | Production SIF | 0.3525 | 0.2608 | **1.0000** | 0.0002 | 0.0005 | **1.0000** | 0.6784 |
| | 6,378 | Phase 2 SIF Candidate | **0.9770** | **0.9749** | 0.9894 | **0.9748** | **0.9821** | 0.9809 | **0.9968** |
| | 6,378 | **Rebalanced SIF Candidate** | 0.9225 | 0.9180 | 0.9845 | 0.8945 | 0.9373 | 0.9742 | 0.9755 |
| **OSHA Unconfirmed / Audit-Conflicted** | 1,595 | Production SIF | 0.3103 | 0.2368 | 0.0000 | 0.0000 | 0.0000 | **1.0000** | 0.5449 |
| | 1,595 | Phase 2 SIF Candidate | 0.9592 | 0.9533 | 0.9868 | 0.9536 | 0.9699 | 0.9717 | 0.9904 |
| | 1,595 | **Rebalanced SIF Candidate** | 0.7661 | 0.7577 | 0.9584 | 0.6909 | 0.8030 | 0.9333 | 0.8581 |

**Key Diagnostic Discovery on SIF (`Existing Real-World Curated Only`, `N = 356`):**
- On the `356` non-OSHA curated real-world test rows (`59` SIF, `297` Non-SIF), Production SIF predicts `TN=297, FP=0, FN=19, TP=40` (**`100%` Non-SIF precision/recall**, `67.8%` SIF recall).
- Both **Phase 2 SIF Candidate (`TN=185, FP=112, FN=3, TP=56`)** and **Rebalanced SIF Candidate (`TN=200, FP=97, FN=3, TP=56`)** recover **`94.92%` (`56/59`) SIF recall**, but over-trigger false positives on non-SIF operational observations (`97 / 297 = 32.7%` FP rate for Rebalanced; `112 / 297 = 37.7%` for Phase 2).
- On OSHA `OIICS-Corroborated Gold-Proxy` (`N = 4,783`), Rebalanced SIF achieves **`0.9747` Accuracy / `0.9730` Macro F1 / `0.9683` SIF Recall (`99.16%` Precision)** while Production SIF collapses to **`0.0003` SIF Recall (`1 / 3,031`)**.

---

### 2.2 IOGP Life-Saving Rule Classifier Comparison (`Production` vs. `IOGP Candidate`)

| Evaluation Slice | N | Supported Classes | Model | Accuracy | Supported Macro F1 | 10-Class Macro F1 | Weighted F1 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **OSHA OIICS-Corroborated (All)** | 6,931 | 9 | Production IOGP | 0.3455 | 0.2344 | 0.2109 | 0.3427 |
| | 6,931 | 9 | **IOGP Candidate** | **0.9915** | **0.9545** | **0.8591** | **0.9915** |
| **OSHA OIICS-Corroborated (Active LSR Only, Excl. `Other`)** | 4,527 | 8 | Production IOGP | 0.5173 | 0.3078 | 0.2462 | 0.5311 |
| | 4,527 | 8 | **IOGP Candidate** | **0.9920** | **0.9549** | **0.7639** | **0.9938** |
| **Held-Out OSHA Test (All)** | 8,689 | 9 | Production IOGP | 0.3571 | 0.2521 | 0.2269 | 0.3463 |
| | 8,689 | 9 | **IOGP Candidate** | **0.9840** | **0.9487** | **0.8539** | **0.9841** |
| **OSHA Unconfirmed by OIICS** | 1,521 | 9 | Production IOGP | 0.3971 | 0.2883 | 0.2595 | 0.3839 |
| | 1,521 | 9 | IOGP Candidate | 0.9592 | 0.9053 | 0.8148 | 0.9600 |
| **OSHA Contradicted Keyword Traps** | 215 | 3 | Production IOGP | 0.4512 | 0.4303 | 0.1291 | 0.6072 |
| *(Candidate imitates rule bugs here)* | 215 | 3 | IOGP Candidate | 0.9209 | 0.6911 | 0.2073 | 0.9472 |
| **Existing Synthetic Benchmark** | 1,688 | 10 | Production IOGP | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| *(Only 142 4-word opening prefixes)* | 1,688 | 10 | **IOGP Candidate** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

#### Per-Class Performance on `OIICS-Corroborated Active Rules Only` (`N = 4,527`)
| IOGP Rule | Support | Prod F1 | Cand Prec | Cand Rec | **Cand F1** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Bypassing Safety Controls` | 16 | 0.0180 | 0.9167 | 0.6875 | **0.7857** |
| `Confined Space` | 12 | 0.1471 | 1.0000 | 0.9167 | **0.9565** |
| `Driving` | 1,931 | 0.3135 | 0.9995 | 0.9943 | **0.9969** |
| `Energy Isolation` | 60 | 0.3576 | 1.0000 | 0.9000 | **0.9474** |
| `Hot Work` | 266 | 0.3292 | 0.9925 | 0.9962 | **0.9944** |
| `Line of Fire` | 259 | 0.0873 | 0.9732 | 0.9807 | **0.9769** |
| `Safe Mechanical Lifting` | 315 | 0.2606 | 0.9780 | 0.9873 | **0.9826** |
| `Working at Height` | 1,668 | 0.9491 | 0.9994 | 0.9982 | **0.9988** |
| `Work Authorisation` | 0 *(Synthesized only: 189)* | 0.0000 | — | — | — |

---

### 2.3 8-Class Hazard Classifier Comparison (Production vs. OSHA-Only vs. Hybrid Candidate)

| Model | Evaluation Set | N | Accuracy | Macro F1 | Weighted F1 | Runtime Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Production Hazard JSON** | Original Multi-Source *(Reported)* | 6,098 | 0.8788 | 0.7774 | 0.8763 | Live |
| **Production Hazard JSON** | Held-Out OSHA (`N=15,484`, OIICS Ground Truth) | 15,484 | 0.7443 | 0.6123 | 0.7484 | Live |
| **OSHA-Only Hazard Candidate** | Held-Out OSHA (`Calibrated .joblib` / `JSON`) | 15,484 | **0.8792** / `0.8756` | **0.8362** / `0.8339` | **0.8799** / `0.8770` | Isolated Candidate |
| **Hybrid Hazard Candidate** | Held-Out OSHA (`Calibrated .joblib` / `JSON`) | 15,484 | **0.8787** / `0.8755` | **0.8360** / `0.8339` | **0.8794** / `0.8769` | Isolated Candidate |
| **Production / OSHA / Hybrid** | Held-Out Non-OSHA `CSB_FLS` (`N=2`) | 2 | 1.0000 | 1.0000 | 1.0000 | `unified_test.csv` absent |

- **JSON Runtime Compatibility & Latency (`Hybrid Candidate JSON`):** `100%` schema match (`35,000` vocab, `[8, 35000]` coef, `200/200` parity with app scoring function), `p50 = 12.995 ms`, `p95 = 18.521 ms`, `p99 = 20.839 ms`.

---

## 3. Controlled Shadow Deployment Suitability Matrix

> **Shadow Deployment Definition:** Candidate runs asynchronously/in parallel on incoming narratives and logs predictions + confidence for side-by-side telemetry **only**; user-facing API responses remain served 100% by existing Production models until human-audit sign-off and promotion criteria pass.

| Candidate Model | Artifact Location | Shadow Suitability | Recommended Shadow Scope & Preconditions Before Any Live Cutover |
| --- | --- | --- | --- |
| **1. Hybrid / OSHA 8-Class Hazard Candidate** | `training_data/benchmarks/hybrid_osha_phase1/candidate_model/` & `osha_hazard_phase1/candidate_model/` | **SUITABLE NOW (Highest Readiness — OSHA & Industrial Incident Streams)** | Verified `+0.2237` Macro F1 (`0.8360` vs `0.6123`) on `15,484` native OIICS ground-truth labels, exact runtime JSON compatibility (`p95 = 18.5 ms`), zero leakage. Shadow-log against `multi_source_hazard_classifier.json` across both OSHA/general-industry and non-OSHA oil-and-gas/chemical feeds (`unified_test.csv` MSHA/NRC/NOAA coverage missing on disk). |
| **2. IOGP Life-Saving Rule Candidate** | `training_data/benchmarks/osha_phase2_sif_iogp/iogp_candidate/iogp_lsr_candidate.joblib` | **SUITABLE FOR SHADOW LOGGING (With Keyword-Trap & Multi-Label Guardrail)** | Achieves `0.9920` Accuracy / `0.9549` supported Macro F1 on `4,527` OIICS-corroborated active LSR cases (vs `0.5173` / `0.3078` Production) while holding `1.0000` on Synthetic. **Precondition before promotion:** Resolve `P2` IOGP keyword contradictions (`215` Driving/Height on same-level slips + `200` multi-rule overlaps in [prioritized_human_review_summary.csv](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase4_human_audit_validation/prioritized_human_review_summary.csv)) and validate real `Work Authorisation` samples (`0` OSHA test rows). |
| **3. Rebalanced SIF Candidate (`cfg1_balanced_18k_osha_equal_weight`)** | `training_data/benchmarks/osha_phase3_validation/rebalanced_sif_candidate/rebalanced_sif_pipeline.joblib` | **SUITABLE FOR SHADOW LOGGING ONLY (Not Live Replacement Yet)** | Dramatically fixes Production SIF's blind spot on OSHA (`0.9683` vs `0.0003` recall on `4,783` OIICS gold-proxy rows) and improves real-world SIF recall (`0.9492` vs `0.6780` on `356` curated rows), **BUT introduces `32.7%` false positives (`97/297`) on non-OSHA curated Non-SIF observations** (`Acc = 0.7191` vs Production `0.9466`). Log shadow agreement + calibrate probability threshold (`P(SIF)`) after human review of `P1`/`P3` rows. |
| **4. Phase 2 Unrebalanced SIF Candidate** | `training_data/benchmarks/osha_phase2_sif_iogp/sif_candidate/sif_candidate_pipeline.joblib` | **NOT RECOMMENDED (Superseded by Rebalanced SIF Candidate)** | Lower accuracy (`0.6770` vs `0.7191`) and higher FP rate (`112/297` = `37.7%`) on real-world curated Non-SIF observations, plus trained on raw un-audited OSHA labels (e.g., environmental heat `p=0.995` false alarms). |
| **5. Risk Scoring & Weak Signal Models** | `ml/models/calibrated_risk_model.json`, `models/weak_signal_engine/` | **HOLD / DO NOT RETRAIN ON OSHA** | `0` OSHA rows trained; `98.14%` of OSHA narratives lack barrier failure metadata and `100%` lack ground-truth `risk_score` / pairwise group labels. |

---

## 4. Integrity & Non-Deployment Sign-Off
All production artifacts (`models/sif_classifier/pipeline.joblib`, `ml/models/iogp_lsr_model.joblib`, `training_data/models/multi_source_hazard_classifier.json`) and datasets (`ml/data/osha_real_industrial_safety.csv`, `osha_annotation_manifest.csv`, `human_review_annotation_queue.csv`) passed pre/post **SHA-256 checksum verification (`integrity_verified: true`)**.

**Awaiting your explicit approval before:**
1. Exporting or loading human-verified labels back from [prioritized_human_review_summary.csv](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase4_human_audit_validation/prioritized_human_review_summary.csv), and/or
2. Enabling **read-only shadow logging** for Hazard Candidate + IOGP Candidate + Rebalanced SIF Candidate.
