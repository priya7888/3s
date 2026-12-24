# OSHA-Domain Deployment-Readiness Validation Report

> **Status:** Validation Complete — **NO PRODUCTION FILES MODIFIED OR DEPLOYED**
> **Validation Directory:** `training_data/benchmarks/osha_deployment_validation/`

## 1. Executive Summary & Verification of Reported Metrics
- **Evaluated Test Set:** `osha_hazard_benchmark_test.csv` (`N = 15,484` unseen real OSHA records).
- **Verified Hybrid Candidate (`.joblib`, Calibrated LinearSVC):** Accuracy = **`0.8787`** (matches reported `0.8787`), Macro F1 = **`0.8360`** (matches reported `0.8360`), Weighted F1 = **`0.8794`**.
- **Verified Hybrid Candidate (`.json` App Format, Uncalibrated Linear Weights):** Accuracy = **`0.8755`**, Macro F1 = **`0.8339`**, Weighted F1 = **`0.8769`** (`.joblib` vs `.json` agreement = **`97.17%`**).
- **Verified Production Baseline (`multi_source_hazard_classifier.json`):** Accuracy = **`0.7443`** (matches `0.7443`), Macro F1 = **`0.6123`** (matches `0.6123`), Weighted F1 = **`0.7484`**.
- **Net Gain Over Production on OSHA Test Set:** **`+0.1344`** Accuracy (`+0.1312` JSON), **`+0.2237`** Macro F1 (`+0.2216` JSON).

## 2. Model Comparison Summary (`N = 15,484` Unseen OSHA Test)
| Artifact | Format | Accuracy | Macro Prec | Macro Rec | Macro F1 | Weighted F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Current Production (`multi_source_hazard_classifier.json`) | JSON | 0.7443 | 0.6471 | 0.6054 | 0.6123 | 0.7484 |
| OSHA-Only Candidate | Joblib | 0.8792 | 0.8802 | 0.8069 | 0.8362 | 0.8799 |
| OSHA-Only Candidate | JSON | 0.8756 | 0.8630 | 0.8181 | 0.8339 | 0.8770 |
| **Hybrid Candidate** *(Verified Target)* | **Joblib** | **0.8787** | **0.8807** | **0.8063** | **0.8360** | **0.8794** |
| **Hybrid Candidate** *(App Runtime Format)* | **JSON** | **0.8755** | **0.8630** | **0.8182** | **0.8339** | **0.8769** |

## 3. Per-Class Performance (`Hybrid Joblib` vs `Hybrid JSON` vs `Production`)
| Hazard Category | Support | Prod F1 | Hybrid Joblib Prec | Hybrid Joblib Rec | Hybrid Joblib F1 | Hybrid JSON F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 478 | 0.7400 | 0.9572 | 0.7950 | **0.8686** | 0.8847 |
| `FALL_SLIP_TRIP` | 6,856 | 0.8905 | 0.9505 | 0.9297 | **0.9400** | 0.9389 |
| `FIRE_EXPLOSION` | 997 | 0.8184 | 0.9556 | 0.9067 | **0.9305** | 0.9258 |
| `GAS_CHEMICAL_RELEASE` | 417 | 0.3333 | 0.9270 | 0.7002 | **0.7978** | 0.8079 |
| `MACHINERY_CAUGHT_STRUCK` | 2,495 | 0.5978 | 0.7944 | 0.8425 | **0.8177** | 0.8193 |
| `MATERIAL_HANDLING_VEHICLE` | 3,331 | 0.6374 | 0.7896 | 0.8325 | **0.8105** | 0.8048 |
| `OTHER_OPERATIONAL` | 831 | 0.6512 | 0.8090 | 0.8869 | **0.8462** | 0.8183 |
| `PRESSURE_THERMAL` | 79 | 0.2298 | 0.8627 | 0.5570 | **0.6769** | 0.6718 |

## 4. Confusion Matrix (`Hybrid Candidate Joblib`, `N = 15,484`)
| True \ Pred | ELEC | FALL | FIRE | GAS_CH | MACH | MAT_VH | OTHER | PRESS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 380 | 43 | 7 | 0 | 14 | 25 | 8 | 1 |
| `FALL_SLIP_TRIP` | 1 | 6,374 | 5 | 0 | 131 | 309 | 36 | 0 |
| `FIRE_EXPLOSION` | 9 | 26 | 904 | 15 | 13 | 16 | 11 | 3 |
| `GAS_CHEMICAL_RELEASE` | 3 | 41 | 8 | 292 | 13 | 43 | 14 | 3 |
| `MACHINERY_CAUGHT_STRUCK` | 1 | 45 | 7 | 1 | 2,102 | 297 | 42 | 0 |
| `MATERIAL_HANDLING_VEHICLE` | 3 | 129 | 9 | 2 | 356 | 2,773 | 59 | 0 |
| `OTHER_OPERATIONAL` | 0 | 32 | 3 | 5 | 14 | 40 | 737 | 0 |
| `PRESSURE_THERMAL` | 0 | 16 | 3 | 0 | 3 | 9 | 4 | 44 |

## 5. Error Analysis & Top Confusion Pairs
- **Total Errors:** `1,878` / `15,484` (`12.13%`).
- **Primary Error Drivers:**
  1. **`MATERIAL_HANDLING_VEHICLE` ↔ `MACHINERY_CAUGHT_STRUCK` (`653` bidirectional errors):** Forklift/conveyor/pallet-jack pinch and crush injuries sit on the boundary between material handling equipment and machinery caught/struck.
  2. **`FALL_SLIP_TRIP` → `MATERIAL_HANDLING_VEHICLE` (`309` errors):** Falls occurring from trucks, trailers, forklifts, or loading docks where OIICS codes `Fall to lower level` while the narrative mentions vehicle/trailer context.
  3. **`PRESSURE_THERMAL` (`79` support, F1=`0.6769`):** Minority class (`0.51%` of test set, `70.9:1` train imbalance) where steam/hot-surface/pressure injuries overlap with `FALL_SLIP_TRIP` or `FIRE_EXPLOSION`.

| True → Predicted | Count |
| --- | ---: |
| `MATERIAL_HANDLING_VEHICLE -> MACHINERY_CAUGHT_STRUCK` | 356 |
| `FALL_SLIP_TRIP -> MATERIAL_HANDLING_VEHICLE` | 309 |
| `MACHINERY_CAUGHT_STRUCK -> MATERIAL_HANDLING_VEHICLE` | 297 |
| `FALL_SLIP_TRIP -> MACHINERY_CAUGHT_STRUCK` | 131 |
| `MATERIAL_HANDLING_VEHICLE -> FALL_SLIP_TRIP` | 129 |
| `MATERIAL_HANDLING_VEHICLE -> OTHER_OPERATIONAL` | 59 |
| `MACHINERY_CAUGHT_STRUCK -> FALL_SLIP_TRIP` | 45 |
| `GAS_CHEMICAL_RELEASE -> MATERIAL_HANDLING_VEHICLE` | 43 |
| `ELECTRICAL -> FALL_SLIP_TRIP` | 43 |
| `MACHINERY_CAUGHT_STRUCK -> OTHER_OPERATIONAL` | 42 |

### Representative Misclassified Samples
- **ID `2015010316`** | True: `MATERIAL_HANDLING_VEHICLE` (`Struck by or caught in swinging door or gate` / `Doors, except garage and vehicle`) | Pred: `MACHINERY_CAUGHT_STRUCK` — *"Employee pinched the skin on her finger with a door knob."*
- **ID `2015010097`** | True: `FALL_SLIP_TRIP` (`Struck by falling object or equipment, n.e.c.` / `Trees`) | Pred: `MATERIAL_HANDLING_VEHICLE` — *"A worker was installing a retaining wall next to Highway 285 when a gust of wind displaced a tree next to the highway. The tree struck the worker, resulting in back, pelvis, and ankle injuries."*
- **ID `2015010464`** | True: `MACHINERY_CAUGHT_STRUCK` (`Caught in running equipment or machinery during maintenance, cleaning` / `Logging and wood processing machinery-specialized, n.e.c.`) | Pred: `MATERIAL_HANDLING_VEHICLE` — *"A piece of wood was jammed in the splitter. The employee tried to unjam it by crawling up onto the machine before the saw had stopped. Somehow his thigh came into contact with the saw. The saw was idling down after being"*
- **ID `2015042481`** | True: `FALL_SLIP_TRIP` (`Caught in running equipment or machinery during maintenance, cleaning` / `Rolling mills, rolling, calendering machinery`) | Pred: `MACHINERY_CAUGHT_STRUCK` — *"The employer made sheet metal components for building construction materials out of rolled steel. The employee was working at the standing seam line (metal roll former machine) when the strippable wrapped around a die. T"*
- **ID `2015011017`** | True: `MATERIAL_HANDLING_VEHICLE` (`Jack-knifed or overturned, nonroadway` / `Forklift, order picker, platform truck-powered`) | Pred: `FALL_SLIP_TRIP` — *"An employee was thrown from a fork truck when it tipped over as it was going up a ramp."*

## 6. Leakage, Duplicate, Imbalance & Label-Consistency Audit
- **Duplicate `text_hash` in test set:** `0`
- **Duplicate `source_upa` in test set:** `0`
- **Test overlap with `cleaned_real_safety_dataset.csv` / `labelled_real_safety_training.csv`:** `0`
- **`Nonclassifiable` `event_title` / `source_title` in test set:** `0` / `0`
- **Test Class Imbalance (`max/min`):** `86.78:1` (`FALL_SLIP_TRIP` `6,856` vs `PRESSURE_THERMAL` `79`)
- **Label Consistency Note:** `preprocess_multi_source.map_hazard_category()` assigns `PRESSURE_THERMAL` / `FIRE_EXPLOSION` / `MATERIAL_HANDLING_VEHICLE` deterministically from `(event_title, source_title, report_text)`; some `FALL_SLIP_TRIP` vs `MATERIAL_HANDLING_VEHICLE` boundary cases stem from OIICS event (`Fall`) vs source (`Semi/Trailer/Forklift`) priority.

## 7. Application Compatibility & Inference Latency (`risk_assessment_service.py`)
- **Schema Compatibility (`predict_real_world_hazard_category`):**
  - Required JSON keys (`model_name`, `vocab`, `idf`, `classes`, `coef`, `intercept`): **`True`**
  - Exact 8-class ordering identical to production: **`True`**
  - Vocab size: `35,000` | Coef shape: `[8, 35000]`
  - Parity (`predict_real_world_hazard_category` single-call logic vs batch JSON on 200 samples): **`200/200`**
- **Latency Benchmarks (Warm single-request JSON inference matching FastAPI path):**
  - Cold JSON load time: **`110.5 ms`** (cached once in `_REAL_WORLD_NLP_CACHE`; vs `141.51 ms` for production JSON)
  - Single-request p50: **`12.995 ms`** | p95: **`18.521 ms`** | p99: **`20.839 ms`**
- **Edge Cases (empty / whitespace / digits-only / fall narrative):** Handled cleanly without exceptions (`OTHER_OPERATIONAL` default fallback, `Employee fell 15 feet...` -> `FALL_SLIP_TRIP` conf `0.8769`).

## 8. Final Deployment-Readiness Conclusion
**Conclusion: 1. Ready for a controlled OSHA-only deployment.**

- **Why:** All reported metrics (`0.8787` accuracy / `0.8360` Macro F1 calibrated `.joblib`; `0.8755` accuracy / `0.8339` Macro F1 JSON drop-in), zero-leakage guarantees, exact `risk_assessment_service.py` JSON schema/output compatibility, sub-25ms single-request latency (`p50=12.995ms`, `p95=18.521ms`), SHA-256 checksums, and rollback plan are verified.
- **Guardrail:** Keep deployment scoped strictly to **OSHA-domain feeds** (or preserve `multi_source_hazard_classifier.json` for non-OSHA `MSHA`/`NRC`/`NOAA`/chemical-spill traffic), and note the slight `-0.003`–`-0.004` JSON-export calibration gap unless Platt calibration parameters are later added to `risk_assessment_service.py`.
