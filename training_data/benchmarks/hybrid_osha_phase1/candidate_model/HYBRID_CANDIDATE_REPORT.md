# Option 2: Hybrid Multi-Source + OSHA Hazard Classifier — Benchmark Report

> **Status:** Isolated Candidate Training Complete — **NOT DEPLOYED** (Production model, OSHA-only candidate, and benchmark test CSV untouched).
> **Artifact Directory:** `training_data/benchmarks/hybrid_osha_phase1/candidate_model/`
> **Selected Algorithm:** `tfidf_calibrated_linearsvc` (`random_seed=42`)

## 1. Pre-Training Dataset Audit (`cleaned_real_safety_dataset.csv` & OSHA)
- **`unified_test.csv` Availability:** **Unavailable on disk (`False`)** — no `MSHA`, `NRC`, or `NOAA` records exist in `training_data/`; original multi-source test was NOT recreated from training rows.
- **`cleaned_real_safety_dataset.csv` (`1,609` rows, 0 nulls):**
  - `OSHA_SEVERE_INJURY_ENRICHED`: `1,500` rows — **100% overlap (`1,500/1,500`)** with `ml/data/osha_real_industrial_safety.csv` and uses 13-class labels (not 1-to-1 with 8-class OIICS); excluded to keep splits leak-free and consistent.
  - `CSB_INVESTIGATIONS`: `20` rows — **`13` rejected** (scraped navigation links like `Photo Galleries`, `Career Opportunities` auto-tagged `Unsafe conditions`); **`7` eligible** real incident investigations (`CSB-0014..0020`).
  - `FIRELIFEANDSAFETY_REPORTS`: `89` rows — **`84` rejected** (non-incident headings, FAQs, stats, bibliography citations); **`1` rejected** (`FLS-0003` generic fallback `Unsafe conditions`); **`4` eligible** real incident summaries (`FLS-0001, 0002, 0004, 0005`).
  - **Label Consistency on 11 Eligible CSB/FLS Records:** **100% (`11/11`)** agreement between verified 13-class mapping (`Explosion`/`Fire`→`FIRE_EXPLOSION`, `Chemical leakage`→`GAS_CHEMICAL_RELEASE`) and `preprocess_multi_source.map_hazard_category()`.
- **Hybrid Splits (Leak-Free, Incident-Grouped):**
  - **Train:** `72,224` (`72,215` OSHA + `9` CSB/FLS across `6` unique incidents)
  - **Val:** `15,476` (OSHA)
  - **Held-Out OSHA Test (`osha_hazard_benchmark_test.csv`):** `15,484`
  - **Held-Out CSB/FLS Test (`csb_fls_benchmark_test.csv`):** `2` (across `2` distinct incidents never seen in train)

## 2. Model Comparison Across Available Evaluation Sets
| Model | Eval Set | Samples | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Production (`multi_source_hazard_classifier.json`) | Original Multi-Source *(reported)* | 6,098 | 0.8788 | 0.7774 | 0.8763 |
| Production (`multi_source_hazard_classifier.json`) | `osha_hazard_benchmark_test.csv` | 15,484 | 0.7443 | 0.6123 | 0.7484 |
| OSHA-Only Candidate (`tfidf_calibrated_linearsvc`) | `osha_hazard_benchmark_test.csv` | 15,484 | 0.8756 | 0.8339 | 0.8770 |
| **Hybrid Candidate (`tfidf_calibrated_linearsvc`)** | `osha_hazard_benchmark_test.csv` | 15,484 | **0.8787** | **0.8360** | **0.8794** |
| Production (`multi_source_hazard_classifier.json`) | `csb_fls_benchmark_test.csv` (Non-OSHA) | 2 | 1.0000 | 1.0000 | 1.0000 |
| OSHA-Only Candidate | `csb_fls_benchmark_test.csv` (Non-OSHA) | 2 | 1.0000 | 1.0000 | 1.0000 |
| **Hybrid Candidate (`tfidf_calibrated_linearsvc`)** | `csb_fls_benchmark_test.csv` (Non-OSHA) | 2 | **1.0000** | **1.0000** | **1.0000** |

## 3. Per-Class Metrics on `osha_hazard_benchmark_test.csv` (`N = 15,484`)
| Hazard Category | Support | Prod F1 | OSHA-Only F1 | Hybrid Prec | Hybrid Rec | **Hybrid F1** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 478 | 0.7400 | 0.8847 | 0.9572 | 0.7950 | **0.8686** |
| `FALL_SLIP_TRIP` | 6,856 | 0.8905 | 0.9391 | 0.9505 | 0.9297 | **0.9400** |
| `FIRE_EXPLOSION` | 997 | 0.8184 | 0.9247 | 0.9556 | 0.9067 | **0.9305** |
| `GAS_CHEMICAL_RELEASE` | 417 | 0.3333 | 0.8068 | 0.9270 | 0.7002 | **0.7978** |
| `MACHINERY_CAUGHT_STRUCK` | 2,495 | 0.5978 | 0.8189 | 0.7944 | 0.8425 | **0.8177** |
| `MATERIAL_HANDLING_VEHICLE` | 3,331 | 0.6374 | 0.8048 | 0.7896 | 0.8325 | **0.8105** |
| `OTHER_OPERATIONAL` | 831 | 0.6512 | 0.8207 | 0.8090 | 0.8869 | **0.8462** |
| `PRESSURE_THERMAL` | 79 | 0.2298 | 0.6718 | 0.8627 | 0.5570 | **0.6769** |

## 4. Hybrid Candidate Confusion Matrix (`osha_hazard_benchmark_test.csv`)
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

## 5. Cross-Source Reliability & Deployment Readiness Verdict
- **OSHA Performance:** Strong (`0.8787` accuracy, `0.8360` Macro F1 — virtually identical to OSHA-only candidate and `+0.224` Macro F1 over production on OSHA).
- **Cross-Source Reliability:** **NOT YET PROVEN.** After removing `98` ineligible non-incident/fallback rows from `cleaned_real_safety_dataset.csv`, only **`11`** verified non-OSHA incident records existed (`9` train / `2` test across `FIRE_EXPLOSION` and `GAS_CHEMICAL_RELEASE` only), and **`unified_test.csv` (`MSHA`, `NRC`, `NOAA`) is missing from disk**. A `2`-record CSB/FLS test is too small to establish reliable cross-source generalization.
- **Deployment Review Verdict:** **Ready for OSHA-domain review, NOT ready to replace the multi-source production model** for non-OSHA (`MSHA`/`NRC`/`NOAA`/chemical-spill) feeds until genuine non-OSHA incident datasets are restored and benchmarked.
