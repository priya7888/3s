# Phase 1 Candidate 8-Class Hazard Model — Comparison Report

> **Status:** Candidate Training Complete — **NOT DEPLOYED** (All production models and datasets untouched).
> **Candidate Directory:** `training_data/benchmarks/osha_hazard_phase1/candidate_model/`
> **Selected Algorithm:** `tfidf_calibrated_linearsvc` (chosen on validation Macro F1; `random_seed=42`)

## 1. Reproducibility, Splits & Class Imbalance Audit
- **Source OSHA Dataset:** `ml/data/osha_real_industrial_safety.csv` (`sha256: 0636461d67eb9180...`)
- **Preserved Benchmark Test Set:** `osha_hazard_benchmark_test.csv` (`15,484` rows, `sha256: d86b79603a0f49bd...` verified unchanged)
- **Leak-Free Incident-Grouped Splits:** Train=`72,215`, Val=`15,476`, Test=`15,484` (grouped on `employer||date`, `0` `text_hash`/`UPA`/incident-group/existing-corpus leakage)
- **Class Imbalance (Train):** Max/Min ratio = **`70.9:1`** (`FALL_SLIP_TRIP`: `31,479` vs `PRESSURE_THERMAL`: `444`), mitigated via `class_weight='balanced'`.

| Hazard Class | Train Count | Train % | Val Count | Test Count |
| --- | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 2,330 | 3.23% | 513 | 478 |
| `FALL_SLIP_TRIP` | 31,479 | 43.59% | 6,688 | 6,856 |
| `FIRE_EXPLOSION` | 4,852 | 6.72% | 1,038 | 997 |
| `GAS_CHEMICAL_RELEASE` | 1,915 | 2.65% | 450 | 417 |
| `MACHINERY_CAUGHT_STRUCK` | 11,199 | 15.51% | 2,381 | 2,495 |
| `MATERIAL_HANDLING_VEHICLE` | 16,232 | 22.48% | 3,493 | 3,331 |
| `OTHER_OPERATIONAL` | 3,764 | 5.21% | 825 | 831 |
| `PRESSURE_THERMAL` | 444 | 0.61% | 88 | 79 |

## 2. Validation Model Selection (Unseen OSHA Val Split, `N = 15,476`)
| Candidate Algorithm | Fit Time (s) | Val Accuracy | Val Macro Precision | Val Macro Recall | Val Macro F1 | Val Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf_logreg` | 25.79 | 0.8608 | 0.8242 | 0.8205 | **0.8178** | 0.8632 |
| `tfidf_calibrated_linearsvc` *(Selected)* | 69.38 | 0.8761 | 0.8813 | 0.7898 | **0.8259** | 0.8763 |

## 3. Side-by-Side Comparison: Existing Model vs. New OSHA Candidate
| Model & Evaluation Condition | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Existing Multi-Source Model** *(Reported Original Multi-Source Test)* | 6,098 | 0.8788 | — | — | 0.7774 | 0.8763 |
| **Existing Multi-Source Model** → `osha_hazard_benchmark_test.csv` (8-Class) | 15,484 | 0.7443 | 0.6471 | 0.6054 | 0.6123 | 0.7484 |
| **New OSHA Candidate (`tfidf_calibrated_linearsvc`)** → `osha_hazard_benchmark_test.csv` (8-Class) | 15,484 | **0.8792** | **0.8802** | **0.8069** | **0.8362** | **0.8799** |
| **New OSHA Candidate (`tfidf_calibrated_linearsvc`)** → `osha_hazard_benchmark_test.csv` (7 Clear Classes) | 14,653 | **0.8788** | — | — | **0.8375** *(7 true)* | **0.8847** |

- **Delta on Identical `osha_hazard_benchmark_test.csv` (8-Class):** Accuracy **`+0.1349`**, Macro F1 **`+0.2239`**, Weighted F1 **`+0.1315`**.

## 4. Per-Class Performance Comparison on `osha_hazard_benchmark_test.csv` (`N = 15,484`)
| Hazard Category | Support | Existing Precision | Existing Recall | Existing F1 | Candidate Precision | Candidate Recall | Candidate F1 | F1 Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 478 | 0.7273 | 0.7531 | 0.7400 | 0.9572 | 0.7950 | **0.8686** | `+0.1286` |
| `FALL_SLIP_TRIP` | 6,856 | 0.9271 | 0.8566 | 0.8905 | 0.9509 | 0.9298 | **0.9403** | `+0.0498` |
| `FIRE_EXPLOSION` | 997 | 0.9135 | 0.7412 | 0.8184 | 0.9556 | 0.9057 | **0.9300** | `+0.1116` |
| `GAS_CHEMICAL_RELEASE` | 417 | 0.5124 | 0.2470 | 0.3333 | 0.9216 | 0.7050 | **0.7989** | `+0.4656` |
| `MACHINERY_CAUGHT_STRUCK` | 2,495 | 0.6141 | 0.5824 | 0.5978 | 0.7955 | 0.8437 | **0.8189** | `+0.2211` |
| `MATERIAL_HANDLING_VEHICLE` | 3,331 | 0.5551 | 0.7484 | 0.6374 | 0.7909 | 0.8334 | **0.8116** | `+0.1742` |
| `OTHER_OPERATIONAL` | 831 | 0.7544 | 0.5728 | 0.6512 | 0.8070 | 0.8857 | **0.8445** | `+0.1933` |
| `PRESSURE_THERMAL` | 79 | 0.1731 | 0.3418 | 0.2298 | 0.8627 | 0.5570 | **0.6769** | `+0.4471` |

## 5. Candidate Model Confusion Matrix on `osha_hazard_benchmark_test.csv` (8-Class)
| True \ Pred | ELEC | FALL | FIRE | GAS_CH | MACH | MAT_VH | OTHER | PRESS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 380 | 42 | 7 | 0 | 15 | 25 | 8 | 1 |
| `FALL_SLIP_TRIP` | 1 | 6,375 | 5 | 1 | 130 | 308 | 36 | 0 |
| `FIRE_EXPLOSION` | 9 | 26 | 903 | 15 | 13 | 16 | 12 | 3 |
| `GAS_CHEMICAL_RELEASE` | 3 | 41 | 8 | 294 | 13 | 42 | 13 | 3 |
| `MACHINERY_CAUGHT_STRUCK` | 1 | 45 | 7 | 1 | 2,105 | 294 | 42 | 0 |
| `MATERIAL_HANDLING_VEHICLE` | 3 | 127 | 9 | 2 | 353 | 2,776 | 61 | 0 |
| `OTHER_OPERATIONAL` | 0 | 32 | 3 | 6 | 14 | 40 | 736 | 0 |
| `PRESSURE_THERMAL` | 0 | 16 | 3 | 0 | 3 | 9 | 4 | 44 |

## 6. Important Scope Note Before Deployment Decision
- The existing `multi_source_hazard_classifier.json` was trained on `MSHA + NRC + NOAA + CSB + OSHA_ENRICHED` (`60.9%` `GAS_CHEMICAL_RELEASE` in its test set), whereas this isolated candidate was trained **solely on real OSHA Severe Injury records** (`train=72,215`, `val=15,476`).
- Note that `unified_test.csv` from the original multi-source split is not present on disk, so cross-domain evaluation on MSHA/NRC/NOAA was not re-run here; if production serves non-OSHA oil-and-gas/chemical-spill feeds alongside OSHA reports, a **hybrid balanced multi-source + OSHA** retrain should be considered vs deploying an OSHA-only model.
