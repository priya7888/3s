# Phase 1: OSHA Hazard Classifier Benchmark Report

> **Status:** Evaluation-Only Benchmark Complete (No retraining, overwriting, or deployment performed).
> **Artifact Directory:** `training_data/benchmarks/osha_hazard_phase1/`

## 1. Leakage Audit & Benchmark Dataset Construction
| Step | Record Count | Notes |
| --- | ---: | --- |
| Cleaned OSHA store (`ml/data/osha_real_industrial_safety.csv`) | 107,615 | Preserved unmodified |
| Overlapping narratives in existing training sets removed | -1,500 | Removed all records in `cleaned_real_safety_dataset.csv` / `labelled_real_safety_training.csv` |
| Normalized `text_hash` punctuation duplicates removed | -1 | Exact normalized hash deduplication |
| `Nonclassifiable` OIICS (`event_title` or `source_title`) removed | -2,939 | Excluded unlabelled/ambiguous OIICS records |
| **Unseen, Appropriately Labelled Real OSHA Pool** | **103,175** | Ready for leak-free incident-grouped benchmarking |
| Held-Out Benchmark Test Split (`15%`, `GroupShuffleSplit` on `employer||date`) | **15,484** | Saved to `osha_hazard_benchmark_test.csv` (`7`-class clean subset: `14,653`) |

- **Verified Leakage Checks:** `train/test text_hash overlap = 0`, `train/test (employer, date) incident-group overlap = 0`, `test vs existing training data overlap = 0`.

## 2. Existing Model Performance vs. New OSHA Benchmark Results
| Model & Evaluation Set | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Existing Multi-Source Model** (Reported Original Multi-Source Test) | 6,098 | 0.8788 | — | — | 0.7774 | 0.8763 |
| **Existing Multi-Source Model → Unseen OSHA Held-Out Test (8-Class)** | 15,484 | **0.7443** | 0.6471 | 0.6054 | **0.6123** | **0.7484** |
| **Existing Multi-Source Model → Unseen OSHA Held-Out Test (7 Clear Classes)** | 14,653 | **0.7540** | — | — | **0.6249** *(7 true classes)* | **0.7607** |
| **Existing Multi-Source Model → Full Unseen OSHA Pool (8-Class)** | 103,175 | 0.7427 | 0.6566 | 0.6111 | 0.6202 | 0.7458 |
| **Existing Legacy Real-World LR** (Reported Original Test) | 242 | 0.7521 | — | — | — | 0.7508 |
| **Existing Legacy Real-World LR → Unseen OSHA Held-Out Test (10-Class)** | 15,448 | 0.7793 | 0.6204 | 0.5195 | 0.5369 | 0.7726 |

## 3. Per-Class Performance: Existing Multi-Source Model on Unseen OSHA Test Split (8-Class, `N = 15,484`)
| Hazard Category | Precision | Recall | F1-Score | Support | Orig. Multi-Source F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 0.7273 | 0.7531 | **0.7400** | 478 | 0.8074 |
| `FALL_SLIP_TRIP` | 0.9271 | 0.8566 | **0.8905** | 6,856 | 0.7538 |
| `FIRE_EXPLOSION` | 0.9135 | 0.7412 | **0.8184** | 997 | 0.8725 |
| `GAS_CHEMICAL_RELEASE` | 0.5124 | 0.2470 | **0.3333** | 417 | 0.9544 |
| `MACHINERY_CAUGHT_STRUCK` | 0.6141 | 0.5824 | **0.5978** | 2,495 | 0.7205 |
| `MATERIAL_HANDLING_VEHICLE` | 0.5551 | 0.7484 | **0.6374** | 3,331 | 0.6255 |
| `OTHER_OPERATIONAL` | 0.7544 | 0.5728 | **0.6512** | 831 | 0.7057 |
| `PRESSURE_THERMAL` | 0.1731 | 0.3418 | **0.2298** | 79 | 0.7797 |

## 4. Confusion Matrix: Existing Multi-Source Model on Unseen OSHA Test Split (8-Class)
| True \ Pred | ELEC | FALL | FIRE | GAS_CH | MACH | MAT_VH | OTHER | PRESS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ELECTRICAL` | 360 | 40 | 8 | 1 | 18 | 45 | 5 | 1 |
| `FALL_SLIP_TRIP` | 24 | 5,873 | 10 | 3 | 220 | 677 | 34 | 15 |
| `FIRE_EXPLOSION` | 83 | 53 | 739 | 11 | 18 | 60 | 10 | 23 |
| `GAS_CHEMICAL_RELEASE` | 8 | 105 | 18 | 103 | 60 | 96 | 16 | 11 |
| `MACHINERY_CAUGHT_STRUCK` | 4 | 30 | 8 | 4 | 1,453 | 952 | 36 | 8 |
| `MATERIAL_HANDLING_VEHICLE` | 14 | 156 | 9 | 8 | 577 | 2,493 | 50 | 24 |
| `OTHER_OPERATIONAL` | 2 | 49 | 14 | 71 | 16 | 156 | 476 | 47 |
| `PRESSURE_THERMAL` | 0 | 29 | 3 | 0 | 4 | 12 | 4 | 27 |

### Top 10 Misclassification Pairs (`True -> Predicted`)
| True Hazard → Predicted Hazard | Error Count |
| --- | ---: |
| `MACHINERY_CAUGHT_STRUCK -> MATERIAL_HANDLING_VEHICLE` | 952 |
| `FALL_SLIP_TRIP -> MATERIAL_HANDLING_VEHICLE` | 677 |
| `MATERIAL_HANDLING_VEHICLE -> MACHINERY_CAUGHT_STRUCK` | 577 |
| `FALL_SLIP_TRIP -> MACHINERY_CAUGHT_STRUCK` | 220 |
| `MATERIAL_HANDLING_VEHICLE -> FALL_SLIP_TRIP` | 156 |
| `OTHER_OPERATIONAL -> MATERIAL_HANDLING_VEHICLE` | 156 |
| `GAS_CHEMICAL_RELEASE -> FALL_SLIP_TRIP` | 105 |
| `GAS_CHEMICAL_RELEASE -> MATERIAL_HANDLING_VEHICLE` | 96 |
| `FIRE_EXPLOSION -> ELECTRICAL` | 83 |
| `OTHER_OPERATIONAL -> GAS_CHEMICAL_RELEASE` | 71 |

## 5. Per-Class Performance: Existing Legacy Real-World LR on Unseen OSHA Test Split (`N = 15,448`)
| 13-Class Hazard Category | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `Chemical leakage` | 0.0000 | 0.0000 | 0.0000 | 65 |
| `Confined-space hazards` | 0.5505 | 0.4138 | 0.4724 | 145 |
| `Electrical hazards` | 0.6052 | 0.5779 | 0.5912 | 443 |
| `Equipment failure` | 0.7134 | 0.6545 | 0.6827 | 521 |
| `Explosion` | 0.6667 | 0.0595 | 0.1093 | 168 |
| `Fire` | 0.8550 | 0.8502 | 0.8526 | 888 |
| `Mechanical hazards` | 0.8309 | 0.8284 | 0.8296 | 6,690 |
| `Pressure hazards` | 0.6575 | 0.3173 | 0.4281 | 375 |
| `Structural instability` | 0.5399 | 0.6609 | 0.5943 | 982 |
| `Unsafe conditions` | 0.7849 | 0.8329 | 0.8082 | 5,171 |

## 6. Key Benchmark Takeaways (Before Retraining Decision)
1. **Clear Domain Shift Exposed:** The existing `multi_source_hazard_classifier.json` drops from **`0.8788` accuracy (`0.7774` Macro F1)** on the original multi-source test (which was `60.9%` `GAS_CHEMICAL_RELEASE` from NRC/NOAA) to **`0.7443` accuracy (`0.6123` Macro F1)** on unseen real OSHA incidents.
2. **Why Performance Drops on Specific Classes:** Look at the per-class F1 and confusion pairs above—when `multi_source_hazard_classifier.json` runs on real OSHA narratives without seeing enough OSHA general-industry examples, `MACHINERY_CAUGHT_STRUCK`, `MATERIAL_HANDLING_VEHICLE`, `PRESSURE_THERMAL`, and `OTHER_OPERATIONAL` shift noticeably.
3. **Legacy 10-Class LR Model:** `real_world_hazard_lr.json` (trained on only `1,124` samples) generalizes worse on unseen OSHA (`0.7793` accuracy, `0.5369` Macro F1).
4. **Recommendation:** Retraining a dedicated candidate in a **separate versioned directory** (combining balanced multi-source data + the new unseen OSHA `train_split` while keeping `multi_source_hazard_classifier.json` and the `osha_hazard_benchmark_test.csv` held-out test identical) is strongly justified—pending your approval.
