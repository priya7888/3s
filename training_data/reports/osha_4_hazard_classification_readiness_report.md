# 4. Hazard Classification Readiness Report (107,615 OSHA Records)

## 4.1 Coverage by SafetyAI Hazard Engines
### A. Fine-Grained Runtime Detector (`detect_all_hazards` — 19 Categories)
| Detection Bucket | Count | Share |
| --- | ---: | ---: |
| `1_hazard_detected` | 35,123 | 32.64% |
| `2plus_hazards_detected` | 5,182 | 4.82% |
| `0_hazards_detected` | 67,310 | 62.55% |

| Detected Hazard (`detect_all_hazards`) | Count |
| --- | ---: |
| Slip / Trip / Fall Hazard | 16,724 |
| Work at Height & Fall Hazard | 11,852 |
| High-Pressure Line & Stored Energy Hazard | 3,554 |
| Line-of-Fire Hazard | 2,968 |
| Fire & Thermal Ignition Hazard | 2,765 |
| Electrical Arc Flash & Shock Hazard | 2,249 |
| Hazardous Chemical Exposure Hazard | 1,081 |
| Excavation & Trench Collapse Hazard | 668 |
| Suspended Load & Dropped Object Hazard | 632 |
| Electrical & Trip Hazard | 587 |
| Mechanical Safeguard & Barrier Deficiency | 525 |
| Gas Leakage & Flammable Atmosphere | 467 |
| Lockout / Tagout (LOTO) Non-Compliance | 454 |
| Fall Protection / Safety Harness Non-Compliance | 313 |
| Atmospheric & Confined Space Hazard | 277 |
| Mobile Equipment & Pedestrian Near Miss | 196 |
| Personal Protective Equipment (PPE) Non-Compliance | 188 |
| PPE / Head Protection Non-Compliance | 153 |
| Lighting & Visibility Defect | 145 |
| Equipment Overheating & Thermal Degradation | 36 |
| Emergency Access & Egress Obstruction | 33 |
| Procedural Non-Compliance & Operational Control Deficit | 19 |
| Water Leakage & Electrical Hazard | 14 |
| Housekeeping / Trip Hazard | 4 |

### B. Multi-Source 8-Class Hazard Taxonomy (`preprocess_multi_source.py`)
| 8-Class Hazard Category | Count | Share |
| --- | ---: | ---: |
| `FALL_SLIP_TRIP` | 46,765 | 43.46% |
| `MATERIAL_HANDLING_VEHICLE` | 23,878 | 22.19% |
| `MACHINERY_CAUGHT_STRUCK` | 16,767 | 15.58% |
| `FIRE_EXPLOSION` | 7,250 | 6.74% |
| `OTHER_OPERATIONAL` | 5,948 | 5.53% |
| `ELECTRICAL` | 3,473 | 3.23% |
| `GAS_CHEMICAL_RELEASE` | 2,885 | 2.68% |
| `PRESSURE_THERMAL` | 649 | 0.60% |

### C. Real-World 13-Class Hazard Taxonomy (`preprocess_real_datasets.py`)
| 13-Class Hazard Category | Count | Share |
| --- | ---: | ---: |
| `Mechanical hazards` | 46,325 | 43.05% |
| `Unsafe conditions` | 35,567 | 33.05% |
| `Structural instability` | 6,462 | 6.00% |
| `Fire` | 6,344 | 5.90% |
| `Equipment failure` | 3,868 | 3.59% |
| `Electrical hazards` | 3,351 | 3.11% |
| `Pressure hazards` | 2,682 | 2.49% |
| `Explosion` | 1,184 | 1.10% |
| `Confined-space hazards` | 1,116 | 1.04% |
| `Chemical leakage` | 504 | 0.47% |
| `Gas leakage` | 200 | 0.19% |
| `Near misses` | 7 | 0.01% |
| `Unsafe acts` | 5 | 0.00% |

## 4.2 Readiness Findings for Hazard Classification
- **Strongest Direct Fit:** All `107,615` OSHA records come with official OIICS metadata (`event_title`, `source_title`, `nature_title`). Only `774` rows (`0.72%`) have `Nonclassifiable` event titles.
- **Runtime vs Multi-Source Gap:** SafetyAI's runtime regex detector (`detect_all_hazards`) returns 0 hazards on `67,310` (`62.5%`) of OSHA severe-injury narratives (mostly machinery amputations like saws/presses/lathes, struck-by objects, overexertion, and thermal contact not phrased with oil-and-gas keywords), whereas the **8-class multi-source taxonomy** covers `101,667` (`94.5%`) directly via OIICS + text mapping.
- **Recommendation:** Keep OIICS metadata-derived hazard classes in a **separate annotation table** and avoid training the 8-class classifier on raw `event_title` concatenated as text (or else the classifier learns OIICS strings instead of natural-language narratives).
