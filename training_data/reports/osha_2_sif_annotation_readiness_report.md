# 2. SIF Annotation Readiness Report (107,615 OSHA Records)

## 2.1 Evidence-Based Annotation Principles
1. **Injury outcome ≠ SIF-potential:** Every OSHA Severe Injury Report involves hospitalization, amputation, or eye loss, yet many (e.g., fingertip knife cuts, same-level slips, bee stings, dehydration) lack high-energy life-threatening SIF mechanisms.
2. **Low/missing outcome ≠ Non-SIF:** Records with `observed_severity == UNKNOWN` (`7` rows) or non-amputation hospitalizations (e.g., 240V/11kV shock, flash fire, confined space, roof fall) are evaluated strictly on **energy vector + exposure + barrier/mechanism evidence**.
3. **Three-way separation:** Records are triaged into **Confirmed SIF Candidate**, **Confirmed Non-SIF Candidate**, and **Uncertain / Needs Review** rather than forced binary labeling.

## 2.2 SIF Readiness Distribution
| Readiness Tier | Record Count | Share | Suitability for Supervised SIF Training |
| --- | ---: | ---: | --- |
| `CONFIRMED_SIF_CANDIDATE` | 28,159 | 26.17% | High-evidence SIF precursor candidates (verify via audit sample) |
| `CONFIRMED_NON_SIF_CANDIDATE` | 15,218 | 14.14% | High-evidence Non-SIF severe injuries (critical to avoid outcome bias!) |
| `UNCERTAIN_NEEDS_REVIEW` | 64,238 | 59.69% | **Exclude from clean binary train split** until human-annotated |

## 2.3 Evidence Sub-Reasons Breakdown
| Bucket | Evidence Reason | Count |
| --- | --- | ---: |
| `CONFIRMED_SIF_CANDIDATE` | `explicit_high_energy_or_critical_mechanism` | 27,659 |
| `UNCERTAIN_NEEDS_REVIEW` | `machinery_or_pinch_needs_energy_barrier_review` | 27,457 |
| `UNCERTAIN_NEEDS_REVIEW` | `insufficient_energy_exposure_or_barrier_detail` | 18,669 |
| `UNCERTAIN_NEEDS_REVIEW` | `fall_elevation_or_barrier_ambiguous` | 17,137 |
| `CONFIRMED_NON_SIF_CANDIDATE` | `same_level_slip_trip_or_ergonomic` | 12,590 |
| `CONFIRMED_NON_SIF_CANDIDATE` | `localized_hand_tool_cut` | 1,207 |
| `CONFIRMED_NON_SIF_CANDIDATE` | `medical_or_environmental_non_energy` | 967 |
| `UNCERTAIN_NEEDS_REVIEW` | `short_or_nonclassifiable_narrative` | 898 |
| `CONFIRMED_SIF_CANDIDATE` | `machinery_entanglement_with_barrier_gap` | 500 |
| `CONFIRMED_NON_SIF_CANDIDATE` | `low_energy_non_sif_source` | 454 |
| `UNCERTAIN_NEEDS_REVIEW` | `localized_food_service_thermal_burn` | 77 |

## 2.4 Proof That Severe Injury Outcome Does Not Equal SIF (`observed_severity` × Readiness Tier)
| Observed Severity | `CONFIRMED_SIF_CANDIDATE` | `CONFIRMED_NON_SIF_CANDIDATE` | `UNCERTAIN_NEEDS_REVIEW` |
| --- | ---: | ---: | ---: |
| `Hospitalized` | 23,049 | 14,559 | 41,005 |
| `Amputation` | 3,325 | 503 | 16,576 |
| `Hospitalized; Amputation` | 1,356 | 140 | 6,396 |
| `Hospitalized (2)` | 393 | 12 | 217 |
| `Hospitalized; Loss of Eye` | 10 | 0 | 17 |
| `Hospitalized (3)` | 7 | 0 | 5 |

## 2.5 Barrier & Energy Readiness for Risk Assessment (Step 5)
| Energy Vector (`energy_exposure_analysis.py`) | Count | | Barrier State (`barrier_analysis.py`) | Count |
| --- | ---: | --- | --- | ---: |
| `UNKNOWN` | 67,345 | | `BARRIER_INSUFFICIENT_INFO` | 105,613 |
| `KINETIC` | 19,067 | | `BARRIER_FAILED` | 1,164 |
| `GRAVITY` | 7,632 | | `BARRIER_MISSING` | 410 |
| `THERMAL` | 4,202 | | `BARRIER_BYPASSED` | 391 |
| `MULTIPLE` | 3,437 | | `BARRIER_COMPROMISED` | 35 |
| `HIGH_PRESSURE / PNEUMATIC / HYDRAULIC` | 3,375 | | `BARRIER_PRESENT` | 2 |
| `ELECTRICAL` | 1,708 | |  |  |
| `CHEMICAL` | 762 | |  |  |
| `TOXIC / ATMOSPHERIC` | 87 | |  |  |

### Pre-Incident Risk Assessment Sufficiency Tiers
| Risk Assessment Sufficiency Tier | Count | Share |
| --- | ---: | ---: |
| MINIMAL_EVIDENCE (Only 1-2 partial cues) | 67,259 | 62.50% |
| PARTIAL_EVIDENCE (Text>=10w + Energy + Exposure, Barrier Missing) | 38,837 | 36.09% |
| FULL_EVIDENCE (Text>=15w + Energy + Exposure + Barrier) | 766 | 0.71% |
| INSUFFICIENT_FOR_PREINCIDENT_RISK | 753 | 0.70% |

## 2.6 Real Examples by SIF Readiness Tier
### `CONFIRMED_SIF_CANDIDATE`
- **ID `2015010016` (UPA `930267`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `explicit_high_energy_or_critical_mechanism` — *"Employee in the Machine Shop received second degree burns to the back of his legs after the torch he was using exploded."*
- **ID `2015010019` (UPA `929711`)** | Severity: `Hospitalized` | Energy: `KINETIC` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `explicit_high_energy_or_critical_mechanism` — *"An employee's leg was pinned between a truck and the powered pallet jack being operated. The employee was hospitalized for treatment/surgery at Navicent Health."*
- **ID `2015010027` (UPA `929956`)** | Severity: `Hospitalized` | Energy: `ELECTRICAL` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `explicit_high_energy_or_critical_mechanism` — *"On or about 1/2/15 at 9:10 p.m., an employee was preparing to troubleshoot the hamburger bun bagger machine that was not working. He received an electrical shock when he came in contact with a proximity switch. Employee "*
- **ID `2015010029` (UPA `929833`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `explicit_high_energy_or_critical_mechanism` — *"Two employees in a scissor lift were wrecking forms, taking forms down, and removing the forms. They lost their grip on the form, which fell and hit an employee walking below on the shoulder, knocking him to the ground. "*
- **ID `2015010034` (UPA `930217`)** | Severity: `Amputation` | Energy: `THERMAL` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `explicit_high_energy_or_critical_mechanism` — *"Employee suffered the amputation of three fingers while working on the south in-bed fuel airlock in the energy building. He was using a hammer to hit the outside of the chute to loosen built up saw dust. The chute leads "*
### `CONFIRMED_NON_SIF_CANDIDATE`
- **ID `2015010021` (UPA `929709`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `same_level_slip_trip_or_ergonomic` — *"An employee was hospitalized after slipping and falling while working as a member of the night freight crew, resulting in an injury to his right elbow."*
- **ID `2015010025` (UPA `933583`)** | Severity: `Amputation` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `localized_hand_tool_cut` — *"An associate was using a knife to open a bag of chili and cut off her fingertip."*
- **ID `2015010028` (UPA `930597`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `same_level_slip_trip_or_ergonomic` — *"An employee stumbled and fell to the ground on the left side of her body and was admitted to Irving Baylor Medical Center with a possible hip fracture."*
- **ID `2015010040` (UPA `932143`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `same_level_slip_trip_or_ergonomic` — *"Employee tripped on a paver and fractured her wrist, requiring hospitalization."*
- **ID `2015010052` (UPA `930008`)** | Severity: `Amputation` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `localized_hand_tool_cut` — *"On or about 1/4/15 at 1:50 PM, employee was slicing ham when a piece of meat slipped, allowing the employee's hand to come into contact with the deli slicer. Employee lost tip of thumb; there was no bone loss."*
### `UNCERTAIN_NEEDS_REVIEW`
- **ID `2015010015` (UPA `931176`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `insufficient_energy_exposure_or_barrier_detail` — *"Three correctional facility guards were escorting a restrained federal prison inmate when he became disruptive, requiring the use of force. Two guards and the inmate fell onto the Lieutenant's right leg, fracturing his f"*
- **ID `2015010018` (UPA `929823`)** | Severity: `Hospitalized` | Energy: `MULTIPLE` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `fall_elevation_or_barrier_ambiguous` — *"A truck driver fell approximately 4 feet while descending a tanker trailer ladder. The employee was kept overnight awaiting test results."*
- **ID `2015010020` (UPA `929642`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `machinery_or_pinch_needs_energy_barrier_review` — *"An employee working on the Line 6 Auto-Beller reached into the machine to unjam two pipes and got his hand crushed, fracturing three left-hand fingers."*
- **ID `2015010022` (UPA `932133`)** | Severity: `Amputation` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `machinery_or_pinch_needs_energy_barrier_review` — *"Employee working the flipping machine at the casting line had fingertip amputated after it was crushed by a jammed block."*
- **ID `2015010023` (UPA `930028`)** | Severity: `Hospitalized` | Energy: `UNKNOWN` | Barrier: `BARRIER_INSUFFICIENT_INFO` | Reason: `short_or_nonclassifiable_narrative` — *"Employee sustained burns during line tie-in operations at an oil and gas site."*
