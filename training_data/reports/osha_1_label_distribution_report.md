# 1. OSHA Label & Narrative Distribution Report

- **Dataset:** `ml/data/osha_real_industrial_safety.csv` (`107,615` cleaned, unique-narrative records)
- **Date Span:** `2015-01-01` to `2026-01-31`
- **Distinct Employers:** `71,516` | **Distinct Locations (`City, State`):** `11,173`
- **Narrative Overlap with Existing `labelled_real_safety_training.csv`:** `1,500` records (must be excluded/grouped during split to avoid cross-dataset leakage)

## 1.1 Incident Description Length Distribution
- **Word Count:** min=`1`, p10=`18`, p25=`24`, **median=`31`**, mean=`34.7`, p75=`42`, p90=`55`, max=`386`
- **Character Count:** min=`4`, median=`182`, mean=`199.5`, max=`2134`

| Narrative Detail Tier | Record Count | Share |
| --- | ---: | ---: |
| < 5 words (ultra-short) | 8 | 0.01% |
| 5–14 words (brief) | 4,714 | 4.38% |
| 15–39 words (standard) | 71,061 | 66.03% |
| 40+ words (detailed) | 31,832 | 29.58% |

## 1.2 Native OSHA Outcome & Supervision Status
- **Pre-existing SafetyAI Supervised Labels (`sif_potential`, `life_saving_rule`, `barrier_failure`, `risk_score`, `risk_priority`, `sif_precursor_classification`):** `0` annotated (`107,615` `UNKNOWN`).
- **Native OSHA Injury Outcome (`observed_severity`):**
| Outcome (`observed_severity`) | Count | Share |
| --- | ---: | ---: |
| `Hospitalized` | 78,613 | 73.05% |
| `Amputation` | 20,404 | 18.96% |
| `Hospitalized; Amputation` | 7,892 | 7.33% |
| `Hospitalized (2)` | 622 | 0.58% |
| `Hospitalized; Loss of Eye` | 27 | 0.03% |
| `Hospitalized (3)` | 12 | 0.01% |
| `Loss of Eye` | 7 | 0.01% |
| `UNKNOWN` | 7 | 0.01% |
| `Amputation (2)` | 6 | 0.01% |
| `Hospitalized (2); Amputation` | 6 | 0.01% |

## 1.3 Year Distribution (`EventDate`)
| Year | Count |
| --- | ---: |
| 2015 | 9,821 |
| 2016 | 10,070 |
| 2017 | 10,441 |
| 2018 | 11,145 |
| 2019 | 11,060 |
| 2020 | 8,906 |
| 2021 | 8,697 |
| 2022 | 9,107 |
| 2023 | 8,938 |
| 2024 | 9,031 |
| 2025 | 9,616 |
| 2026 | 783 |

## 1.4 Top 15 OIICS Event Types (`event_title` / `activity`)
| Event Title | Count | Share |
| --- | ---: | ---: |
| Caught in running equipment or machinery during regular operation | 6,693 | 6.22% |
| Other fall to lower level, unspecified | 5,909 | 5.49% |
| Caught in running equipment or machinery during maintenance, cleaning | 5,298 | 4.92% |
| Compressed or pinched by shifting objects or equipment | 4,985 | 4.63% |
| Other fall to lower level less than 6 feet | 4,084 | 3.80% |
| Fall on same level due to slipping | 3,675 | 3.41% |
| Fall on same level due to tripping over an object | 2,660 | 2.47% |
| Struck against moving part of machinery or equipment | 2,235 | 2.08% |
| Exposure to environmental heat | 2,180 | 2.03% |
| Fall on same level due to slip or trip | 2,169 | 2.02% |
| Caught in or compressed by equipment or objects, unspecified | 2,153 | 2.00% |
| Injured by slipping or swinging object held by injured worker | 2,126 | 1.98% |
| Struck by falling object or equipment, n.e.c. | 1,936 | 1.80% |
| Contact with hot objects or substances | 1,935 | 1.80% |
| Struck by object falling from vehicle or machinery-other than vehicle part | 1,850 | 1.72% |

## 1.5 Top 15 Injury Natures (`nature_title`) & Sources (`source_title`)
| Nature Title | Count | | Top Source Title | Count |
| --- | ---: | --- | --- | ---: |
| Fractures | 35,500 | | Floor, n.e.c. | 5,033 |
| Amputations | 23,433 | | Forklift, order picker, platform truck-powered | 3,864 |
| Soreness, pain, hurt-nonspecified injury | 6,522 | | Nonclassifiable | 2,762 |
| Cuts, lacerations | 4,267 | | Floors, walkways, ground surfaces, unspecified | 2,430 |
| Amputations, avulsions, enucleations unspecified | 3,160 | | Other constructed surface | 2,191 |
| Intracranial injuries, unspecified | 1,798 | | Heat-environmental | 2,181 |
| Heat (thermal) burns, unspecified | 1,726 | | Machinery, unspecified | 1,625 |
| Crushing injuries | 1,723 | | Step ladders | 1,454 |
| Traumatic injuries and disorders, unspecified | 1,710 | | Ladders, unspecified | 1,346 |
| Amputations involving bone loss | 1,638 | | Movable ladders, unspecified | 1,312 |
| Internal injuries to organs and blood vessels of the trunk | 1,516 | | Pallet jack-powered | 1,130 |
| Puncture wounds, except gunshot wounds | 1,252 | | Semi, tractor-trailer, tanker truck | 1,034 |
| Traumatic injuries or exposures unspecified | 1,130 | | Butchering machinery | 922 |
| Cuts, lacerations, punctures without injury to internal structures | 1,057 | | Truck-motorized freight hauling and utility, unspecified | 898 |
| Fractures and other injuries, n.e.c. | 914 | | Roofs, unspecified | 896 |

## 1.6 Top NAICS 2-Digit Sectors & Part of Body
| NAICS 2-Digit | Count | | Part of Body | Count |
| --- | ---: | --- | --- | ---: |
| `23` | 19,310 | | Fingertip(s) | 10,396 |
| `33` | 16,291 | | Finger(s), fingernail(s), n.e.c. | 8,232 |
| `32` | 11,121 | | Finger(s), fingernail(s), unspecified | 6,819 |
| `31` | 7,492 | | Multiple body parts, n.e.c. | 5,184 |
| `42` | 6,203 | | BODY SYSTEMS | 4,946 |
| `56` | 6,011 | | Leg(s), unspecified | 4,130 |
| `44` | 5,535 | | Hip(s) | 3,735 |
| `62` | 5,121 | | Brain | 3,698 |
| `48` | 4,828 | | Nonclassifiable | 3,695 |
| `49` | 4,710 | | Ankle(s) | 3,583 |
| `21` | 2,883 | | Lower leg(s) | 3,488 |
| `45` | 2,701 | | Chest, except internal location of diseases or disorders | 2,681 |

## 1.7 Missing / Ambiguous Information Audit Across All 107,615 Records
| Indicator | Count | Share |
| --- | ---: | ---: |
| `activity == UNKNOWN` (`Nonclassifiable` OIICS Event) | 774 | 0.72% |
| `observed_severity == UNKNOWN` (all outcome flags 0/missing) | 7 | 0.01% |
| `source_inspection == UNKNOWN` (no OSHA follow-up inspection ID) | 71,688 | 66.62% |
| `energy_source == UNKNOWN` (no physical energy vector matched) | 67,345 | 62.58% |
| `barrier_status == BARRIER_INSUFFICIENT_INFO` (no barrier state stated) | 105,613 | 98.14% |
| Generic exposure (`Insufficient Information` or `Possible`) | 1,266 | 1.18% |
| Explicit physical measurements present (any V/psi/ft/kg) | 9,133 | 8.49% |
