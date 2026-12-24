# OSHA Severe Injury Reports — Data Quality & Mapping Report

## 1. Source Inspection
- **Provided Archive:** `C:\Users\yagna\.gemini\antigravity\brain\b85b2907-ed5f-4e24-b2f6-1956f7a76981\.user_uploaded\media_1798117628432_d9e7d07d.zip` (`January2015toJanuary2026.zip`)
- **Archive Entry:** `January2015toJanuary2026.csv`
- **Output Processed CSV:** `ml/data/osha_real_industrial_safety.csv`
- **Date Range (`EventDate`):** `2015-01-01` to `2026-01-31` (parse failures: `0`)

## 2. Record & Deduplication Summary
- **Original Record Count:** `107,683`
- **Empty/Missing Narratives Removed:** `0`
- **Exact Full-Row Duplicates:** `0`
- **Duplicate `UPA` Identifiers:** `0`
- **Reused `ID` Values Across Distinct `UPA` Incidents:** `5` (preserved via `report_id` + `source_upa`)
- **Duplicate Normalized-Narrative Records Removed:** `68`
- **Cleaned Record Count:** `107,615`
- **Unique Record Count (`report_text` & `source_upa`):** `107,615`

## 3. Missing Values in Original OSHA CSV (`January2015toJanuary2026.csv`)
| Original Column | Missing / Empty Count |
| --- | ---: |
| `ID` | 0 |
| `UPA` | 0 |
| `EventDate` | 0 |
| `Employer` | 0 |
| `Address1` | 18 |
| `Address2` | 98,277 |
| `City` | 17 |
| `State` | 0 |
| `Zip` | 27 |
| `Latitude` | 75 |
| `Longitude` | 75 |
| `Primary NAICS` | 2 |
| `Hospitalized` | 0 |
| `Amputation` | 9 |
| `Loss of Eye` | 7 |
| `Inspection` | 71,737 |
| `Final Narrative` | 0 |
| `Nature` | 0 |
| `NatureTitle` | 0 |
| `Part of Body` | 0 |
| `Part of Body Title` | 0 |
| `Event` | 0 |
| `EventTitle` | 0 |
| `Source` | 0 |
| `SourceTitle` | 0 |
| `Secondary Source` | 55,381 |
| `Secondary Source Title` | 55,381 |
| `FederalState` | 0 |

## 4. SafetyAI Mapped Fields & Annotation Status
| SafetyAI Column | Source / Mapping Rule | `UNKNOWN` Count | Status |
| --- | --- | ---: | --- |
| `report_id` | Original `ID` | 0 | Mapped from source (5 reused OSHA IDs disambiguated by `source_upa`) |
| `report_text` | Cleaned `Final Narrative` | 0 | Mapped from source |
| `incident_description` | Cleaned `Final Narrative` | 0 | Mapped from source |
| `report_type` | `Incident` (OSHA SIR confirmed severe injuries) | 0 | Supported by dataset scope |
| `date` | `EventDate` (`YYYY-MM-DD`) | 0 | Mapped from source |
| `location` | `City, State` (or `State` if `City` missing) | 0 | Mapped from source |
| `activity` | `EventTitle` (`Nonclassifiable` -> `UNKNOWN`) | 774 | Mapped where classifiable |
| `observed_severity` | Observed `Hospitalized`, `Amputation`, `Loss of Eye` flags | 7 | Mapped from observed outcome columns |
| `data_source` | `OSHA Severe Injury Reports (January2015toJanuary2026.csv)` | 0 | Source preserved |
| `sif_potential` | Not present in OSHA SIR | 107,615 | **Requires manual annotation** |
| `life_saving_rule` | Not present in OSHA SIR | 107,615 | **Requires manual annotation** |
| `barrier_failure` | Not present in OSHA SIR | 107,615 | **Requires manual annotation** |
| `risk_score` | Not present in OSHA SIR | 107,615 | **Requires manual annotation** |
| `risk_priority` | Not present in OSHA SIR | 107,615 | **Requires manual annotation** |
| `sif_precursor_classification` | Not present in OSHA SIR | 107,615 | **Requires manual annotation** |

## 5. Available Training Labels & Observed Severity Distribution
- **Directly available supervised training labels in original OSHA file:** None of the SafetyAI supervised targets (`sif_potential`, `life_saving_rule`, `risk_score`, `risk_priority`, `sif_precursor_classification`, `barrier_failure`) exist natively in the raw OSHA Severe Injury Reports CSV; all 6 are marked `UNKNOWN` pending annotation.
- **Available factual OSHA outcome/taxonomy fields preserved:** `observed_severity` (Hospitalized / Amputation / Loss of Eye), `activity` (`EventTitle`), `nature_title`, `part_of_body_title`, `source_title`, `primary_naics`.

### `observed_severity` Distribution (Cleaned Records)
| `observed_severity` | Count |
| --- | ---: |
| `Hospitalized` | 78,613 |
| `Amputation` | 20,404 |
| `Hospitalized; Amputation` | 7,892 |
| `Hospitalized (2)` | 622 |
| `Hospitalized; Loss of Eye` | 27 |
| `Hospitalized (3)` | 12 |
| `Loss of Eye` | 7 |
| `UNKNOWN` | 7 |
| `Amputation (2)` | 6 |
| `Hospitalized (2); Amputation` | 6 |
| `Hospitalized (2); Amputation (2)` | 6 |
| `Hospitalized; Amputation (2)` | 5 |
| `Hospitalized (4)` | 2 |
| `Hospitalized (6)` | 2 |
| `Hospitalized (5)` | 2 |
| `Hospitalized (4); Amputation` | 1 |
| `Hospitalized; Amputation; Loss of Eye` | 1 |

## 6. Fields Requiring Manual Annotation
- `sif_potential` (`SIF-potential` / `Non-SIF-potential`)
- `sif_precursor_classification` (`YES` / `NO`)
- `life_saving_rule` (IOGP Life-Saving Rule class)
- `barrier_failure` (barrier / control failure category)
- `risk_score` (0–100 numeric severity/risk score)
- `risk_priority` (`Low` / `Medium` / `High` / `Critical`)
- `activity` (only for the 774 `Nonclassifiable` records marked `UNKNOWN`)
- `observed_severity` (only for the 7 records with 0/missing Hospitalized, Amputation, and Loss of Eye marked `UNKNOWN`)
