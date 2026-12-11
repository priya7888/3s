# Multi-Source Raw Dataset Schema & Pre-Training Inspection Report

> **Pre-Training Gate:** No unified dataset has been built and no model has been trained yet. All files were inspected sequentially in chunks without loading all datasets into memory simultaneously.

## Summary Table

| Dataset | Status | File | Records | Columns | Narrative Availability | Licence |
|---|---|---|---:|---:|---|---|
| 1. OSHA Severe Injury Reports (Enriched) | OK | `osha_enriched_raw.csv` | 1,500 | 60 | Yes: `incident_id` (1,500/1,500 non-empty), `source_incident_id` (1,500/1,500 non-empty), `incident_year` (1,500/1,500 non-empty), `incident_month` (1,500/1,500 non-empty), `incident_quarter` (1,500/1,500 non-empty) | MIT (underlying OSHA records: US Federal Public Domain, 17 U.S.C. 105) |
| 2. MSHA Accident and Injury Data | OK | `Accidents.txt` | 276,259 | 57 | Yes: `NARRATIVE` (276,247/276,259 non-empty) | US Federal Government Public Domain (17 U.S.C. 105) |
| 3. Harmonized MSHA Accident Narrative Dataset | OK | `sample.csv` | 200 | 19 | No free-text narrative column detected | CC-BY-4.0 |
| 4. Chemical Safety Board (CSB) Investigations | OK | `csb_investigations.csv` | 23 | 4 | Yes: `title` (23/23 non-empty), `narrative` (23/23 non-empty) | US Federal Government Public Domain (17 U.S.C. 105) |
| 5. CDC / ATSDR Acute Toxic Substance Releases | METADATA_ONLY | `-` | 0 | 0 | Unavailable publicly (ATSDR NTSIP granular incident narratives require restricted-use microdata request) | US Federal Government Public Domain (17 U.S.C. 105); granular microdata restricted-use |
| 6. NOAA Oil Spill Incident Data | OK | `incidents.csv` | 4,953 | 17 | Yes: `description` (4,951/4,953 non-empty) | US Federal Government Public Domain (17 U.S.C. 105) |
| 7. UK HSE RIDDOR | OK | `ridkind.xlsx` | 6,192 | 7 | No free-text narrative column detected | UK Open Government Licence v3.0 (OGL) |
| 8. National Response Center (NRC) Incident Data | OK | `CY24.xlsx` | 127,054 | 10 | No free-text narrative column detected | US Federal Government Public Domain (17 U.S.C. 105) |

## Detailed Per-Dataset Schema & Limitations

### 1. OSHA Severe Injury Reports (Enriched)
- **Status:** OK
- **Source URL:** https://huggingface.co/datasets/masonmarker/osha-severe-injury-reports-enriched
- **Retrieval Date:** 2026-12-11T15:44:23.913514+00:00
- **Licence:** MIT (underlying OSHA records: US Federal Public Domain, 17 U.S.C. 105)
- **Record Count:** 1,500
- **Available Columns (60):** `incident_id`, `source_incident_id`, `establishment_id`, `event_date`, `incident_year`, `incident_month`, `incident_quarter`, `event_weekday`, `employer_name`, `employer_slug`, `address_1`, `address_2`, `city`, `city_slug`, `state`, `state_abbreviation`, `postal_code`, `latitude`, `longitude`, `primary_naics`, `naics_sector_code`, `naics_sector_name`, `workers_hospitalized_count`, `workers_amputated_count`, `workers_eye_loss_count`, `total_severe_injuries_reported`, `severity_profile`, `has_hospitalization`, `has_amputation`, `has_eye_loss`, `inspection_id`, `inspection_opened`, `final_narrative`, `narrative_length`, `nature_code`, `nature_title`, `part_of_body_code`, `part_of_body_title`, `event_code`, `event_title`, `source_code`, `source_title`, `secondary_source_code`, `secondary_source_title`, `federal_state_code`, `keyword_fall`, `keyword_vehicle`, `keyword_forklift`, `keyword_machine`, `keyword_electrical`, `keyword_fire_explosion`, `keyword_chemical`, `keyword_trench_excavation`, `keyword_caught_in`, `keyword_struck_by`, `keyword_confined_space`, `source_url`, `source_download_url`, `source_domain`, `last_collected_at`
- **Missing Values (Top non-zero columns):** `address_2`: 1,381 (92.07%); `inspection_id`: 1,079 (71.93%); `latitude`: 4 (0.27%); `longitude`: 4 (0.27%); `state_abbreviation`: 1 (0.07%)
- **Narrative Availability:** Yes: `incident_id` (1,500/1,500 non-empty), `source_incident_id` (1,500/1,500 non-empty), `incident_year` (1,500/1,500 non-empty), `incident_month` (1,500/1,500 non-empty), `incident_quarter` (1,500/1,500 non-empty)
- **Label Availability:** Outcome/type metadata columns only (no pre-incident risk score): `workers_hospitalized_count`, `severity_profile`, `has_hospitalization`, `has_amputation`
- **Dataset Limitations:** Raw public regulatory/statistical records; no pre-incident risk scores.

### 2. MSHA Accident and Injury Data
- **Status:** OK
- **Source URL:** https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents.zip
- **Retrieval Date:** 2026-12-11T16:02:49.014908+00:00
- **Licence:** US Federal Government Public Domain (17 U.S.C. 105)
- **Record Count:** 276,259
- **Available Columns (57):** `MINE_ID`, `CONTROLLER_ID`, `CONTROLLER_NAME`, `OPERATOR_ID`, `OPERATOR_NAME`, `CONTRACTOR_ID`, `DOCUMENT_NO`, `SUBUNIT_CD`, `SUBUNIT`, `ACCIDENT_DT`, `CAL_YR`, `CAL_QTR`, `FISCAL_YR`, `FISCAL_QTR`, `ACCIDENT_TIME`, `DEGREE_INJURY_CD`, `DEGREE_INJURY`, `FIPS_STATE_CD`, `UG_LOCATION_CD`, `UG_LOCATION`, `UG_MINING_METHOD_CD`, `UG_MINING_METHOD`, `MINING_EQUIP_CD`, `MINING_EQUIP`, `EQUIP_MFR_CD`, `EQUIP_MFR_NAME`, `EQUIP_MODEL_NO`, `SHIFT_BEGIN_TIME`, `CLASSIFICATION_CD`, `CLASSIFICATION`, `ACCIDENT_TYPE_CD`, `ACCIDENT_TYPE`, `NO_INJURIES`, `TOT_EXPER`, `MINE_EXPER`, `JOB_EXPER`, `OCCUPATION_CD`, `OCCUPATION`, `ACTIVITY_CD`, `ACTIVITY`, `INJURY_SOURCE_CD`, `INJURY_SOURCE`, `NATURE_INJURY_CD`, `NATURE_INJURY`, `INJ_BODY_PART_CD`, `INJ_BODY_PART`, `SCHEDULE_CHARGE`, `DAYS_RESTRICT`, `DAYS_LOST`, `TRANS_TERM`, `RETURN_TO_WORK_DT`, `IMMED_NOTIFY_CD`, `IMMED_NOTIFY`, `INVEST_BEGIN_DT`, `NARRATIVE`, `CLOSED_DOC_NO`, `COAL_METAL_IND`
- **Missing Values (Top non-zero columns):** `CONTRACTOR_ID`: 247,411 (89.56%); `INVEST_BEGIN_DT`: 221,287 (80.1%); `EQUIP_MODEL_NO`: 167,289 (60.56%); `CLOSED_DOC_NO`: 153,601 (55.6%); `SCHEDULE_CHARGE`: 65,021 (23.54%); `DAYS_RESTRICT`: 62,442 (22.6%); `DAYS_LOST`: 46,987 (17.01%); `TOT_EXPER`: 44,463 (16.09%); `RETURN_TO_WORK_DT`: 43,356 (15.69%); `MINE_EXPER`: 41,589 (15.05%); `JOB_EXPER`: 40,751 (14.75%); `TRANS_TERM`: 36,788 (13.32%)
- **Narrative Availability:** Yes: `NARRATIVE` (276,247/276,259 non-empty)
- **Label Availability:** Outcome/type metadata columns only (no pre-incident risk score): `DEGREE_INJURY_CD`, `DEGREE_INJURY`, `CLASSIFICATION_CD`, `CLASSIFICATION`, `ACCIDENT_TYPE_CD`, `ACCIDENT_TYPE`, `INJURY_SOURCE_CD`, `INJURY_SOURCE`
- **Dataset Limitations:** Raw public regulatory/statistical records; no pre-incident risk scores.

### 3. Harmonized MSHA Accident Narrative Dataset
- **Status:** OK
- **Source URL:** https://huggingface.co/datasets/SpecStreamAI/us-mines-msha-safety
- **Retrieval Date:** 2026-12-11T15:45:16.423034+00:00
- **Licence:** CC-BY-4.0
- **Record Count:** 200
- **Available Columns (19):** `MSHA mine ID`, `Mine`, `Status`, `Status since`, `Mine type`, `Coal or metal`, `Main commodity`, `State`, `County`, `Employees`, `Operator`, `Parent company`, `Citations and orders since 2022`, `Significant and substantial`, `Proposed penalties`, `Inspections`, `Injury and illness cases`, `Fatalities`, `Source`
- **Missing Values (Top non-zero columns):** `Parent company`: 51 (25.5%)
- **Narrative Availability:** No free-text narrative column detected
- **Label Availability:** Outcome/type metadata columns only (no pre-incident risk score): `Mine type`, `Injury and illness cases`, `Fatalities`
- **Dataset Limitations:** Raw public regulatory/statistical records; no pre-incident risk scores.

### 4. Chemical Safety Board (CSB) Investigations
- **Status:** OK
- **Source URL:** https://www.csb.gov/investigations/completed-investigations/
- **Retrieval Date:** 2026-12-11T15:44:24.377688+00:00
- **Licence:** US Federal Government Public Domain (17 U.S.C. 105)
- **Record Count:** 23
- **Available Columns (4):** `source_id`, `title`, `narrative`, `source_url`
- **Missing Values:** None detected in inspected columns (or 0 rows)
- **Narrative Availability:** Yes: `title` (23/23 non-empty), `narrative` (23/23 non-empty)
- **Label Availability:** No risk/hazard label columns
- **Dataset Limitations:** Raw public regulatory/statistical records; no pre-incident risk scores.

### 5. CDC / ATSDR Acute Toxic Substance Releases
- **Status:** METADATA_ONLY
- **Source URL:** https://www.cdc.gov/ephtracking
- **Retrieval Date:** 2026-12-11T15:44:26.788487+00:00
- **Licence:** US Federal Government Public Domain (17 U.S.C. 105); granular microdata restricted-use
- **Record Count:** 0
- **Available Columns (0):** None
- **Missing Values:** None detected in inspected columns (or 0 rows)
- **Narrative Availability:** Unavailable publicly (ATSDR NTSIP granular incident narratives require restricted-use microdata request)
- **Label Availability:** None in public bulk download
- **Dataset Limitations:** Granular NTSIP chemical release narratives are restricted-use; only EPHT content-area metadata is publicly downloadable.

### 6. NOAA Oil Spill Incident Data
- **Status:** OK
- **Source URL:** https://incidentnews.noaa.gov/raw/incidents.csv
- **Retrieval Date:** 2026-12-11T15:45:11.234443+00:00
- **Licence:** US Federal Government Public Domain (17 U.S.C. 105)
- **Record Count:** 4,953
- **Available Columns (17):** `id`, `open_date`, `name`, `location`, `lat`, `lon`, `threat`, `tags`, `commodity`, `measure_skim`, `measure_shore`, `measure_bio`, `measure_disperse`, `measure_burn`, `max_ptl_release_gallons`, `posts`, `description`
- **Missing Values (Top non-zero columns):** `measure_bio`: 4,922 (99.37%); `measure_burn`: 4,878 (98.49%); `measure_disperse`: 4,860 (98.12%); `measure_shore`: 4,694 (94.77%); `measure_skim`: 4,589 (92.65%); `tags`: 4,035 (81.47%); `max_ptl_release_gallons`: 2,330 (47.04%); `threat`: 1,340 (27.05%); `commodity`: 1,112 (22.45%); `location`: 10 (0.2%); `description`: 2 (0.04%)
- **Narrative Availability:** Yes: `description` (4,951/4,953 non-empty)
- **Label Availability:** No risk/hazard label columns
- **Dataset Limitations:** Raw public regulatory/statistical records; no pre-incident risk scores.

### 7. UK HSE RIDDOR
- **Status:** OK
- **Source URL:** https://www.hse.gov.uk/statistics/assets/docs/ridkind.xlsx
- **Retrieval Date:** 2026-12-11T15:45:13.695735+00:00
- **Licence:** UK Open Government Licence v3.0 (OGL)
- **Record Count:** 6,192
- **Workbook Sheets:** `Contents` (8 rows), `Guidance` (13 rows), `Notes` (26 rows), `Table 1` (3,078 rows), `Table 2` (3,067 rows)
- **Available Columns (7):** `Table 1: Work-related fatal injuries to workers (employees and the self-employed) in Great Britain by kind of accident and broad industry group 2014/15-2025/26p [Note 1]`, `col_1`, `col_2`, `col_3`, `col_4`, `col_5`, `col_6`
- **Missing Values (Top non-zero columns):** `col_1`: 5 (0.16%); `col_2`: 5 (0.16%); `col_3`: 5 (0.16%); `col_4`: 5 (0.16%); `col_5`: 5 (0.16%); `col_6`: 5 (0.16%)
- **Narrative Availability:** No free-text narrative column detected
- **Label Availability:** Outcome/type metadata columns only (no pre-incident risk score): `Table 1: Work-related fatal injuries to workers (employees and the self-employed) in Great Britain by kind of accident and broad industry group 2014/15-2025/26p [Note 1]`
- **Dataset Limitations:** Raw public regulatory/statistical records; no pre-incident risk scores.

### 8. National Response Center (NRC) Incident Data
- **Status:** OK
- **Source URL:** https://nrc.uscg.mil/FOIAFiles/CY24.xlsx
- **Retrieval Date:** 2026-12-11T15:54:36.326968+00:00
- **Licence:** US Federal Government Public Domain (17 U.S.C. 105)
- **Record Count:** 127,054
- **Workbook Sheets:** `CALLS` (22,966 rows), `INCIDENT_COMMONS` (22,966 rows), `INCIDENT_DETAILS` (22,966 rows), `INCIDENTS` (22,966 rows), `MATERIAL_INVOLVED` (23,020 rows), `MATERIAL_INV0LVED_CR` (61 rows), `TRAINS_DETAIL` (3,227 rows), `DERAILED_UNITS` (2,046 rows), `VESSELS_DETAIL` (4,393 rows), `MOBILE_DETAILS` (2,443 rows)
- **Available Columns (10):** `SEQNOS`, `CHRIS_CODE`, `CAS_NUMBER`, `UN_NUMBER`, `AMOUNT_OF_MATERIAL`, `UNIT_OF_MEASURE`, `NAME_OF_MATERIAL`, `IF_REACHED_WATER`, `AMOUNT_IN_WATER`, `UNIT_OF_MEASURE_REACH_WATER`
- **Missing Values (Top non-zero columns):** `UN_NUMBER`: 23,020 (100.0%); `AMOUNT_IN_WATER`: 8,673 (37.68%); `UNIT_OF_MEASURE_REACH_WATER`: 8,673 (37.68%); `IF_REACHED_WATER`: 2 (0.01%); `AMOUNT_OF_MATERIAL`: 1 (0.0%); `UNIT_OF_MEASURE`: 1 (0.0%)
- **Narrative Availability:** No free-text narrative column detected
- **Label Availability:** No risk/hazard label columns
- **Dataset Limitations:** Raw public regulatory/statistical records; no pre-incident risk scores.
