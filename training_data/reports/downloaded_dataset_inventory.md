# Downloaded Real-World Industrial Safety Dataset Inventory & Licences

> [!NOTE]
> All raw datasets are stored separately in `training_data/raw/` from processed datasets in `training_data/processed/`. No records were fabricated.

| # | Dataset Source | URL | Licence & Permitted Usage | Raw Path | Records Downloaded | Status |
|---|---|---|---|---|---:|---|
| 1 | **OSHA Severe Injury Enriched Dataset** (HuggingFace: `masonmarker/osha-severe-injury-reports-enriched`) | https://huggingface.co/datasets/masonmarker/osha-severe-injury-reports-enriched | **MIT Licence** (underlying OSHA records: U.S. Federal Public Domain, 17 U.S.C. § 105) | `training_data/raw/osha_enriched/osha_enriched_raw.csv` | 1,500 | Downloaded |
| 2 | **U.S. Chemical Safety and Hazard Investigation Board (CSB) Investigations** | https://www.csb.gov/investigations/completed-investigations/ | **U.S. Federal Government Public Domain** (17 U.S.C. § 105) | `training_data/raw/csb/csb_investigations.csv` | 23 | Downloaded |
| 3 | **Fire, Life and Safety – Industrial Fire and Explosion Investigations** | https://www.firelifeandsafety.com/reports/industrial-fire-and-explosion-investigations/ | Public web listing (summary/reference extraction; copyright retained by publisher) | `training_data/raw/firelifeandsafety/firelifeandsafety_reports.csv` | 89 | Downloaded |
| 4 | **OSHA Severe Injury Reports & OSHA Data** (Direct Portal) | https://www.osha.gov/severe-injury-reports & https://www.osha.gov/data | **U.S. Federal Public Domain** (17 U.S.C. § 105) | N/A | 0 | HTTP 403 to automated HTTP client; covered via MIT-licensed HF OSHA Enriched dataset |

## Processed & Labelled Datasets
- **Cleaned Deduplicated Dataset:** `training_data/processed/cleaned_real_safety_dataset.csv` (`1,609` unique records, preserving `source_id`, `source_name`, `industry_sector`, `incident_description`, and `normalized_text`).
- **Labelled Training Dataset:** `training_data/processed/labelled_real_safety_training.csv` (`1,609` records labelled using `CENTRALIZED_HYBRID_RISK_ENGINE_V3_REVIEWED`, preserving `observed_hospitalization` / `observed_amputation` distinction and never assuming raw OSHA records contain risk scores).
