# Multi-Source Dataset Preprocessing & Deduplication Report

- **Total Unified Deduplicated Records:** 300,628
- **Modeling Pool (Balanced across sources):** 40,733
- **Leak-Free Splits (GroupShuffleSplit on `dedup_group_id`):** Train=28,495, Val=6,140, Test=6,098
- **Leakage Verification:** `text_hash` overlap = 0, `dedup_group_id` overlap = 0

## Per-Source Deduplication Summary

| Source | Raw w/ Narrative | Dup Source ID | Dup Exact Text | Dup Near Text (>=0.85) | Kept |
|---|---:|---:|---:|---:|---:|
| OSHA_ENRICHED | 1,500 | 0 | 0 | 0 | 1,500 |
| MSHA_ACCIDENTS | 275,628 | 0 | 1,614 | 2,119 | 271,895 |
| CSB_INVESTIGATIONS | 23 | 0 | 0 | 0 | 23 |
| NOAA_OIL_SPILL | 4,949 | 0 | 3 | 6 | 4,940 |
| NRC_CY24 | 22,964 | 0 | 414 | 280 | 22,270 |

## Record Type Distribution
- `ACTUAL_INCIDENT`: 298,140
- `NEAR_MISS`: 1,822
- `UNSAFE_ACT`: 620
- `UNSAFE_CONDITION`: 46

## Hazard Category Distribution
- `FALL_SLIP_TRIP`: 117,456
- `MATERIAL_HANDLING_VEHICLE`: 71,090
- `GAS_CHEMICAL_RELEASE`: 37,780
- `OTHER_OPERATIONAL`: 31,816
- `FIRE_EXPLOSION`: 17,253
- `MACHINERY_CAUGHT_STRUCK`: 15,127
- `ELECTRICAL`: 6,341
- `PRESSURE_THERMAL`: 3,765

## Excluded Non-Narrative Sources
- **Harmonized MSHA (`sample.csv`):** Mine-level summary metrics, no incident narratives.
- **UK HSE RIDDOR (`ridkind.xlsx`):** Aggregate national summary tables, no individual incident narratives.
- **CDC / ATSDR:** Granular NTSIP chemical release narratives require restricted-use microdata request.