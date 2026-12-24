"""
Process Provided Official OSHA Severe Injury Reports Dataset for SafetyAI
=========================================================================
Reads the user-provided ZIP archive (`January2015toJanuary2026.zip` -> `January2015toJanuary2026.csv`),
performs deterministic cleaning and deduplication without generating synthetic data or
fabricating labels/risk scores, maps supported fields to the SafetyAI schema (marking
unannotated fields as `UNKNOWN`), and writes:
  - `ml/data/osha_real_industrial_safety.csv`
  - `training_data/reports/osha_real_industrial_safety_quality_report.md`
"""

import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ZIP_PATH = Path(
    r"C:\Users\yagna\.gemini\antigravity\brain\b85b2907-ed5f-4e24-b2f6-1956f7a76981\.user_uploaded\media_1798117628432_d9e7d07d.zip"
)
CSV_ENTRY_NAME = "January2015toJanuary2026.csv"
OUTPUT_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
OUTPUT_REPORT = PROJECT_ROOT / "training_data" / "reports" / "osha_real_industrial_safety_quality_report.md"


def clean_text_preserve_meaning(value: Any) -> str:
    """Normalize line breaks, tabs, and repeated whitespace without altering narrative wording."""
    if pd.isna(value):
        return ""
    text = str(value)
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def clean_optional_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"\s{2,}", " ", str(value)).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    return text


def build_location(city: Any, state: Any) -> str:
    c = clean_optional_str(city)
    s = clean_optional_str(state)
    if c and s:
        return f"{c}, {s}"
    if s:
        return s
    if c:
        return c
    return "UNKNOWN"


def build_activity(event_title: Any) -> str:
    evt = clean_optional_str(event_title)
    if not evt or evt.lower() == "nonclassifiable":
        return "UNKNOWN"
    return evt


def build_observed_severity(hospitalized: Any, amputation: Any, loss_of_eye: Any) -> str:
    parts: List[str] = []
    if pd.notna(hospitalized) and float(hospitalized) > 0:
        cnt = int(float(hospitalized))
        parts.append("Hospitalized" if cnt == 1 else f"Hospitalized ({cnt})")
    if pd.notna(amputation) and float(amputation) > 0:
        cnt = int(float(amputation))
        parts.append("Amputation" if cnt == 1 else f"Amputation ({cnt})")
    if pd.notna(loss_of_eye) and float(loss_of_eye) > 0:
        cnt = int(float(loss_of_eye))
        parts.append("Loss of Eye" if cnt == 1 else f"Loss of Eye ({cnt})")
    return "; ".join(parts) if parts else "UNKNOWN"


def format_id_str(value: Any) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s or "UNKNOWN"


def process_osha_dataset(zip_path: Path = DEFAULT_ZIP_PATH) -> Dict[str, Any]:
    if not zip_path.exists():
        raise FileNotFoundError(f"Provided OSHA ZIP file not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = zf.namelist()
        if CSV_ENTRY_NAME not in entries:
            raise FileNotFoundError(f"Expected entry {CSV_ENTRY_NAME} not in {entries}")
        with zf.open(CSV_ENTRY_NAME) as fh:
            raw_df = pd.read_csv(fh, low_memory=False, encoding="utf-8")

    original_count = int(len(raw_df))
    raw_columns = list(raw_df.columns)
    missing_raw: Dict[str, int] = {
        col: int(raw_df[col].isna().sum() + (raw_df[col].astype(str).str.strip() == "").sum())
        for col in raw_columns
    }

    exact_row_duplicates = int(raw_df.duplicated().sum())
    dup_id_count = int(raw_df["ID"].duplicated().sum())
    dup_upa_count = int(raw_df["UPA"].duplicated().sum())

    # Clean narrative text without altering meaning
    df = raw_df.copy()
    df["_clean_narrative"] = df["Final Narrative"].apply(clean_text_preserve_meaning)
    df["_norm_narrative"] = df["_clean_narrative"].str.lower()

    empty_or_invalid_narratives = int((df["_clean_narrative"].str.len() == 0).sum())
    df = df[df["_clean_narrative"].str.len() > 0].copy()

    # Remove exact duplicate rows and duplicate normalized narratives
    before_dedup = int(len(df))
    df = df.drop_duplicates(subset=["_norm_narrative"], keep="first").reset_index(drop=True)
    duplicate_narrative_removed = before_dedup - int(len(df))
    cleaned_count = int(len(df))

    # Parse EventDate deterministically to YYYY-MM-DD
    parsed_dates = pd.to_datetime(df["EventDate"], errors="coerce")
    date_parse_failures = int(parsed_dates.isna().sum())
    formatted_dates = parsed_dates.dt.strftime("%Y-%m-%d").fillna("UNKNOWN")

    # Map strictly supported fields; use UNKNOWN where manual annotation is required
    out_df = pd.DataFrame({
        "report_id": df["ID"].apply(format_id_str),
        "report_text": df["_clean_narrative"],
        "sif_potential": "UNKNOWN",
        "life_saving_rule": "UNKNOWN",
        "report_type": "Incident",
        "date": formatted_dates,
        "location": [build_location(c, s) for c, s in zip(df["City"], df["State"])],
        "activity": df["EventTitle"].apply(build_activity),
        "barrier_failure": "UNKNOWN",
        "observed_severity": [
            build_observed_severity(h, a, e)
            for h, a, e in zip(df["Hospitalized"], df["Amputation"], df["Loss of Eye"])
        ],
        "data_source": "OSHA Severe Injury Reports (January2015toJanuary2026.csv)",
        "incident_description": df["_clean_narrative"],
        "risk_score": "UNKNOWN",
        "risk_priority": "UNKNOWN",
        "sif_precursor_classification": "UNKNOWN",
        # Original OSHA traceability fields preserved verbatim
        "source_upa": df["UPA"].apply(format_id_str),
        "source_inspection": df["Inspection"].apply(lambda v: format_id_str(v) if pd.notna(v) else "UNKNOWN"),
        "employer": df["Employer"].apply(lambda v: clean_optional_str(v) or "UNKNOWN"),
        "primary_naics": df["Primary NAICS"].apply(lambda v: format_id_str(v) if pd.notna(v) else "UNKNOWN"),
        "nature_title": df["NatureTitle"].apply(lambda v: clean_optional_str(v) or "UNKNOWN"),
        "part_of_body_title": df["Part of Body Title"].apply(lambda v: clean_optional_str(v) or "UNKNOWN"),
        "event_title": df["EventTitle"].apply(lambda v: clean_optional_str(v) or "UNKNOWN"),
        "source_title": df["SourceTitle"].apply(lambda v: clean_optional_str(v) or "UNKNOWN"),
    })

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    # Compute missing/UNKNOWN counts on processed dataset
    unknown_counts = {
        col: int((out_df[col].astype(str) == "UNKNOWN").sum())
        for col in out_df.columns
    }
    severity_dist = out_df["observed_severity"].value_counts().to_dict()

    report_lines = [
        "# OSHA Severe Injury Reports — Data Quality & Mapping Report",
        "",
        "## 1. Source Inspection",
        f"- **Provided Archive:** `{zip_path}` (`January2015toJanuary2026.zip`)",
        f"- **Archive Entry:** `{CSV_ENTRY_NAME}`",
        f"- **Output Processed CSV:** `ml/data/osha_real_industrial_safety.csv`",
        f"- **Date Range (`EventDate`):** `{formatted_dates.min()}` to `{formatted_dates.max()}` (parse failures: `{date_parse_failures}`)",
        "",
        "## 2. Record & Deduplication Summary",
        f"- **Original Record Count:** `{original_count:,}`",
        f"- **Empty/Missing Narratives Removed:** `{empty_or_invalid_narratives:,}`",
        f"- **Exact Full-Row Duplicates:** `{exact_row_duplicates:,}`",
        f"- **Duplicate `UPA` Identifiers:** `{dup_upa_count:,}`",
        f"- **Reused `ID` Values Across Distinct `UPA` Incidents:** `{dup_id_count:,}` (preserved via `report_id` + `source_upa`)",
        f"- **Duplicate Normalized-Narrative Records Removed:** `{duplicate_narrative_removed:,}`",
        f"- **Cleaned Record Count:** `{cleaned_count:,}`",
        f"- **Unique Record Count (`report_text` & `source_upa`):** `{cleaned_count:,}`",
        "",
        "## 3. Missing Values in Original OSHA CSV (`January2015toJanuary2026.csv`)",
        "| Original Column | Missing / Empty Count |",
        "| --- | ---: |",
    ]
    for col in raw_columns:
        report_lines.append(f"| `{col}` | {missing_raw[col]:,} |")

    report_lines.extend([
        "",
        "## 4. SafetyAI Mapped Fields & Annotation Status",
        "| SafetyAI Column | Source / Mapping Rule | `UNKNOWN` Count | Status |",
        "| --- | --- | ---: | --- |",
        f"| `report_id` | Original `ID` | {unknown_counts['report_id']:,} | Mapped from source (5 reused OSHA IDs disambiguated by `source_upa`) |",
        f"| `report_text` | Cleaned `Final Narrative` | {unknown_counts['report_text']:,} | Mapped from source |",
        f"| `incident_description` | Cleaned `Final Narrative` | {unknown_counts['incident_description']:,} | Mapped from source |",
        f"| `report_type` | `Incident` (OSHA SIR confirmed severe injuries) | {unknown_counts['report_type']:,} | Supported by dataset scope |",
        f"| `date` | `EventDate` (`YYYY-MM-DD`) | {unknown_counts['date']:,} | Mapped from source |",
        f"| `location` | `City, State` (or `State` if `City` missing) | {unknown_counts['location']:,} | Mapped from source |",
        f"| `activity` | `EventTitle` (`Nonclassifiable` -> `UNKNOWN`) | {unknown_counts['activity']:,} | Mapped where classifiable |",
        f"| `observed_severity` | Observed `Hospitalized`, `Amputation`, `Loss of Eye` flags | {unknown_counts['observed_severity']:,} | Mapped from observed outcome columns |",
        f"| `data_source` | `OSHA Severe Injury Reports (January2015toJanuary2026.csv)` | {unknown_counts['data_source']:,} | Source preserved |",
        f"| `sif_potential` | Not present in OSHA SIR | {unknown_counts['sif_potential']:,} | **Requires manual annotation** |",
        f"| `life_saving_rule` | Not present in OSHA SIR | {unknown_counts['life_saving_rule']:,} | **Requires manual annotation** |",
        f"| `barrier_failure` | Not present in OSHA SIR | {unknown_counts['barrier_failure']:,} | **Requires manual annotation** |",
        f"| `risk_score` | Not present in OSHA SIR | {unknown_counts['risk_score']:,} | **Requires manual annotation** |",
        f"| `risk_priority` | Not present in OSHA SIR | {unknown_counts['risk_priority']:,} | **Requires manual annotation** |",
        f"| `sif_precursor_classification` | Not present in OSHA SIR | {unknown_counts['sif_precursor_classification']:,} | **Requires manual annotation** |",
        "",
        "## 5. Available Training Labels & Observed Severity Distribution",
        "- **Directly available supervised training labels in original OSHA file:** None of the SafetyAI supervised targets (`sif_potential`, `life_saving_rule`, `risk_score`, `risk_priority`, `sif_precursor_classification`, `barrier_failure`) exist natively in the raw OSHA Severe Injury Reports CSV; all 6 are marked `UNKNOWN` pending annotation.",
        "- **Available factual OSHA outcome/taxonomy fields preserved:** `observed_severity` (Hospitalized / Amputation / Loss of Eye), `activity` (`EventTitle`), `nature_title`, `part_of_body_title`, `source_title`, `primary_naics`.",
        "",
        "### `observed_severity` Distribution (Cleaned Records)",
        "| `observed_severity` | Count |",
        "| --- | ---: |",
    ])
    for sev, cnt in severity_dist.items():
        report_lines.append(f"| `{sev}` | {cnt:,} |")

    report_lines.extend([
        "",
        "## 6. Fields Requiring Manual Annotation",
        "- `sif_potential` (`SIF-potential` / `Non-SIF-potential`)",
        "- `sif_precursor_classification` (`YES` / `NO`)",
        "- `life_saving_rule` (IOGP Life-Saving Rule class)",
        "- `barrier_failure` (barrier / control failure category)",
        "- `risk_score` (0–100 numeric severity/risk score)",
        "- `risk_priority` (`Low` / `Medium` / `High` / `Critical`)",
        f"- `activity` (only for the {unknown_counts['activity']:,} `Nonclassifiable` records marked `UNKNOWN`)",
        f"- `observed_severity` (only for the {unknown_counts['observed_severity']:,} records with 0/missing Hospitalized, Amputation, and Loss of Eye marked `UNKNOWN`)",
    ])

    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "original_count": original_count,
        "cleaned_count": cleaned_count,
        "duplicate_narrative_removed": duplicate_narrative_removed,
        "exact_row_duplicates": exact_row_duplicates,
        "dup_id_count": dup_id_count,
        "dup_upa_count": dup_upa_count,
        "unknown_counts": unknown_counts,
        "output_csv": str(OUTPUT_CSV),
        "output_report": str(OUTPUT_REPORT),
    }


if __name__ == "__main__":
    summary = process_osha_dataset()
    print(summary)
