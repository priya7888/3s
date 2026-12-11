"""Chunked schema & quality inspector for all 8 raw safety datasets.

Inspects each dataset directory sequentially without loading multiple datasets
into memory simultaneously. Uses chunked CSV reading (chunksize=10000) and
streaming XLSX parsing (openpyxl read_only or pure-Python zipfile XML iterparse).
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw"
REPORTS_DIR = ROOT / "reports"

DATASET_ORDER = [
    ("osha_enriched", "1. OSHA Severe Injury Reports (Enriched)"),
    ("msha", "2. MSHA Accident and Injury Data"),
    ("msha_harmonized", "3. Harmonized MSHA Accident Narrative Dataset"),
    ("csb", "4. Chemical Safety Board (CSB) Investigations"),
    ("cdc_atsdr", "5. CDC / ATSDR Acute Toxic Substance Releases"),
    ("noaa_oil", "6. NOAA Oil Spill Incident Data"),
    ("uk_hse", "7. UK HSE RIDDOR"),
    ("nrc", "8. National Response Center (NRC) Incident Data"),
]

NARRATIVE_COL_HINTS = (
    "narrative",
    "description",
    "summary",
    "desc",
    "incident",
    "cause",
    "abstract",
    "text",
    "title",
    "finding",
)

LABEL_COL_HINTS = (
    "severity",
    "injury",
    "degree",
    "fatal",
    "hospital",
    "amputation",
    "category",
    "type",
    "hazard",
    "cause",
    "outcome",
    "classification",
)


def _detect_delimiter(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, errors="replace") as f:
        first_line = f.readline()
    for delim in ("|", "\t", ","):
        if delim in first_line and first_line.count(delim) >= 2:
            return delim
    return ","


def inspect_delimited_file(path: Path, chunksize: int = 10000) -> dict[str, Any]:
    encoding = "utf-8"
    try:
        with path.open("r", encoding="utf-8") as f:
            f.read(4096)
    except UnicodeDecodeError:
        encoding = "latin-1"

    sep = _detect_delimiter(path, encoding)
    total_rows = 0
    columns: list[str] = []
    missing_counts: dict[str, int] = {}

    for enc in (encoding, "latin-1"):
        total_rows = 0
        columns = []
        missing_counts = {}
        try:
            reader = pd.read_csv(
                path,
                sep=sep,
                dtype=str,
                chunksize=chunksize,
                encoding=enc,
                on_bad_lines="skip",
                low_memory=False,
            )
            for chunk in reader:
                if not columns:
                    columns = [str(c) for c in chunk.columns]
                    missing_counts = {c: 0 for c in columns}
                total_rows += len(chunk)
                for c in columns:
                    s = chunk[c]
                    is_missing = s.isna() | (s.astype(str).str.strip() == "") | (s.astype(str).str.lower() == "nan")
                    missing_counts[c] += int(is_missing.sum())
            break
        except UnicodeDecodeError:
            if enc == "latin-1":
                raise
            continue

    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "record_count": total_rows,
        "columns": columns,
        "missing_counts": missing_counts,
        "delimiter": repr(sep),
    }


def _col_ref_to_idx(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return max(0, idx - 1)


def _inspect_xlsx_openpyxl(path: Path) -> list[dict[str, Any]]:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets_info: list[dict[str, Any]] = []
    try:
        for name in wb.sheetnames:
            ws = wb[name]
            rows_iter = ws.iter_rows(values_only=True)
            header = None
            for row in rows_iter:
                if row and any(v is not None and str(v).strip() != "" for v in row):
                    header = [str(v).strip() if v is not None else f"col_{i}" for i, v in enumerate(row)]
                    break
            if header is None:
                sheets_info.append({"sheet": name, "record_count": 0, "columns": [], "missing_counts": {}})
                continue
            missing = {c: 0 for c in header}
            count = 0
            for row in rows_iter:
                if not row or all(v is None or str(v).strip() == "" for v in row):
                    continue
                count += 1
                for i, c in enumerate(header):
                    val = row[i] if i < len(row) else None
                    if val is None or str(val).strip() == "":
                        missing[c] += 1
            sheets_info.append(
                {
                    "sheet": name,
                    "record_count": count,
                    "columns": header,
                    "missing_counts": missing,
                }
            )
    finally:
        wb.close()
    return sheets_info


def _inspect_xlsx_xml(path: Path) -> list[dict[str, Any]]:
    sheets_info: list[dict[str, Any]] = []
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as f:
                for event, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag.endswith("}si"):
                        texts = [t.text or "" for t in elem.iter() if t.tag.endswith("}t")]
                        shared_strings.append("".join(texts))
                        elem.clear()

        wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_xml = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {}
        for rel in rels_xml:
            rid_to_target[rel.attrib["Id"]] = rel.attrib["Target"].lstrip("/")

        sheet_entries = []
        for s in wb_xml.iter():
            if s.tag.endswith("}sheet"):
                sname = s.attrib.get("name", "Sheet")
                rid = next((v for k, v in s.attrib.items() if k.endswith("}id") or k == "r:id"), None)
                if rid and rid in rid_to_target:
                    target = rid_to_target[rid]
                    if not target.startswith("xl/"):
                        target = f"xl/{target}"
                    sheet_entries.append((sname, target))

        for sname, target in sheet_entries:
            if target not in zf.namelist():
                continue
            header: list[str] | None = None
            missing: dict[str, int] = {}
            count = 0
            with zf.open(target) as sf:
                for event, elem in ET.iterparse(sf, events=("end",)):
                    if elem.tag.endswith("}row"):
                        row_vals: dict[int, str] = {}
                        for cell in elem:
                            if not cell.tag.endswith("}c"):
                                continue
                            ref = cell.attrib.get("r", "")
                            c_idx = _col_ref_to_idx(ref) if ref else len(row_vals)
                            ctype = cell.attrib.get("t", "")
                            val = ""
                            if ctype == "s":
                                v_el = next((ch for ch in cell if ch.tag.endswith("}v")), None)
                                if v_el is not None and v_el.text is not None:
                                    idx = int(v_el.text)
                                    val = shared_strings[idx] if idx < len(shared_strings) else ""
                            elif ctype == "inlineStr":
                                val = "".join(t.text or "" for t in cell.iter() if t.tag.endswith("}t"))
                            else:
                                v_el = next((ch for ch in cell if ch.tag.endswith("}v")), None)
                                if v_el is not None and v_el.text is not None:
                                    val = v_el.text
                            row_vals[c_idx] = val.strip()

                        if not row_vals or all(v == "" for v in row_vals.values()):
                            elem.clear()
                            continue

                        max_idx = max(row_vals.keys())
                        row_list = [row_vals.get(i, "") for i in range(max_idx + 1)]
                        if header is None:
                            header = [v if v else f"col_{i}" for i, v in enumerate(row_list)]
                            missing = {c: 0 for c in header}
                        else:
                            count += 1
                            for i, c in enumerate(header):
                                val = row_list[i] if i < len(row_list) else ""
                                if val == "":
                                    missing[c] += 1
                        elem.clear()

            sheets_info.append(
                {
                    "sheet": sname,
                    "record_count": count,
                    "columns": header or [],
                    "missing_counts": missing,
                }
            )
    return sheets_info


def inspect_xlsx_file(path: Path) -> dict[str, Any]:
    try:
        sheets = _inspect_xlsx_openpyxl(path)
    except ImportError:
        sheets = _inspect_xlsx_xml(path)

    total_rows = sum(s["record_count"] for s in sheets)
    primary = max(sheets, key=lambda s: s["record_count"], default={"columns": [], "missing_counts": {}, "record_count": 0, "sheet": ""})
    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "record_count": total_rows,
        "sheets": [
            {"sheet": s["sheet"], "record_count": s["record_count"], "num_columns": len(s["columns"])}
            for s in sheets
        ],
        "primary_sheet": primary.get("sheet"),
        "primary_sheet_records": primary.get("record_count", 0),
        "columns": primary.get("columns", []),
        "missing_counts": primary.get("missing_counts", {}),
    }


def _find_narrative_cols(columns: list[str]) -> list[str]:
    return [c for c in columns if any(h in c.lower() for h in NARRATIVE_COL_HINTS)]


def _find_label_cols(columns: list[str]) -> list[str]:
    return [c for c in columns if any(h in c.lower() for h in LABEL_COL_HINTS)]


def inspect_dataset(folder_name: str, display_name: str) -> dict[str, Any]:
    folder = RAW_DIR / folder_name
    meta_path = folder / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    if not folder.exists():
        return {
            "folder": folder_name,
            "name": display_name,
            "status": "MISSING_FOLDER",
            "record_count": 0,
            "columns": [],
            "missing_summary": {},
            "narrative_availability": "None (folder missing)",
            "licence": meta.get("licence", "Unknown"),
            "label_availability": "None",
            "limitations": "Dataset folder not downloaded yet.",
        }

    data_files = [
        p
        for p in sorted(folder.iterdir())
        if p.is_file()
        and p.name != "metadata.json"
        and p.suffix.lower() in (".csv", ".txt", ".xlsx", ".json")
        and p.name.lower() != "readme.md"
    ]

    if folder_name == "cdc_atsdr":
        return {
            "folder": folder_name,
            "name": display_name,
            "status": "METADATA_ONLY",
            "files": [p.name for p in data_files],
            "record_count": 0,
            "columns": [],
            "missing_summary": {},
            "narrative_availability": "Unavailable publicly (ATSDR NTSIP granular incident narratives require restricted-use microdata request)",
            "licence": meta.get("licence") or meta.get("license", "US Public Domain"),
            "retrieval_date": meta.get("retrieval_date") or meta.get("retrieved_at", ""),
            "source_url": meta.get("source_url", ""),
            "label_availability": "None in public bulk download",
            "limitations": meta.get(
                "notes",
                "Granular NTSIP chemical release narratives are restricted-use; only EPHT content-area metadata is publicly downloadable.",
            ),
        }

    # Prefer non-zip extracted CSV/TXT over raw archives, or XLSX
    tabular_files = [p for p in data_files if p.suffix.lower() in (".csv", ".txt", ".xlsx")]
    if not tabular_files:
        return {
            "folder": folder_name,
            "name": display_name,
            "status": "NO_TABULAR_FILES",
            "files": [p.name for p in data_files],
            "record_count": 0,
            "columns": [],
            "missing_summary": {},
            "narrative_availability": "None",
            "licence": meta.get("licence", "Unknown"),
            "retrieval_date": meta.get("retrieval_date", ""),
            "source_url": meta.get("source_url", ""),
            "label_availability": "None",
            "limitations": "No CSV/TXT/XLSX file found.",
        }

    # Inspect primary data file (largest tabular file if multiple)
    primary_file = max(tabular_files, key=lambda p: p.stat().st_size)
    if primary_file.suffix.lower() in (".csv", ".txt"):
        info = inspect_delimited_file(primary_file)
    else:
        info = inspect_xlsx_file(primary_file)

    cols = info.get("columns", [])
    total = info.get("primary_sheet_records", info.get("record_count", 0))
    missing = info.get("missing_counts", {})
    missing_pct = {
        c: {"missing": missing[c], "pct": round((missing[c] / total) * 100, 2) if total else 0.0}
        for c in cols
        if missing.get(c, 0) > 0
    }

    narr_cols = _find_narrative_cols(cols)
    label_cols = _find_label_cols(cols)

    if narr_cols and total > 0:
        narr_details = [
            f"`{c}` ({total - missing.get(c, 0):,}/{total:,} non-empty)"
            for c in narr_cols[:5]
        ]
        narr_avail = "Yes: " + ", ".join(narr_details)
    else:
        narr_avail = "No free-text narrative column detected"

    label_avail = (
        "Outcome/type metadata columns only (no pre-incident risk score): " + ", ".join(f"`{c}`" for c in label_cols[:8])
        if label_cols
        else "No risk/hazard label columns"
    )

    return {
        "folder": folder_name,
        "name": display_name,
        "status": "OK",
        "primary_file": info["file"],
        "size_mb": info["size_mb"],
        "all_files": [p.name for p in data_files],
        "record_count": info["record_count"],
        "sheets": info.get("sheets"),
        "columns": cols,
        "num_columns": len(cols),
        "missing_counts": missing,
        "missing_nonzero": missing_pct,
        "narrative_columns": narr_cols,
        "narrative_availability": narr_avail,
        "licence": meta.get("licence") or meta.get("license", "Unknown"),
        "retrieval_date": meta.get("retrieval_date") or meta.get("retrieved_at", ""),
        "source_url": meta.get("source_url", ""),
        "label_availability": label_avail,
        "limitations": meta.get("notes", meta.get("limitations", "Raw public regulatory/statistical records; no pre-incident risk scores.")),
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for folder_name, display_name in DATASET_ORDER:
        print(f"Inspecting {display_name}...", flush=True)
        res = inspect_dataset(folder_name, display_name)
        results.append(res)
        print(f"  -> status={res['status']}, records={res['record_count']:,}", flush=True)

    json_out = REPORTS_DIR / "multi_source_schema_inspection.json"
    json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = [
        "# Multi-Source Raw Dataset Schema & Pre-Training Inspection Report",
        "",
        "> **Pre-Training Gate:** No unified dataset has been built and no model has been trained yet. "
        "All files were inspected sequentially in chunks without loading all datasets into memory simultaneously.",
        "",
        "## Summary Table",
        "",
        "| Dataset | Status | File | Records | Columns | Narrative Availability | Licence |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['name']} | {r['status']} | `{r.get('primary_file', '-')}` | {r['record_count']:,} | "
            f"{r.get('num_columns', 0)} | {r['narrative_availability']} | {r['licence']} |"
        )

    md_lines.append("")
    md_lines.append("## Detailed Per-Dataset Schema & Limitations")
    md_lines.append("")

    for r in results:
        md_lines.append(f"### {r['name']}")
        md_lines.append(f"- **Status:** {r['status']}")
        md_lines.append(f"- **Source URL:** {r.get('source_url', 'N/A')}")
        md_lines.append(f"- **Retrieval Date:** {r.get('retrieval_date', 'N/A')}")
        md_lines.append(f"- **Licence:** {r['licence']}")
        md_lines.append(f"- **Record Count:** {r['record_count']:,}")
        if r.get("sheets"):
            sheet_str = ", ".join(f"`{s['sheet']}` ({s['record_count']:,} rows)" for s in r["sheets"])
            md_lines.append(f"- **Workbook Sheets:** {sheet_str}")
        md_lines.append(f"- **Available Columns ({r.get('num_columns', 0)}):** {', '.join(f'`{c}`' for c in r.get('columns', [])) or 'None'}")
        missing_nz = r.get("missing_nonzero", {})
        if missing_nz:
            top_missing = sorted(missing_nz.items(), key=lambda kv: kv[1]["pct"], reverse=True)[:12]
            miss_str = "; ".join(f"`{k}`: {v['missing']:,} ({v['pct']}%)" for k, v in top_missing)
            md_lines.append(f"- **Missing Values (Top non-zero columns):** {miss_str}")
        else:
            md_lines.append("- **Missing Values:** None detected in inspected columns (or 0 rows)")
        md_lines.append(f"- **Narrative Availability:** {r['narrative_availability']}")
        md_lines.append(f"- **Label Availability:** {r['label_availability']}")
        md_lines.append(f"- **Dataset Limitations:** {r['limitations']}")
        md_lines.append("")

    md_out = REPORTS_DIR / "multi_source_schema_inspection.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved inspection report to {md_out}", flush=True)


if __name__ == "__main__":
    main()
