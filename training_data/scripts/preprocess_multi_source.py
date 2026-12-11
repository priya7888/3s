"""Chunked preprocessing, normalization, deduplication, and leak-free splitting
for the 8-source industrial safety dataset.

Processes large files in chunks without loading all raw datasets into memory
simultaneously. Preserves raw files unmodified and never treats injury severity
as a pre-incident risk score.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw"
PROCESSED_DIR = ROOT / "processed"
REPORTS_DIR = ROOT / "reports"

UNIFIED_COLUMNS = [
    "unified_id",
    "source_name",
    "source_record_id",
    "licence",
    "retrieved_at",
    "incident_date",
    "location",
    "description",
    "record_type",
    "hazard_category",
    "injury_outcome",
    "source_specific_json",
    "text_hash",
    "dedup_group_id",
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "was", "were", "is", "are", "by", "from", "as", "that", "this", "it", "his",
    "her", "their", "while", "when", "into", "out", "off", "up", "down",
}


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text)
    if s.lower() in ("nan", "none", "null"):
        return ""
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_text_hash(text: str) -> str:
    norm = re.sub(r"[^a-z0-9\s]", "", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def compute_sim_signature(text: str) -> str:
    tokens = [
        t for t in re.findall(r"[a-z0-9]{3,}", text.lower())
        if t not in STOPWORDS
    ]
    if not tokens:
        return compute_text_hash(text)[:16]
    # Top 6 longest/most distinctive tokens + length bucket for near-dup blocking
    top = sorted(set(tokens), key=lambda w: (-len(w), w))[:6]
    len_bucket = len(tokens) // 10
    return f"{'|'.join(sorted(top))}#{len_bucket}"


def token_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9]{3,}", a.lower())) - STOPWORDS
    sb = set(re.findall(r"[a-z0-9]{3,}", b.lower())) - STOPWORDS
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def classify_record_type(
    desc: str,
    potential_flag: str = "",
    injury_count: int | None = None,
    degree_injury: str = "",
) -> str:
    low = desc.lower()
    if potential_flag.strip().upper() in ("Y", "YES", "TRUE", "1"):
        return "NEAR_MISS"
    if any(p in low for p in ("near miss", "near-miss", "almost ", "narrowly avoided", "close call")):
        return "NEAR_MISS"
    if any(p in low for p in ("without loto", "without lockout", "not wearing", "failed to wear", "bypassed", "unsafe act")):
        return "UNSAFE_ACT"
    if any(p in low for p in ("missing guard", "unbarricaded", "loose cover", "corroded", "uninspected", "malfunctioning")):
        if injury_count == 0 or "no injury" in degree_injury.lower():
            return "UNSAFE_CONDITION"
    if injury_count == 0 or "no injury" in degree_injury.lower():
        if any(p in low for p in ("hazard", "potential", "prevented", "could have")):
            return "NEAR_MISS"
    return "ACTUAL_INCIDENT"


def map_hazard_category(desc: str, meta_hints: str = "") -> str:
    """Transparently maps source metadata + narrative context to standard hazard classes."""
    combined = f"{meta_hints} {desc}".lower()

    if any(k in combined for k in ("explosion", "blast", "detonat", "ignit", "fire", "flame", "burn", "flash fire", "combust")):
        # Distinguish chemical/electrical vs fire/explosion
        if any(k in combined for k in ("arc flash", "electrical fire", "short circuit", "high voltage", "electrocut")):
            return "ELECTRICAL"
        return "FIRE_EXPLOSION"

    if any(k in combined for k in ("gas leak", "methane", "propane", "lpg", "hydrocarbon", "vapor", "vapour", "fume", "toxic", "chemical", "acid", "ammonia", "chlorine", "oil spill", "spill", "sheen", "discharge", "release", "petroleum", "crude", "diesel", "fuel")):
        return "GAS_CHEMICAL_RELEASE"

    if any(k in combined for k in ("electric", "voltage", "shock", "electrocut", "switchgear", "breaker", "wiring", "power line", "energized", "loto")):
        return "ELECTRICAL"

    if any(k in combined for k in ("steam", "high pressure", "high-pressure", "boiler", "overpressure", "rupture", "burst", "overheat", "thermal", "molten", "hot surface")):
        return "PRESSURE_THERMAL"

    if any(k in combined for k in ("fall", "fell", "slip", "slipped", "trip", "tripped", "scaffold", "ladder", "elevated", "roof", "grating", "floor opening")):
        return "FALL_SLIP_TRIP"

    if any(k in combined for k in ("forklift", "haulage", "truck", "vehicle", "loader", "shuttle car", "crane", "hoist", "rigging", "conveyor", "rail", "barge", "vessel")):
        return "MATERIAL_HANDLING_VEHICLE"

    if any(k in combined for k in ("caught", "pinch", "crush", "amputat", "struck", "hit by", "machinery", "saw", "press", "lathe", "drill", "roof fall", "rock fall", "rib fall", "collapse")):
        return "MACHINERY_CAUGHT_STRUCK"

    return "OTHER_OPERATIONAL"


def _load_meta(folder: str) -> tuple[str, str]:
    p = RAW_DIR / folder / "metadata.json"
    if not p.exists():
        return "Unknown", ""
    m = json.loads(p.read_text(encoding="utf-8"))
    return m.get("licence") or m.get("license", "Unknown"), m.get("retrieval_date") or m.get("retrieved_at", "")


def iter_osha_records() -> Iterator[dict[str, Any]]:
    licence, retrieved_at = _load_meta("osha_enriched")
    path = RAW_DIR / "osha_enriched" / "osha_enriched_raw.csv"
    for chunk in pd.read_csv(path, dtype=str, chunksize=5000, low_memory=False):
        for _, row in chunk.iterrows():
            desc = normalize_text(row.get("final_narrative"))
            if len(desc) < 20:
                continue
            hints = " ".join(
                normalize_text(row.get(c))
                for c in ("event_title", "nature_title", "source_title", "naics_sector_name")
            )
            outcome = normalize_text(row.get("severity_profile")) or "Reported Severe Injury"
            specific = {
                "naics_sector_name": normalize_text(row.get("naics_sector_name")),
                "event_title": normalize_text(row.get("event_title")),
                "nature_title": normalize_text(row.get("nature_title")),
                "workers_hospitalized": normalize_text(row.get("workers_hospitalized_count")),
                "workers_amputated": normalize_text(row.get("workers_amputated_count")),
            }
            yield {
                "source_name": "OSHA_ENRICHED",
                "source_record_id": normalize_text(row.get("incident_id") or row.get("source_incident_id")),
                "licence": licence,
                "retrieved_at": retrieved_at,
                "incident_date": normalize_text(row.get("event_date")),
                "location": ", ".join(p for p in [normalize_text(row.get("city")), normalize_text(row.get("state_abbreviation"))] if p),
                "description": desc,
                "record_type": classify_record_type(desc),
                "hazard_category": map_hazard_category(desc, hints),
                "injury_outcome": outcome,
                "source_specific_json": json.dumps(specific, ensure_ascii=True),
            }


def iter_msha_records() -> Iterator[dict[str, Any]]:
    licence, retrieved_at = _load_meta("msha")
    path = RAW_DIR / "msha" / "Accidents.txt"
    for chunk in pd.read_csv(
        path, sep="|", dtype=str, chunksize=10000, encoding="latin-1", on_bad_lines="skip", low_memory=False
    ):
        for _, row in chunk.iterrows():
            desc = normalize_text(row.get("NARRATIVE"))
            if len(desc) < 20:
                continue
            doc_no = normalize_text(row.get("DOCUMENT_NO"))
            mine_id = normalize_text(row.get("MINE_ID"))
            deg = normalize_text(row.get("DEGREE_INJURY"))
            no_inj_raw = normalize_text(row.get("NO_INJURIES"))
            no_inj = int(no_inj_raw) if no_inj_raw.isdigit() else None
            hints = " ".join(
                normalize_text(row.get(c))
                for c in ("CLASSIFICATION", "ACCIDENT_TYPE", "INJURY_SOURCE", "NATURE_INJURY")
            )
            specific = {
                "mine_id": mine_id,
                "classification": normalize_text(row.get("CLASSIFICATION")),
                "accident_type": normalize_text(row.get("ACCIDENT_TYPE")),
                "coal_metal_ind": normalize_text(row.get("COAL_METAL_IND")),
                "days_lost": normalize_text(row.get("DAYS_LOST")),
            }
            yield {
                "source_name": "MSHA_ACCIDENTS",
                "source_record_id": f"{mine_id}:{doc_no}",
                "licence": licence,
                "retrieved_at": retrieved_at,
                "incident_date": normalize_text(row.get("ACCIDENT_DT")),
                "location": f"Mine {mine_id}" if mine_id else "",
                "description": desc,
                "record_type": classify_record_type(desc, injury_count=no_inj, degree_injury=deg),
                "hazard_category": map_hazard_category(desc, hints),
                "injury_outcome": deg or f"NO_INJURIES={no_inj_raw}",
                "source_specific_json": json.dumps(specific, ensure_ascii=True),
            }


def iter_csb_records() -> Iterator[dict[str, Any]]:
    licence, retrieved_at = _load_meta("csb")
    path = RAW_DIR / "csb" / "csb_investigations.csv"
    df = pd.read_csv(path, dtype=str)
    for _, row in df.iterrows():
        title = normalize_text(row.get("title"))
        narr = normalize_text(row.get("narrative"))
        desc = f"{title}. {narr}".strip(". ")
        if len(desc) < 20:
            continue
        yield {
            "source_name": "CSB_INVESTIGATIONS",
            "source_record_id": normalize_text(row.get("source_id")),
            "licence": licence,
            "retrieved_at": retrieved_at,
            "incident_date": "",
            "location": "",
            "description": desc,
            "record_type": "ACTUAL_INCIDENT",
            "hazard_category": map_hazard_category(desc, title),
            "injury_outcome": "CSB Major Investigation",
            "source_specific_json": json.dumps({"source_url": normalize_text(row.get("source_url"))}, ensure_ascii=True),
        }


def iter_noaa_records() -> Iterator[dict[str, Any]]:
    licence, retrieved_at = _load_meta("noaa_oil")
    path = RAW_DIR / "noaa_oil" / "incidents.csv"
    for chunk in pd.read_csv(path, dtype=str, chunksize=5000, on_bad_lines="skip", low_memory=False):
        for _, row in chunk.iterrows():
            desc = normalize_text(row.get("description"))
            if len(desc) < 20:
                continue
            threat = normalize_text(row.get("threat"))
            commodity = normalize_text(row.get("commodity"))
            hints = f"{threat} {commodity} {normalize_text(row.get('tags'))} oil spill"
            specific = {
                "threat": threat,
                "commodity": commodity,
                "max_ptl_release_gallons": normalize_text(row.get("max_ptl_release_gallons")),
            }
            yield {
                "source_name": "NOAA_OIL_SPILL",
                "source_record_id": normalize_text(row.get("id")),
                "licence": licence,
                "retrieved_at": retrieved_at,
                "incident_date": normalize_text(row.get("open_date")),
                "location": normalize_text(row.get("location")),
                "description": desc,
                "record_type": classify_record_type(desc),
                "hazard_category": map_hazard_category(desc, hints),
                "injury_outcome": f"Environmental/Spill Threat: {threat or 'Unspecified'}",
                "source_specific_json": json.dumps(specific, ensure_ascii=True),
            }


def _col_ref_to_idx(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return max(0, idx - 1)


def _stream_xlsx_sheet(zf: zipfile.ZipFile, target: str, shared_strings: list[str]) -> Iterator[dict[str, str]]:
    header: list[str] | None = None
    with zf.open(target) as sf:
        for _, elem in ET.iterparse(sf, events=("end",)):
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

                if row_vals and any(v != "" for v in row_vals.values()):
                    max_idx = max(row_vals.keys())
                    row_list = [row_vals.get(i, "") for i in range(max_idx + 1)]
                    if header is None:
                        header = [v if v else f"col_{i}" for i, v in enumerate(row_list)]
                    else:
                        yield {c: (row_list[i] if i < len(row_list) else "") for i, c in enumerate(header)}
                elem.clear()


def iter_nrc_records() -> Iterator[dict[str, Any]]:
    licence, retrieved_at = _load_meta("nrc")
    path = RAW_DIR / "nrc" / "CY24.xlsx"
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag.endswith("}si"):
                        shared_strings.append("".join(t.text or "" for t in elem.iter() if t.tag.endswith("}t")))
                        elem.clear()

        wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_xml = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rels = {r.attrib["Id"]: r.attrib["Target"].lstrip("/") for r in rels_xml}
        sheet_map = {}
        for s in wb_xml.iter():
            if s.tag.endswith("}sheet"):
                rid = next((v for k, v in s.attrib.items() if k.endswith("}id") or k == "r:id"), None)
                if rid and rid in rels:
                    t = rels[rid]
                    sheet_map[s.attrib["name"]] = t if t.startswith("xl/") else f"xl/{t}"

        # Stream compact details lookup first (only 22,966 lightweight rows)
        details_by_seq: dict[str, dict[str, str]] = {}
        for row in _stream_xlsx_sheet(zf, sheet_map["INCIDENT_DETAILS"], shared_strings):
            seq = row.get("SEQNOS", "")
            if seq:
                details_by_seq[seq] = {
                    "fire_involved": row.get("FIRE_INVOLVED", ""),
                    "any_injuries": row.get("ANY_INJURIES", ""),
                    "number_injured": row.get("NUMBER_INJURED", ""),
                    "any_fatalities": row.get("ANY_FATALITIES", ""),
                    "number_fatalities": row.get("NUMBER_FATALITIES", ""),
                    "any_evacuations": row.get("ANY_EVACUATIONS", ""),
                }

        for row in _stream_xlsx_sheet(zf, sheet_map["INCIDENT_COMMONS"], shared_strings):
            seq = normalize_text(row.get("SEQNOS"))
            desc = normalize_text(row.get("DESCRIPTION_OF_INCIDENT"))
            if len(desc) < 20:
                continue
            det = details_by_seq.get(seq, {})
            inj_cnt = int(det["number_injured"]) if det.get("number_injured", "").isdigit() else None
            hints = " ".join([
                normalize_text(row.get("TYPE_OF_INCIDENT")),
                normalize_text(row.get("INCIDENT_CAUSE")),
                "fire" if det.get("fire_involved", "").upper() == "Y" else "",
            ])
            outcome_parts = []
            if det.get("any_fatalities", "").upper() == "Y":
                outcome_parts.append(f"Fatalities={det.get('number_fatalities') or 'Y'}")
            if det.get("any_injuries", "").upper() == "Y":
                outcome_parts.append(f"Injuries={det.get('number_injured') or 'Y'}")
            if det.get("any_evacuations", "").upper() == "Y":
                outcome_parts.append("Evacuation=Y")
            outcome = "; ".join(outcome_parts) if outcome_parts else "No injury/fatality reported"

            specific = {
                "type_of_incident": normalize_text(row.get("TYPE_OF_INCIDENT")),
                "incident_cause": normalize_text(row.get("INCIDENT_CAUSE")),
                "potential_flag": normalize_text(row.get("POTENTIAL_FLAG")),
                "fire_involved": det.get("fire_involved", ""),
            }
            yield {
                "source_name": "NRC_CY24",
                "source_record_id": seq,
                "licence": licence,
                "retrieved_at": retrieved_at,
                "incident_date": normalize_text(row.get("INCIDENT_DATE_TIME")),
                "location": ", ".join(p for p in [normalize_text(row.get("LOCATION_NEAREST_CITY")), normalize_text(row.get("LOCATION_STATE"))] if p),
                "description": desc,
                "record_type": classify_record_type(desc, potential_flag=row.get("POTENTIAL_FLAG", ""), injury_count=inj_cnt),
                "hazard_category": map_hazard_category(desc, hints),
                "injury_outcome": outcome,
                "source_specific_json": json.dumps(specific, ensure_ascii=True),
            }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    unified_path = PROCESSED_DIR / "unified_safety_incidents.csv"

    seen_source_ids: set[tuple[str, str]] = set()
    seen_hashes: set[str] = set()
    sig_exemplars: dict[str, list[tuple[str, str]]] = defaultdict(list)

    stats: dict[str, dict[str, int]] = {}
    record_type_counts = Counter()
    hazard_counts = Counter()
    kept_total = 0

    sources = [
        ("OSHA_ENRICHED", iter_osha_records),
        ("MSHA_ACCIDENTS", iter_msha_records),
        ("CSB_INVESTIGATIONS", iter_csb_records),
        ("NOAA_OIL_SPILL", iter_noaa_records),
        ("NRC_CY24", iter_nrc_records),
    ]

    with unified_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=UNIFIED_COLUMNS)
        writer.writeheader()

        for src_name, iterator_fn in sources:
            print(f"Preprocessing {src_name}...", flush=True)
            s_stat = {"raw_with_narrative": 0, "dup_id": 0, "dup_exact_text": 0, "dup_near_text": 0, "kept": 0}
            for rec in iterator_fn():
                s_stat["raw_with_narrative"] += 1
                sid_key = (rec["source_name"], rec["source_record_id"])
                if rec["source_record_id"] and sid_key in seen_source_ids:
                    s_stat["dup_id"] += 1
                    continue
                if rec["source_record_id"]:
                    seen_source_ids.add(sid_key)

                thash = compute_text_hash(rec["description"])
                if thash in seen_hashes:
                    s_stat["dup_exact_text"] += 1
                    continue

                sig = compute_sim_signature(rec["description"])
                is_near_dup = False
                group_id = sig
                for ex_desc, ex_group in sig_exemplars[sig][:5]:
                    if token_jaccard(rec["description"], ex_desc) >= 0.85:
                        is_near_dup = True
                        group_id = ex_group
                        break
                if is_near_dup:
                    s_stat["dup_near_text"] += 1
                    continue

                seen_hashes.add(thash)
                if len(sig_exemplars[sig]) < 5:
                    sig_exemplars[sig].append((rec["description"], group_id))

                kept_total += 1
                s_stat["kept"] += 1
                record_type_counts[rec["record_type"]] += 1
                hazard_counts[rec["hazard_category"]] += 1

                rec["unified_id"] = f"MS-{kept_total:07d}"
                rec["text_hash"] = thash
                rec["dedup_group_id"] = group_id
                writer.writerow(rec)

            stats[src_name] = s_stat
            print(f"  -> {s_stat}", flush=True)

    # Create leak-free train/val/test splits (balanced across sources & classes so MSHA doesn't drown smaller sources)
    # Stream in chunks and sample up to 8,000 MSHA rows stratified by hazard_category + all non-MSHA rows
    print("Building leak-free train/val/test splits...", flush=True)
    non_msha_chunks = []
    msha_reservoir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rng = np.random.default_rng(42)
    msha_cap_per_class = 1500
    msha_seen_per_class: dict[str, int] = defaultdict(int)

    for chunk in pd.read_csv(unified_path, dtype=str, chunksize=10000, low_memory=False):
        non_msha = chunk[chunk["source_name"] != "MSHA_ACCIDENTS"]
        if not non_msha.empty:
            non_msha_chunks.append(non_msha)
        msha = chunk[chunk["source_name"] == "MSHA_ACCIDENTS"]
        for _, row in msha.iterrows():
            hc = row["hazard_category"]
            msha_seen_per_class[hc] += 1
            n = msha_seen_per_class[hc]
            if len(msha_reservoir[hc]) < msha_cap_per_class:
                msha_reservoir[hc].append(row.to_dict())
            else:
                j = int(rng.integers(0, n))
                if j < msha_cap_per_class:
                    msha_reservoir[hc][j] = row.to_dict()

    msha_sampled = pd.DataFrame([r for rows in msha_reservoir.values() for r in rows])
    model_df = pd.concat(non_msha_chunks + [msha_sampled], ignore_index=True)

    # GroupShuffleSplit by dedup_group_id so no related/similar descriptions leak across splits
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss1.split(model_df, model_df["hazard_category"], groups=model_df["dedup_group_id"]))
    train_df = model_df.iloc[train_idx].reset_index(drop=True)
    temp_df = model_df.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["hazard_category"], groups=temp_df["dedup_group_id"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    train_df.to_csv(PROCESSED_DIR / "unified_train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "unified_val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "unified_test.csv", index=False)

    # Verify zero leakage across splits
    tr_h, va_h, te_h = set(train_df["text_hash"]), set(val_df["text_hash"]), set(test_df["text_hash"])
    tr_g, va_g, te_g = set(train_df["dedup_group_id"]), set(val_df["dedup_group_id"]), set(test_df["dedup_group_id"])
    hash_overlap = len(tr_h & va_h) + len(tr_h & te_h) + len(va_h & te_h)
    group_overlap = len(tr_g & va_g) + len(tr_g & te_g) + len(va_g & te_g)

    report = {
        "unified_total_records": kept_total,
        "per_source_stats": stats,
        "record_type_distribution": dict(record_type_counts),
        "hazard_category_distribution": dict(hazard_counts),
        "modeling_pool_size": len(model_df),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "leakage_check": {"text_hash_overlap": hash_overlap, "dedup_group_overlap": group_overlap},
        "excluded_non_narrative_sources": {
            "Harmonized MSHA (SpecStreamAI)": "Mine-level summary statistics (200 rows), no incident narratives.",
            "UK HSE RIDDOR (ridkind.xlsx)": "Aggregate statistical tables, no individual incident narratives.",
            "CDC / ATSDR (epht_content_areas.json)": "Granular NTSIP chemical release narratives require restricted-use microdata request.",
        },
    }
    (REPORTS_DIR / "multi_source_preprocessing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Multi-Source Dataset Preprocessing & Deduplication Report",
        "",
        f"- **Total Unified Deduplicated Records:** {kept_total:,}",
        f"- **Modeling Pool (Balanced across sources):** {len(model_df):,}",
        f"- **Leak-Free Splits (GroupShuffleSplit on `dedup_group_id`):** Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}",
        f"- **Leakage Verification:** `text_hash` overlap = {hash_overlap}, `dedup_group_id` overlap = {group_overlap}",
        "",
        "## Per-Source Deduplication Summary",
        "",
        "| Source | Raw w/ Narrative | Dup Source ID | Dup Exact Text | Dup Near Text (>=0.85) | Kept |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for src, st in stats.items():
        md.append(
            f"| {src} | {st['raw_with_narrative']:,} | {st['dup_id']:,} | {st['dup_exact_text']:,} | {st['dup_near_text']:,} | {st['kept']:,} |"
        )
    md.extend([
        "",
        "## Record Type Distribution",
        *(f"- `{k}`: {v:,}" for k, v in record_type_counts.most_common()),
        "",
        "## Hazard Category Distribution",
        *(f"- `{k}`: {v:,}" for k, v in hazard_counts.most_common()),
        "",
        "## Excluded Non-Narrative Sources",
        "- **Harmonized MSHA (`sample.csv`):** Mine-level summary metrics, no incident narratives.",
        "- **UK HSE RIDDOR (`ridkind.xlsx`):** Aggregate national summary tables, no individual incident narratives.",
        "- **CDC / ATSDR:** Granular NTSIP chemical release narratives require restricted-use microdata request.",
    ])
    (REPORTS_DIR / "multi_source_preprocessing_report.md").write_text("\n".join(md), encoding="utf-8")
    print("Preprocessing complete. Report written to training_data/reports/multi_source_preprocessing_report.md")


if __name__ == "__main__":
    main()
