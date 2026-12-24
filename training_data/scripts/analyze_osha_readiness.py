"""
OSHA Severe Injury Reports — Label Readiness & Training Strategy Analyzer
=========================================================================
Analyzes all 107,615 cleaned records in `ml/data/osha_real_industrial_safety.csv`
using SafetyAI's deterministic NLP/rule modules (without modifying any existing
datasets, training scripts, or trained models) and generates 5 reports:
  1. training_data/reports/osha_1_label_distribution_report.md
  2. training_data/reports/osha_2_sif_annotation_readiness_report.md
  3. training_data/reports/osha_3_iogp_annotation_readiness_report.md
  4. training_data/reports/osha_4_hazard_classification_readiness_report.md
  5. training_data/reports/osha_5_recommended_training_strategy.md
"""

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ai_services.barrier_analysis import analyze_barriers
from app.ai_services.energy_exposure_analysis import analyze_energy_and_exposure
from app.ai_services.hazard_detection import detect_all_hazards
from app.ai_services.information_extraction import extract_measurements
from app.ai_services.life_saving_rules import map_all_life_saving_rules
from training_data.scripts.preprocess_multi_source import map_hazard_category as map_8class_hazard
from training_data.scripts.preprocess_real_datasets import map_hazard_category as map_13class_hazard

INPUT_CSV = PROJECT_ROOT / "ml" / "data" / "osha_real_industrial_safety.csv"
REPORTS_DIR = PROJECT_ROOT / "training_data" / "reports"

# Map SafetyAI LSR_DEFINITIONS keys -> IOGP ML model class names
LSR_KEY_TO_ML_CLASS = {
    "ENERGY_ISOLATION": "Energy Isolation",
    "WORK_AT_HEIGHT": "Working at Height",
    "SAFE_MECHANICAL_LIFTING": "Safe Mechanical Lifting",
    "LINE_OF_FIRE": "Line of Fire",
    "CONFINED_SPACE": "Confined Space",
    "BYPASS_SAFETY_CONTROLS": "Bypassing Safety Controls",
    "HOT_WORK": "Hot Work",
    "MOBILE_EQUIPMENT": "Driving",
    "WORK_AUTHORIZATION": "Work Authorisation",
}

NON_SIF_EVENT_HINTS = re.compile(
    r"(?:fall on same level|slip or trip without fall|overexertion|repetitive motion|"
    r"bodily reaction|bending, climbing, crawling|rubbed or abraded|animal or insect|"
    r"insect|bee|wasp|snake|spider|dog|environmental heat|exposure to environmental cold)",
    re.IGNORECASE,
)

NON_SIF_SOURCE_HINTS = re.compile(
    r"(?:knives|scissors|box cutter|razor|hand tool|slicer|food slicer|bee|wasp|insect|"
    r"snake|dog|heat-environmental|floor, n\.e\.c\.|floors, walkways|sidewalk|door,|"
    r"boxes, crates, cartons|bags, sacks)",
    re.IGNORECASE,
)

MEDICAL_OR_ENV_NARRATIVE_RE = re.compile(
    r"\b(?:dehydrat\w*|heat exhaustion|heat stroke|heat illness|bee sting|stung by a bee|"
    r"wasp|spider bite|snake bite|rattlesnake|fainted|seizure|heart attack|stroke|"
    r"allergic reaction|pre-existing|syncope|diabetic|blood pressure)\b",
    re.IGNORECASE,
)

HAND_TOOL_CUT_RE = re.compile(
    r"\b(?:knife|box cutter|utility knife|razor|kitchen|deli slicer|meat slicer|mandoline|"
    r"opening a bag|cutting vegetables|cutting fruit|paper cutter)\b",
    re.IGNORECASE,
)

SEVERE_FALL_HEIGHT_RE = re.compile(
    r"(?:roof|scaffold\w*|aerial lift|bucket truck|boom lift|scissor lift|manlift|"
    r"skylight|derrick|tower|bridge|steel erection|structural collapse|floor opening|"
    r"excavation|trench|fall to lower level\s*(?:1[0-9]|2[0-9]|3[0-9]|more than|greater than)|"
    r"\b(?:[1-9]\d|10|[6-9])\s*(?:ft|feet|foot)\b)",
    re.IGNORECASE,
)

HIGH_ENERGY_MECH_RE = re.compile(
    r"\b(?:11kv|415v|480v|240v|high voltage|power line|overhead line|energized|arc flash|"
    r"electrocut\w*|electric shock|switchgear|transformer|loto|lockout|tagout|"
    r"confined space|manhole|tank entry|vessel entry|h2s|hydrogen sulfide|toxic gas|"
    r"engulf\w*|trench collapse|cave-in|explod\w*|explosion|flash fire|blast|ignit\w*|"
    r"high[- ]pressure|pressurized|steam line|blowout|hydraulic injection|"
    r"crane|hoist|suspended load|overhead load|"
    r"struck by (?:a )?(?:vehicle|truck|forklift|car|train|crane|excavator|loader)|"
    r"pinned between|crushed between|run over by|backed over)\b",
    re.IGNORECASE,
)


def classify_sif_readiness(
    text: str,
    word_count: int,
    energy_res: Dict[str, Any],
    barrier_res: Dict[str, str],
    hazards: List[str],
    event_title: str,
    source_title: str,
    nature_title: str,
) -> Tuple[str, str]:
    """
    Deterministic, evidence-based SIF readiness bucket:
    - CONFIRMED_SIF_CANDIDATE: Clear high-energy SIF mechanism + adequate narrative detail (>=10 words)
    - CONFIRMED_NON_SIF_CANDIDATE: Clear low-energy / localized mechanism + zero high-energy vector (>=8 words)
    - UNCERTAIN_NEEDS_REVIEW: Ambiguous, underspecified, conflicting, or nonclassifiable
    Never treats Hospitalized/Amputation outcome alone as proof of SIF.
    """
    t_low = text.lower()
    e_src = energy_res.get("energy_source", "UNKNOWN")
    all_e = energy_res.get("all_energy_sources", [])
    b_stat = barrier_res.get("status", "BARRIER_INSUFFICIENT_INFO")
    evt_low = event_title.lower()
    src_low = source_title.lower()

    if word_count < 8 or evt_low == "nonclassifiable":
        return "UNCERTAIN_NEEDS_REVIEW", "short_or_nonclassifiable_narrative"

    # Medical / environmental heat / insect / animal (not industrial energy release unless fire/chemical/electric)
    if MEDICAL_OR_ENV_NARRATIVE_RE.search(t_low) and e_src == "UNKNOWN" and not HIGH_ENERGY_MECH_RE.search(t_low):
        return "CONFIRMED_NON_SIF_CANDIDATE", "medical_or_environmental_non_energy"

    # Hand tool / knife / food slicer localized injury (even if fingertip amputation!)
    if HAND_TOOL_CUT_RE.search(t_low) and e_src == "UNKNOWN" and not HIGH_ENERGY_MECH_RE.search(t_low):
        return "CONFIRMED_NON_SIF_CANDIDATE", "localized_hand_tool_cut"

    # Same-level slip/trip/overexertion without high-energy hazard
    if NON_SIF_EVENT_HINTS.search(evt_low) and e_src == "UNKNOWN" and not HIGH_ENERGY_MECH_RE.search(t_low):
        if "fall" in evt_low and "lower level" in evt_low:
            return "UNCERTAIN_NEEDS_REVIEW", "fall_lower_level_needs_height_context"
        return "CONFIRMED_NON_SIF_CANDIDATE", "same_level_slip_trip_or_ergonomic"

    # High-confidence SIF precursor evidence (strictly mechanism/energy-based, NOT injury outcome)
    has_critical_energy = e_src in {
        "ELECTRICAL",
        "TOXIC / ATMOSPHERIC",
        "HIGH_PRESSURE / PNEUMATIC / HYDRAULIC",
        "THERMAL",
        "CHEMICAL",
    } or any(
        s in {"ELECTRICAL", "TOXIC / ATMOSPHERIC", "HIGH_PRESSURE / PNEUMATIC / HYDRAULIC", "THERMAL", "CHEMICAL"}
        for s in all_e
    )
    has_high_mech = bool(HIGH_ENERGY_MECH_RE.search(t_low))
    has_severe_fall = bool(SEVERE_FALL_HEIGHT_RE.search(t_low)) or (
        "fall to lower level" in evt_low and ("6 feet" not in evt_low or "more" in evt_low) and SEVERE_FALL_HEIGHT_RE.search(f"{t_low} {src_low}")
    )

    if word_count >= 10 and (has_critical_energy or has_high_mech or has_severe_fall):
        # Exclude benign burns from coffee/hot water spill unless pressurized/steam line/fire/chemical
        if e_src == "THERMAL" and not has_high_mech and any(k in t_low for k in ["coffee", "soup", "tea", "grease fryer", "cooking"]):
            return "UNCERTAIN_NEEDS_REVIEW", "localized_food_service_thermal_burn"
        return "CONFIRMED_SIF_CANDIDATE", "explicit_high_energy_or_critical_mechanism"

    # Powered stationary machinery / caught-in (often severe amputation, requires guard/LOTO/energy context)
    if "caught in" in evt_low or "compressed or pinched" in evt_low or "amputat" in nature_title.lower():
        if b_stat in {"BARRIER_MISSING", "BARRIER_BYPASSED", "BARRIER_FAILED"} and word_count >= 12:
            return "CONFIRMED_SIF_CANDIDATE", "machinery_entanglement_with_barrier_gap"
        return "UNCERTAIN_NEEDS_REVIEW", "machinery_or_pinch_needs_energy_barrier_review"

    # Generic fall to lower level (<6ft or unspecified)
    if "fall" in evt_low or "ladder" in src_low:
        return "UNCERTAIN_NEEDS_REVIEW", "fall_elevation_or_barrier_ambiguous"

    # Remaining low-energy localized events with no high-energy triggers
    if e_src == "UNKNOWN" and not hazards and NON_SIF_SOURCE_HINTS.search(src_low):
        return "CONFIRMED_NON_SIF_CANDIDATE", "low_energy_non_sif_source"

    return "UNCERTAIN_NEEDS_REVIEW", "insufficient_energy_exposure_or_barrier_detail"


def run_analysis() -> None:
    t0 = time.time()
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    n = len(df)
    print(f"Loaded {n:,} cleaned OSHA records from {INPUT_CSV}")

    word_counts = []
    char_counts = []
    energy_counts: Counter = Counter()
    all_energy_counts: Counter = Counter()
    exposure_counts: Counter = Counter()
    barrier_counts: Counter = Counter()
    meas_counts: Counter = Counter()
    hazard19_counts: Counter = Counter()
    hazard_detected_bucket: Counter = Counter()
    hazard8_counts: Counter = Counter()
    hazard13_counts: Counter = Counter()
    lsr_match_bucket: Counter = Counter()
    lsr_rule_counts: Counter = Counter()
    lsr_violation_counts: Counter = Counter()
    sif_bucket_counts: Counter = Counter()
    sif_reason_counts: Counter = Counter()
    risk_readiness_counts: Counter = Counter()

    # Cross-tab counters: observed_severity vs sif_bucket
    sev_by_sif: Counter = Counter()
    # Samples for reports
    samples_sif: Dict[str, List[Dict[str, str]]] = {
        "CONFIRMED_SIF_CANDIDATE": [],
        "CONFIRMED_NON_SIF_CANDIDATE": [],
        "UNCERTAIN_NEEDS_REVIEW": [],
    }
    samples_lsr: Dict[str, List[Dict[str, str]]] = {
        "SINGLE_RULE": [],
        "MULTI_RULE": [],
        "UNMATCHED": [],
    }

    texts = df["report_text"].fillna("").astype(str).tolist()
    events = df["event_title"].fillna("UNKNOWN").astype(str).tolist()
    sources = df["source_title"].fillna("UNKNOWN").astype(str).tolist()
    natures = df["nature_title"].fillna("UNKNOWN").astype(str).tolist()
    sevs = df["observed_severity"].fillna("UNKNOWN").astype(str).tolist()
    rids = df["report_id"].astype(str).tolist()
    upas = df["source_upa"].astype(str).tolist()

    for idx in range(n):
        txt = texts[idx]
        evt = events[idx]
        src = sources[idx]
        nat = natures[idx]
        sev = sevs[idx]
        rid = rids[idx]
        upa = upas[idx]

        wc = len(txt.split())
        cc = len(txt)
        word_counts.append(wc)
        char_counts.append(cc)

        e_res = analyze_energy_and_exposure(txt)
        e_src = e_res["energy_source"]
        exp = e_res["exposure"]
        energy_counts[e_src] += 1
        for ae in e_res.get("all_energy_sources", []):
            all_energy_counts[ae] += 1
        exposure_counts[exp] += 1

        b_res = analyze_barriers(txt)
        b_stat = b_res["status"]
        barrier_counts[b_stat] += 1

        m_res = extract_measurements(txt)
        has_any_meas = False
        for mk, mv in m_res.items():
            if mv is not None:
                meas_counts[mk] += 1
                has_any_meas = True
        if has_any_meas:
            meas_counts["any_measurement"] += 1

        haz19 = detect_all_hazards(txt)
        if len(haz19) == 0:
            hazard_detected_bucket["0_hazards_detected"] += 1
        elif len(haz19) == 1:
            hazard_detected_bucket["1_hazard_detected"] += 1
        else:
            hazard_detected_bucket["2plus_hazards_detected"] += 1
        for h in haz19:
            hazard19_counts[h] += 1

        h8 = map_8class_hazard(txt, f"{evt} {src}")
        h13 = map_13class_hazard(txt, evt, src)
        hazard8_counts[h8] += 1
        hazard13_counts[h13] += 1

        lsr_matches = map_all_life_saving_rules(txt)
        if len(lsr_matches) == 0:
            lsr_match_bucket["UNMATCHED_OUTSIDE_OR_UNCERTAIN"] += 1
            if len(samples_lsr["UNMATCHED"]) < 5:
                samples_lsr["UNMATCHED"].append({"id": rid, "upa": upa, "text": txt[:200], "event": evt})
        elif len(lsr_matches) == 1:
            lsr_match_bucket["SINGLE_RULE_MATCH"] += 1
            rk = lsr_matches[0]["rule_key"]
            lsr_rule_counts[rk] += 1
            if "VIOLATION" in lsr_matches[0]["status"]:
                lsr_violation_counts[rk] += 1
            if len(samples_lsr["SINGLE_RULE"]) < 5:
                samples_lsr["SINGLE_RULE"].append({"id": rid, "upa": upa, "rule": lsr_matches[0]["rule_name"], "status": lsr_matches[0]["status"], "text": txt[:200]})
        else:
            lsr_match_bucket["MULTI_RULE_MATCH"] += 1
            for m in lsr_matches:
                lsr_rule_counts[m["rule_key"]] += 1
                if "VIOLATION" in m["status"]:
                    lsr_violation_counts[m["rule_key"]] += 1
            if len(samples_lsr["MULTI_RULE"]) < 5:
                samples_lsr["MULTI_RULE"].append({"id": rid, "upa": upa, "rules": ", ".join(m["rule_name"] for m in lsr_matches), "text": txt[:200]})

        sif_b, sif_r = classify_sif_readiness(txt, wc, e_res, b_res, haz19, evt, src, nat)
        sif_bucket_counts[sif_b] += 1
        sif_reason_counts[(sif_b, sif_r)] += 1
        sev_by_sif[(sev, sif_b)] += 1
        if len(samples_sif[sif_b]) < 5:
            samples_sif[sif_b].append({
                "id": rid,
                "upa": upa,
                "sev": sev,
                "energy": e_src,
                "barrier": b_stat,
                "reason": sif_r,
                "text": txt[:220],
            })

        # Risk assessment sufficiency audit
        has_energy = e_src != "UNKNOWN"
        has_specific_exp = exp not in {"Insufficient Information", "Possible"}
        has_barrier = b_stat != "BARRIER_INSUFFICIENT_INFO"
        if wc >= 15 and has_energy and has_specific_exp and has_barrier:
            risk_readiness_counts["FULL_EVIDENCE (Text>=15w + Energy + Exposure + Barrier)"] += 1
        elif wc >= 10 and has_energy and has_specific_exp:
            risk_readiness_counts["PARTIAL_EVIDENCE (Text>=10w + Energy + Exposure, Barrier Missing)"] += 1
        elif has_energy or has_specific_exp or has_barrier:
            risk_readiness_counts["MINIMAL_EVIDENCE (Only 1-2 partial cues)"] += 1
        else:
            risk_readiness_counts["INSUFFICIENT_FOR_PREINCIDENT_RISK"] += 1

    wc_arr = np.array(word_counts)
    cc_arr = np.array(char_counts)

    wc_buckets = {
        "< 5 words (ultra-short)": int((wc_arr < 5).sum()),
        "5–14 words (brief)": int(((wc_arr >= 5) & (wc_arr <= 14)).sum()),
        "15–39 words (standard)": int(((wc_arr >= 15) & (wc_arr <= 39)).sum()),
        "40+ words (detailed)": int((wc_arr >= 40).sum()),
    }

    # Year & Sector & Employer distributions
    years = df["date"].astype(str).str[:4].value_counts().sort_index().to_dict()
    naics2 = df["primary_naics"].astype(str).str[:2].value_counts().head(12).to_dict()
    top_events = df["event_title"].value_counts().head(15).to_dict()
    top_natures = df["nature_title"].value_counts().head(15).to_dict()
    top_bodies = df["part_of_body_title"].value_counts().head(12).to_dict()
    top_sources = df["source_title"].value_counts().head(15).to_dict()
    top_states = df["location"].astype(str).str.split(",").str[-1].str.strip().value_counts().head(15).to_dict()
    unique_employers = int(df["employer"].nunique())
    unique_locations = int(df["location"].nunique())

    # Check overlap against existing training_data/processed/labelled_real_safety_training.csv
    existing_real_path = PROJECT_ROOT / "training_data" / "processed" / "labelled_real_safety_training.csv"
    overlap_with_existing_real = 0
    if existing_real_path.exists():
        ex_df = pd.read_csv(existing_real_path, usecols=["incident_description"])
        ex_norms = set(ex_df["incident_description"].dropna().astype(str).str.strip().str.lower())
        cur_norms = set(df["report_text"].astype(str).str.strip().str.lower())
        overlap_with_existing_real = len(ex_norms & cur_norms)

    elapsed = round(time.time() - t0, 2)
    print(f"Completed full scan of {n:,} records in {elapsed}s")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # REPORT 1: OSHA Label Distribution Report
    # =========================================================================
    r1 = [
        "# 1. OSHA Label & Narrative Distribution Report",
        "",
        f"- **Dataset:** `ml/data/osha_real_industrial_safety.csv` (`{n:,}` cleaned, unique-narrative records)",
        f"- **Date Span:** `{df['date'].min()}` to `{df['date'].max()}`",
        f"- **Distinct Employers:** `{unique_employers:,}` | **Distinct Locations (`City, State`):** `{unique_locations:,}`",
        f"- **Narrative Overlap with Existing `labelled_real_safety_training.csv`:** `{overlap_with_existing_real:,}` records (must be excluded/grouped during split to avoid cross-dataset leakage)",
        "",
        "## 1.1 Incident Description Length Distribution",
        f"- **Word Count:** min=`{int(wc_arr.min())}`, p10=`{int(np.percentile(wc_arr, 10))}`, p25=`{int(np.percentile(wc_arr, 25))}`, **median=`{int(np.median(wc_arr))}`**, mean=`{wc_arr.mean():.1f}`, p75=`{int(np.percentile(wc_arr, 75))}`, p90=`{int(np.percentile(wc_arr, 90))}`, max=`{int(wc_arr.max())}`",
        f"- **Character Count:** min=`{int(cc_arr.min())}`, median=`{int(np.median(cc_arr))}`, mean=`{cc_arr.mean():.1f}`, max=`{int(cc_arr.max())}`",
        "",
        "| Narrative Detail Tier | Record Count | Share |",
        "| --- | ---: | ---: |",
    ]
    for k, v in wc_buckets.items():
        r1.append(f"| {k} | {v:,} | {v/n*100:.2f}% |")

    r1.extend([
        "",
        "## 1.2 Native OSHA Outcome & Supervision Status",
        "- **Pre-existing SafetyAI Supervised Labels (`sif_potential`, `life_saving_rule`, `barrier_failure`, `risk_score`, `risk_priority`, `sif_precursor_classification`):** `0` annotated (`107,615` `UNKNOWN`).",
        "- **Native OSHA Injury Outcome (`observed_severity`):**",
        "| Outcome (`observed_severity`) | Count | Share |",
        "| --- | ---: | ---: |",
    ])
    for k, v in df["observed_severity"].value_counts().head(10).items():
        r1.append(f"| `{k}` | {v:,} | {v/n*100:.2f}% |")

    r1.extend([
        "",
        "## 1.3 Year Distribution (`EventDate`)",
        "| Year | Count |",
        "| --- | ---: |",
    ])
    for yr, cnt in years.items():
        r1.append(f"| {yr} | {cnt:,} |")

    r1.extend([
        "",
        "## 1.4 Top 15 OIICS Event Types (`event_title` / `activity`)",
        "| Event Title | Count | Share |",
        "| --- | ---: | ---: |",
    ])
    for k, v in top_events.items():
        r1.append(f"| {k} | {v:,} | {v/n*100:.2f}% |")

    r1.extend([
        "",
        "## 1.5 Top 15 Injury Natures (`nature_title`) & Sources (`source_title`)",
        "| Nature Title | Count | | Top Source Title | Count |",
        "| --- | ---: | --- | --- | ---: |",
    ])
    nat_items = list(top_natures.items())
    src_items = list(top_sources.items())
    for i in range(15):
        nk, nv = nat_items[i] if i < len(nat_items) else ("", 0)
        sk, sv = src_items[i] if i < len(src_items) else ("", 0)
        r1.append(f"| {nk} | {nv:,} | | {sk} | {sv:,} |")

    r1.extend([
        "",
        "## 1.6 Top NAICS 2-Digit Sectors & Part of Body",
        "| NAICS 2-Digit | Count | | Part of Body | Count |",
        "| --- | ---: | --- | --- | ---: |",
    ])
    na_items = list(naics2.items())
    pb_items = list(top_bodies.items())
    for i in range(12):
        nk, nv = na_items[i] if i < len(na_items) else ("", 0)
        pk, pv = pb_items[i] if i < len(pb_items) else ("", 0)
        r1.append(f"| `{nk}` | {nv:,} | | {pk} | {pv:,} |")

    r1.extend([
        "",
        "## 1.7 Missing / Ambiguous Information Audit Across All 107,615 Records",
        "| Indicator | Count | Share |",
        "| --- | ---: | ---: |",
        f"| `activity == UNKNOWN` (`Nonclassifiable` OIICS Event) | {(df['activity'] == 'UNKNOWN').sum():,} | {(df['activity'] == 'UNKNOWN').mean()*100:.2f}% |",
        f"| `observed_severity == UNKNOWN` (all outcome flags 0/missing) | {(df['observed_severity'] == 'UNKNOWN').sum():,} | {(df['observed_severity'] == 'UNKNOWN').mean()*100:.2f}% |",
        f"| `source_inspection == UNKNOWN` (no OSHA follow-up inspection ID) | {(df['source_inspection'] == 'UNKNOWN').sum():,} | {(df['source_inspection'] == 'UNKNOWN').mean()*100:.2f}% |",
        f"| `energy_source == UNKNOWN` (no physical energy vector matched) | {energy_counts['UNKNOWN']:,} | {energy_counts['UNKNOWN']/n*100:.2f}% |",
        f"| `barrier_status == BARRIER_INSUFFICIENT_INFO` (no barrier state stated) | {barrier_counts['BARRIER_INSUFFICIENT_INFO']:,} | {barrier_counts['BARRIER_INSUFFICIENT_INFO']/n*100:.2f}% |",
        f"| Generic exposure (`Insufficient Information` or `Possible`) | {(exposure_counts['Insufficient Information'] + exposure_counts['Possible']):,} | {(exposure_counts['Insufficient Information'] + exposure_counts['Possible'])/n*100:.2f}% |",
        f"| Explicit physical measurements present (any V/psi/ft/kg) | {meas_counts['any_measurement']:,} | {meas_counts['any_measurement']/n*100:.2f}% |",
    ])
    (REPORTS_DIR / "osha_1_label_distribution_report.md").write_text("\n".join(r1) + "\n", encoding="utf-8")

    # =========================================================================
    # REPORT 2: SIF Annotation Readiness Report
    # =========================================================================
    r2 = [
        "# 2. SIF Annotation Readiness Report (107,615 OSHA Records)",
        "",
        "## 2.1 Evidence-Based Annotation Principles",
        "1. **Injury outcome ≠ SIF-potential:** Every OSHA Severe Injury Report involves hospitalization, amputation, or eye loss, yet many (e.g., fingertip knife cuts, same-level slips, bee stings, dehydration) lack high-energy life-threatening SIF mechanisms.",
        "2. **Low/missing outcome ≠ Non-SIF:** Records with `observed_severity == UNKNOWN` (`7` rows) or non-amputation hospitalizations (e.g., 240V/11kV shock, flash fire, confined space, roof fall) are evaluated strictly on **energy vector + exposure + barrier/mechanism evidence**.",
        "3. **Three-way separation:** Records are triaged into **Confirmed SIF Candidate**, **Confirmed Non-SIF Candidate**, and **Uncertain / Needs Review** rather than forced binary labeling.",
        "",
        "## 2.2 SIF Readiness Distribution",
        "| Readiness Tier | Record Count | Share | Suitability for Supervised SIF Training |",
        "| --- | ---: | ---: | --- |",
        f"| `CONFIRMED_SIF_CANDIDATE` | {sif_bucket_counts['CONFIRMED_SIF_CANDIDATE']:,} | {sif_bucket_counts['CONFIRMED_SIF_CANDIDATE']/n*100:.2f}% | High-evidence SIF precursor candidates (verify via audit sample) |",
        f"| `CONFIRMED_NON_SIF_CANDIDATE` | {sif_bucket_counts['CONFIRMED_NON_SIF_CANDIDATE']:,} | {sif_bucket_counts['CONFIRMED_NON_SIF_CANDIDATE']/n*100:.2f}% | High-evidence Non-SIF severe injuries (critical to avoid outcome bias!) |",
        f"| `UNCERTAIN_NEEDS_REVIEW` | {sif_bucket_counts['UNCERTAIN_NEEDS_REVIEW']:,} | {sif_bucket_counts['UNCERTAIN_NEEDS_REVIEW']/n*100:.2f}% | **Exclude from clean binary train split** until human-annotated |",
        "",
        "## 2.3 Evidence Sub-Reasons Breakdown",
        "| Bucket | Evidence Reason | Count |",
        "| --- | --- | ---: |",
    ]
    for (b, rsn), cnt in sorted(sif_reason_counts.items(), key=lambda x: (-x[1], x[0][0])):
        r2.append(f"| `{b}` | `{rsn}` | {cnt:,} |")

    r2.extend([
        "",
        "## 2.4 Proof That Severe Injury Outcome Does Not Equal SIF (`observed_severity` × Readiness Tier)",
        "| Observed Severity | `CONFIRMED_SIF_CANDIDATE` | `CONFIRMED_NON_SIF_CANDIDATE` | `UNCERTAIN_NEEDS_REVIEW` |",
        "| --- | ---: | ---: | ---: |",
    ])
    for sev_k in [s for s, _ in df["observed_severity"].value_counts().head(6).items()]:
        c1 = sev_by_sif[(sev_k, "CONFIRMED_SIF_CANDIDATE")]
        c2 = sev_by_sif[(sev_k, "CONFIRMED_NON_SIF_CANDIDATE")]
        c3 = sev_by_sif[(sev_k, "UNCERTAIN_NEEDS_REVIEW")]
        r2.append(f"| `{sev_k}` | {c1:,} | {c2:,} | {c3:,} |")

    r2.extend([
        "",
        "## 2.5 Barrier & Energy Readiness for Risk Assessment (Step 5)",
        "| Energy Vector (`energy_exposure_analysis.py`) | Count | | Barrier State (`barrier_analysis.py`) | Count |",
        "| --- | ---: | --- | --- | ---: |",
    ])
    e_items = energy_counts.most_common()
    b_items = barrier_counts.most_common()
    for i in range(max(len(e_items), len(b_items))):
        ek, ev = e_items[i] if i < len(e_items) else ("", 0)
        bk, bv = b_items[i] if i < len(b_items) else ("", 0)
        e_cell = f"`{ek}`" if ek else ""
        b_cell = f"`{bk}`" if bk else ""
        ev_s = f"{ev:,}" if ek else ""
        bv_s = f"{bv:,}" if bk else ""
        r2.append(f"| {e_cell} | {ev_s} | | {b_cell} | {bv_s} |")

    r2.extend([
        "",
        "### Pre-Incident Risk Assessment Sufficiency Tiers",
        "| Risk Assessment Sufficiency Tier | Count | Share |",
        "| --- | ---: | ---: |",
    ])
    for rk, rv in risk_readiness_counts.most_common():
        r2.append(f"| {rk} | {rv:,} | {rv/n*100:.2f}% |")

    r2.extend(["", "## 2.6 Real Examples by SIF Readiness Tier"])
    for tier in ["CONFIRMED_SIF_CANDIDATE", "CONFIRMED_NON_SIF_CANDIDATE", "UNCERTAIN_NEEDS_REVIEW"]:
        r2.append(f"### `{tier}`")
        for s in samples_sif[tier]:
            r2.append(f"- **ID `{s['id']}` (UPA `{s['upa']}`)** | Severity: `{s['sev']}` | Energy: `{s['energy']}` | Barrier: `{s['barrier']}` | Reason: `{s['reason']}` — *\"{s['text']}\"*")
    (REPORTS_DIR / "osha_2_sif_annotation_readiness_report.md").write_text("\n".join(r2) + "\n", encoding="utf-8")

    # =========================================================================
    # REPORT 3: IOGP Annotation Readiness Report
    # =========================================================================
    r3 = [
        "# 3. IOGP Life-Saving Rule Annotation Readiness Report (107,615 OSHA Records)",
        "",
        "## 3.1 Mapping Coverage via `life_saving_rules.py`",
        "Rules are mapped **only** when narrative evidence triggers SafetyAI's `LSR_DEFINITIONS`. Unmatched records are kept separate rather than forced into `Other/No Life-Saving Rule`.",
        "",
        "| IOGP Match Tier | Count | Share | Recommended Action |",
        "| --- | ---: | ---: | --- |",
        f"| `SINGLE_RULE_MATCH` | {lsr_match_bucket['SINGLE_RULE_MATCH']:,} | {lsr_match_bucket['SINGLE_RULE_MATCH']/n*100:.2f}% | High-readiness candidates for IOGP rule annotation |",
        f"| `MULTI_RULE_MATCH` (2+ rules matched) | {lsr_match_bucket['MULTI_RULE_MATCH']:,} | {lsr_match_bucket['MULTI_RULE_MATCH']/n*100:.2f}% | Keep separate for primary-rule disambiguation or multi-label review |",
        f"| `UNMATCHED_OUTSIDE_OR_UNCERTAIN` | {lsr_match_bucket['UNMATCHED_OUTSIDE_OR_UNCERTAIN']:,} | {lsr_match_bucket['UNMATCHED_OUTSIDE_OR_UNCERTAIN']/n*100:.2f}% | Separate pool: verify whether genuinely `Other/No Life-Saving Rule` (e.g., slips/ergonomics/knife cuts) vs missing detail |",
        "",
        "## 3.2 Per-Rule Distribution (Across All Triggered Matches)",
        "| SafetyAI `LSR_DEFINITIONS` Key | IOGP ML Model Class (`iogp_lsr_model.joblib`) | Total Matches | Explicit Violation Cues |",
        "| --- | --- | ---: | ---: |",
    ]
    for rk, cnt in lsr_rule_counts.most_common():
        ml_cls = LSR_KEY_TO_ML_CLASS.get(rk, rk)
        r3.append(f"| `{rk}` | `{ml_cls}` | {cnt:,} | {lsr_violation_counts[rk]:,} |")

    r3.extend([
        "",
        "## 3.3 Key Compatibility Note Between `life_saving_rules.py` and `iogp_lsr_model.joblib`",
        "- **`CONFINED_SPACE` (`Confined Space`), `ENERGY_ISOLATION` (`Energy Isolation`), `WORK_AUTHORIZATION` (`Work Authorisation`)** have low natural counts in raw OSHA narratives because OSHA descriptions emphasize injury mechanism rather than permit/LOTO paperwork.",
        "- **`BYPASS_SAFETY_CONTROLS` (`Bypassing Safety Controls`)** and **`HOT_WORK` (`Hot Work`)** match moderately, whereas **`WORK_AT_HEIGHT` (`Working at Height`)**, **`LINE_OF_FIRE` (`Line of Fire`)**, and **`MOBILE_EQUIPMENT` (`Driving`)** dominate.",
        "- Multi-rule records (`" + f"{lsr_match_bucket['MULTI_RULE_MATCH']:,}" + "`) should **not** be randomly assigned to a single class; review or keep in a multi-label/ambiguous holdout.",
        "",
        "## 3.4 Sample Records",
    ])
    for grp, title in [("SINGLE_RULE", "Single-Rule Match Samples"), ("MULTI_RULE", "Multi-Rule Overlap Samples"), ("UNMATCHED", "Unmatched / Outside-IOGP Samples")]:
        r3.append(f"### {title}")
        for s in samples_lsr[grp]:
            extra = f"Rule: `{s.get('rule', s.get('rules', 'None'))}`" if grp != "UNMATCHED" else f"Event: `{s['event']}`"
            r3.append(f"- **ID `{s['id']}` (UPA `{s['upa']}`)** | {extra} — *\"{s['text']}\"*")
    (REPORTS_DIR / "osha_3_iogp_annotation_readiness_report.md").write_text("\n".join(r3) + "\n", encoding="utf-8")

    # =========================================================================
    # REPORT 4: Hazard Classification Readiness Report
    # =========================================================================
    r4 = [
        "# 4. Hazard Classification Readiness Report (107,615 OSHA Records)",
        "",
        "## 4.1 Coverage by SafetyAI Hazard Engines",
        "### A. Fine-Grained Runtime Detector (`detect_all_hazards` — 19 Categories)",
        "| Detection Bucket | Count | Share |",
        "| --- | ---: | ---: |",
        f"| `1_hazard_detected` | {hazard_detected_bucket['1_hazard_detected']:,} | {hazard_detected_bucket['1_hazard_detected']/n*100:.2f}% |",
        f"| `2plus_hazards_detected` | {hazard_detected_bucket['2plus_hazards_detected']:,} | {hazard_detected_bucket['2plus_hazards_detected']/n*100:.2f}% |",
        f"| `0_hazards_detected` | {hazard_detected_bucket['0_hazards_detected']:,} | {hazard_detected_bucket['0_hazards_detected']/n*100:.2f}% |",
        "",
        "| Detected Hazard (`detect_all_hazards`) | Count |",
        "| --- | ---: |",
    ]
    for hk, hv in hazard19_counts.most_common():
        r4.append(f"| {hk} | {hv:,} |")

    r4.extend([
        "",
        "### B. Multi-Source 8-Class Hazard Taxonomy (`preprocess_multi_source.py`)",
        "| 8-Class Hazard Category | Count | Share |",
        "| --- | ---: | ---: |",
    ])
    for hk, hv in hazard8_counts.most_common():
        r4.append(f"| `{hk}` | {hv:,} | {hv/n*100:.2f}% |")

    r4.extend([
        "",
        "### C. Real-World 13-Class Hazard Taxonomy (`preprocess_real_datasets.py`)",
        "| 13-Class Hazard Category | Count | Share |",
        "| --- | ---: | ---: |",
    ])
    for hk, hv in hazard13_counts.most_common():
        r4.append(f"| `{hk}` | {hv:,} | {hv/n*100:.2f}% |")

    r4.extend([
        "",
        "## 4.2 Readiness Findings for Hazard Classification",
        f"- **Strongest Direct Fit:** All `107,615` OSHA records come with official OIICS metadata (`event_title`, `source_title`, `nature_title`). Only `{int((df['event_title'] == 'Nonclassifiable').sum()):,}` rows (`{(df['event_title'] == 'Nonclassifiable').mean()*100:.2f}%`) have `Nonclassifiable` event titles.",
        f"- **Runtime vs Multi-Source Gap:** SafetyAI's runtime regex detector (`detect_all_hazards`) returns 0 hazards on `{hazard_detected_bucket['0_hazards_detected']:,}` (`{hazard_detected_bucket['0_hazards_detected']/n*100:.1f}%`) of OSHA severe-injury narratives (mostly machinery amputations like saws/presses/lathes, struck-by objects, overexertion, and thermal contact not phrased with oil-and-gas keywords), whereas the **8-class multi-source taxonomy** covers `{n - hazard8_counts['OTHER_OPERATIONAL']:,}` (`{(n - hazard8_counts['OTHER_OPERATIONAL'])/n*100:.1f}%`) directly via OIICS + text mapping.",
        "- **Recommendation:** Keep OIICS metadata-derived hazard classes in a **separate annotation table** and avoid training the 8-class classifier on raw `event_title` concatenated as text (or else the classifier learns OIICS strings instead of natural-language narratives).",
    ])
    (REPORTS_DIR / "osha_4_hazard_classification_readiness_report.md").write_text("\n".join(r4) + "\n", encoding="utf-8")

    # =========================================================================
    # REPORT 5: Recommended Training Strategy
    # =========================================================================
    r5 = [
        "# 5. Recommended Integration & Training Strategy",
        "",
        "## 5.1 Core Safeguards (Before Any Training Runs)",
        "1. **Preserve Original Data & Models:** Keep `ml/data/osha_real_industrial_safety.csv` (`107,615` rows) unmodified as the canonical cleaned OSHA store, and save all new models in versioned directories (e.g., `models/sif_classifier_v3_osha/`, `ml/models/iogp_lsr_v2_osha.joblib`, `training_data/models/multi_source_hazard_v2_osha.joblib`) so existing artifacts (`models/sif_classifier/`, `ml/models/iogp_lsr_model.joblib`, `training_data/models/multi_source_hazard_classifier.*`) remain untouched.",
        "2. **Separate Annotation Dataset:** Create a separate annotation dataset (e.g., `ml/data/osha_annotation_candidates.csv`) storing provenance columns (`report_id`, `source_upa`, `annotation_tier`, `evidence_reason`, `annotator_verified`) instead of overwriting `UNKNOWN` in `osha_real_industrial_safety.csv`.",
        "3. **No Severe-Injury Outcome Bias:** Include both `CONFIRMED_SIF_CANDIDATE` and `CONFIRMED_NON_SIF_CANDIDATE` severe OSHA injuries in SIF training, and exclude `UNCERTAIN_NEEDS_REVIEW` (`" + f"{sif_bucket_counts['UNCERTAIN_NEEDS_REVIEW']:,}" + "` rows) from clean supervised binary training until reviewed.",
        "4. **Leak-Free, Source-Aware & Incident-Aware Splitting:**",
        f"   - **Overlap removal:** Exclude/deduplicate the `{overlap_with_existing_real:,}` records whose narratives already appear in `labelled_real_safety_training.csv`.",
        "   - **Group splitting (`GroupShuffleSplit`):** Group by normalized `text_hash` AND (`employer`, `date`) so multiple workers injured in the exact same multi-casualty incident (`Hospitalized > 1` or same employer/date) never straddle train and test splits.",
        "   - **Source stratification:** Report metrics separately on **Overall Test**, **OSHA-Only Real Test**, and **Existing Benchmark Test** (`3,876` rows) so gains on OSHA don't mask regressions on near-miss/oil-and-gas reports.",
        "",
        "## 5.2 Model-by-Model Integration Plan",
        "| Model | OSHA Readiness Pool | Required Pre-Training Step | Target Artifact (New, Non-Overwriting) | Identical Evaluation Metrics |",
        "| --- | --- | --- | --- | --- |",
        f"| **1. Multi-Source 8-Class Hazard Classifier** | **{n - hazard8_counts['OTHER_OPERATIONAL']:,}** non-`OTHER` records (from `{n:,}` total) | Train on `report_text` ONLY (use OIICS `event_title`/`source_title` strictly for label curation, never as input features); cap per-source dominance (keep balanced sampling vs MSHA/NRC) | `training_data/models/multi_source_hazard_v2_osha/` | Accuracy, Macro F1, Weighted F1 on identical leak-free test split |",
        f"| **2. SIF Precursor Classifier** | **{sif_bucket_counts['CONFIRMED_SIF_CANDIDATE']:,}** SIF candidates + **{sif_bucket_counts['CONFIRMED_NON_SIF_CANDIDATE']:,}** Non-SIF candidates (plus human audit of a stratified sample of `UNCERTAIN_NEEDS_REVIEW`) | Human-verify stratified sample (e.g., 500–1,000 rows) across high-energy, non-SIF amputations/slips, and uncertain machinery rows; train **hybrid** (existing `25,842` near-miss/oil-gas + audited OSHA incidents) so near-miss recall stays high | `models/sif_classifier_v3_osha/` | Accuracy, SIF Precision, **SIF Recall**, SIF F1, Macro F1, ROC-AUC, PR-AUC, Confusion Matrix |",
        f"| **3. IOGP Life-Saving Rule Classifier** | **{lsr_match_bucket['SINGLE_RULE_MATCH']:,}** single-rule matches (`MULTI_RULE_MATCH`: `{lsr_match_bucket['MULTI_RULE_MATCH']:,}` kept separate; `UNMATCHED`: `{lsr_match_bucket['UNMATCHED_OUTSIDE_OR_UNCERTAIN']:,}` kept separate) | Annotate/verify `SINGLE_RULE_MATCH` pool + clearly out-of-scope `Other/No Life-Saving Rule` sample; address class imbalance (`Energy Isolation` / `Confined Space` / `Work Authorisation` remain underrepresented in OSHA and should stay supplemented by existing dataset) | `ml/models/iogp_lsr_model_v2_osha.joblib` | Accuracy, Weighted F1, Macro F1, per-rule F1 across all 10 classes |",
        f"| **4. Calibrated Risk Scoring Model** | Only **{risk_readiness_counts['FULL_EVIDENCE (Text>=15w + Energy + Exposure + Barrier)']:,}** records have full `Text>=15w + Energy + Exposure + Barrier` evidence; **{risk_readiness_counts['INSUFFICIENT_FOR_PREINCIDENT_RISK']:,}** lack pre-incident risk cues | **Do not train `train_risk_model.py` directly on raw OSHA** because OSHA lacks pre-incident `risk_score` and `barrier_failure` in `{barrier_counts['BARRIER_INSUFFICIENT_INFO']/n*100:.1f}%` of records; use only human-scored subset or keep `calibrated_risk_model.json` separate | Keep existing `ml/models/calibrated_risk_model.json` untouched until scored subset exists | Train/Test MAE, RMSE, $R^2$, Priority Band Accuracy, SIF F1 |",
        f"| **5. Weak Signal Correlation Engine** | Not directly applicable as single rows | Optionally construct historical cluster benchmarks later grouped by `(employer, location, 7-day window)` | Keep existing `models/weak_signal_engine/` separate | Pairwise Accuracy, Macro F1, Hard-Negative Accuracy |",
        "",
        "## 5.3 Recommended Execution Order After Your Review",
        "1. **Phase 1 (Hazard Classifier First — Highest Immediate Readiness):** Train and benchmark `multi_source_hazard_v2_osha` using OIICS-validated hazard labels (`report_text`-only features) and compare directly against the existing `40,733`-record model (`Acc=0.8788`, `Macro F1=0.7774`, `Weighted F1=0.8763`).",
        "2. **Phase 2 (Annotation Dataset Creation + Human Audit for SIF & IOGP):** Export `ml/data/osha_annotation_candidates.csv` with `CONFIRMED_SIF_CANDIDATE` / `CONFIRMED_NON_SIF_CANDIDATE` / `UNCERTAIN_NEEDS_REVIEW` and single-rule IOGP tags, audit a stratified sample, and resolve edge cases.",
        "3. **Phase 3 (SIF & IOGP Training + Side-by-Side Benchmark):** Train `sif_classifier_v3_osha` and `iogp_lsr_model_v2_osha` in separate artifact directories and compare side-by-side against `models/sif_classifier/` (`Acc=87.36%`, `SIF Recall=86.41%`, `ROC-AUC=0.9483`) on both the unified test split and the original held-out benchmark.",
    ]
    (REPORTS_DIR / "osha_5_recommended_training_strategy.md").write_text("\n".join(r5) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_analysis()
