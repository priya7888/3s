"""
Step A: NLP and Entity Extraction for Safety Observations.
Reuses existing platform extractors and enriches with substance,
unsafe_act, unsafe_condition, and potential_consequence while
preserving original record_id and sentence.
"""

import re
from typing import Any, Dict, List, Optional

from ..information_extraction import extract_safety_information
from ..hazard_detection import detect_hazard, detect_all_hazards
from ..energy_exposure_analysis import analyze_energy_and_exposure
from ..barrier_analysis import analyze_barriers

_SUBSTANCE_PATTERNS = [
    ("flammable gas", re.compile(r"\b(gas|lpg|propane|butane|methane|hydrocarbon|natural\s+gas|lng|cng|vapor|vapour)\b", re.I)),
    ("oil/fuel", re.compile(r"\b(oil|diesel|fuel|lubricant|hydraulic\s+fluid|grease)\b", re.I)),
    ("corrosive acid/caustic", re.compile(r"\b(acid|caustic|alkali|corrosive|h2s|hydrogen\s+sulfide|chlorine|ammonia|chemical|solvent)\b", re.I)),
    ("steam", re.compile(r"\b(steam)\b", re.I)),
]

_EQUIPMENT_PATTERNS = re.compile(
    r"\b(processing\s+unit|compressor|storage\s+tank|heat\s+exchanger|switchgear(?:\s+panel)?|"
    r"mcc\s+cabinet|busbar|breaker|conveyor(?:\s+belt)?|overhead\s+crane|crane|forklift|"
    r"scaffold(?:\s+platform)?|ladder|reactor\s+vessel|vessel|manhole|pump(?:\s+[a-z0-9-]+)?|"
    r"relief\s+valve|isolation\s+valve|valve|flange|manifold|pipeline|pipe|hose|boiler|motor|eyewash)\b",
    re.I,
)

_LOCATION_PATTERNS = re.compile(
    r"\b(processing\s+unit(?:\s+[a-z0-9]+)?|operating\s+area|compressor\s+(?:house|skid)(?:\s+[a-z0-9]+)?|"
    r"tank\s+farm(?:\s+[a-z0-9]+)?|distillation\s+(?:column|tower)(?:\s+[a-z0-9]+)?|boiler\s+bay(?:\s+[a-z0-9]+)?|"
    r"loading\s+(?:gantry|dock)(?:\s+[a-z0-9]+)?|packaging\s+line(?:\s+[a-z0-9]+)?|substation(?:\s+[a-z0-9]+)?|"
    r"warehouse(?:\s+bay)?(?:\s+[a-z0-9]+)?|unit\s+\d+|rig[-\s]?\d+|pipe\s+rack|admin\s+block|chemical\s+dosing\s+bay|"
    r"filling\s+bay|chiller\s+room|treatment\s+plant|pump\s+alley|wet\s+sump|berth\s+\d+|line\s+\d+|skid\s+\d+)\b",
    re.I,
)

_CAPITALIZED_LOC_FALLBACK = re.compile(
    r"\b(?:in|at|near|inside|outside|beside|around|on)\s+(?:the\s+)?([A-Z][a-zA-Z0-9]+(?:\s+[A-Z0-9][a-zA-Z0-9]*){1,3})\b"
)


def extract_observation_entities(record: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
    """
    Extracts structured safety entities from a single safety record dictionary.
    Preserves original record_id and sentence verbatim.
    """
    record_id = str(
        record.get("record_id")
        or record.get("report_reference")
        or record.get("id")
        or f"R{index + 1:03d}"
    )
    sentence = str(
        record.get("sentence")
        or record.get("description")
        or record.get("report_text")
        or record.get("short_description")
        or ""
    ).strip()

    explicit_loc = record.get("location") or record.get("unit")
    explicit_equip = record.get("equipment")

    info = extract_safety_information(sentence, str(record.get("report_type") or "NEAR_MISS"))
    hazard = detect_hazard(sentence)
    all_hazards = detect_all_hazards(sentence)
    energy_exp = analyze_energy_and_exposure(sentence)
    barrier = analyze_barriers(sentence)

    # Location extraction
    loc_match = _LOCATION_PATTERNS.search(sentence)
    cap_loc_match = _CAPITALIZED_LOC_FALLBACK.search(sentence) if not loc_match else None
    location = (
        str(explicit_loc).strip()
        if explicit_loc and str(explicit_loc).strip().lower() not in {"unknown", "none", "not specified"}
        else (
            loc_match.group(0)
            if loc_match
            else (
                cap_loc_match.group(1)
                if cap_loc_match
                else (info.get("location") if info.get("location") != "Unknown" else None)
            )
        )
    )

    # Equipment extraction
    eq_match = _EQUIPMENT_PATTERNS.search(sentence)
    equipment = (
        str(explicit_equip).strip()
        if explicit_equip and str(explicit_equip).strip().lower() not in {"unknown", "none"}
        else (eq_match.group(0) if eq_match else (info.get("equipment") if info.get("equipment") not in {None, "UNKNOWN", "Unknown"} else None))
    )

    # Substance extraction
    substance = None
    for sub_name, pat in _SUBSTANCE_PATTERNS:
        if pat.search(sentence):
            substance = sub_name
            break

    # Unsafe act vs unsafe condition
    unsafe_act = info.get("action")
    if not unsafe_act and re.search(r"\b(without\s+(?:loto|permit|harness|gas\s+test|fire\s+watch|spotter|ppe)|bypassed|silenced|taped\s+over|entered|speeding)\b", sentence, re.I):
        unsafe_act = sentence

    unsafe_condition = info.get("condition")
    if not unsafe_condition and re.search(r"\b(leak|leakage|spill|spillage|poor\s+ventilation|ignition\s+source|missing|damaged|cracked|seized|offline|overdue|blocked|vibrating|not\s+resolved)\b", sentence, re.I):
        unsafe_condition = sentence

    energy_source = energy_exp.get("energy_source")
    if energy_source in {"UNKNOWN", "Not identified / Insufficient Information", None}:
        if substance in {"flammable gas", "oil/fuel", "corrosive acid/caustic"}:
            energy_source = "CHEMICAL"
        elif re.search(r"\b(ignition|spark|welding|fire|hot\s+surface)\b", sentence, re.I):
            energy_source = "THERMAL"

    potential_consequence = None
    if hazard:
        potential_consequence = f"Potential escalation involving {hazard.lower()}"

    return {
        "record_id": record_id,
        "sentence": sentence,
        "hazard": hazard,
        "all_hazards": all_hazards,
        "equipment": equipment,
        "location": location,
        "activity": info.get("activity") or record.get("activity"),
        "unsafe_act": unsafe_act,
        "unsafe_condition": unsafe_condition,
        "energy_source": energy_source,
        "substance": substance,
        "barrier_status": barrier.get("status"),
        "potential_consequence": potential_consequence,
        "report_date": str(record.get("date") or record.get("report_date") or record.get("date_submitted") or ""),
    }


def extract_batch_entities(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts entities for a batch of safety records while preserving order and IDs."""
    return [extract_observation_entities(rec, i) for i, rec in enumerate(records)]
