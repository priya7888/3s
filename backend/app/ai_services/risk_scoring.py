"""
Structured Multi-Factor Industrial Risk Assessment & Explainable AI Engine
==========================================================================
Implements a configurable, calibrated risk scoring model combining:
1. Nine structured safety risk dimensions:
   - Hazard severity
   - Probability of occurrence
   - Exposed workers factor
   - Exposure duration / continuation factor
   - Equipment condition & degradation
   - Safety control failure severity
   - Ignition or escalation source presence
   - Repeated warning signs / prior incidents
   - Serious Injury & Fatality (SIF) potential
2. Interacting hazard synergy (compound hazard amplification)
3. Calibrated pure-NumPy ML model prediction (ml/models/calibrated_risk_model.json)
4. Configurable Risk Priority Bands:
   - 0-29: Low
   - 30-59: Medium
   - 60-84: High
   - 85-100: Critical
"""

import json
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Configurable Risk Priority Bands (inclusive lower/upper bounds)
RISK_PRIORITY_BANDS: List[Tuple[int, int, str]] = [
    (85, 100, "Critical"),
    (60, 84, "High"),
    (30, 59, "Medium"),
    (0, 29, "Low"),
]

# Configurable Factor Weights (sum = 1.00 before interaction synergy)
RISK_FACTOR_WEIGHTS: Dict[str, float] = {
    "hazard_severity": 0.22,
    "control_failure_severity": 0.20,
    "sif_fatality_potential": 0.16,
    "probability_of_occurrence": 0.12,
    "ignition_or_escalation_source": 0.09,
    "equipment_condition_degradation": 0.08,
    "exposed_workers_factor": 0.06,
    "exposure_duration_factor": 0.04,
    "repeated_warning_signs": 0.03,
}

_MODEL_CACHE: Optional[Dict[str, Any]] = None

_LEXICON_GROUPS = {
    "gas_vapour": [
        "gas", "hydrocarbon", "methane", "h2s", "sour gas", "vapour", "vapor",
        "flammable", "leak", "leakage", "seepage", "odor", "smell", "fumes"
    ],
    "chemical": [
        "chemical", "acid", "caustic", "solvent", "corrosive", "corrosion",
        "toxic", "mist", "drum", "outlet valve", "storage tank"
    ],
    "ignition_fire": [
        "welding", "hot work", "sparks", "ignition", "ignited", "fire", "heavy fire",
        "fire erupted", "erupted", "fire outbreak", "uncontrolled flames", "flames",
        "spreading rapidly", "smoke", "smoldering", "combustion", "arc flash", "explosion", "dust"
    ],
    "overheating_equip": [
        "overheating", "overheat", "burning smell", "burning odor", "vibration",
        "grinding", "135c", "hot surface", "motor assembly", "bearing", "conveyor"
    ],
    "electrical": [
        "11kv", "415v", "240v", "switchgear", "busbar", "energized", "live",
        "electrical", "mcc", "transformer", "breaker", "loto", "lockout", "tagout"
    ],
    "pressure_kinetic": [
        "pressure", "mawp", "steam", "steam escaping", "pneumatic", "hydraulic", "8 bar", "relief valve",
        "whip", "crane", "sling", "forklift", "dropped", "suspended", "falling", "height", "fluctuations"
    ],
    "control_failure": [
        "not functioning", "malfunction", "offline", "failed", "failing", "erratic",
        "fluctuating", "fluctuations", "without isolation", "no isolation", "without maintenance",
        "temporarily covered", "temporary", "not inspected", "unverified", "overdue",
        "missing", "bypassed", "circumvented", "ignored", "production continued",
        "remained operational", "kept unit running", "no barricade", "unbarricaded", "no harness", "no loto",
        "inoperable", "stuck", "seized", "damaged", "cracked", "ajar", "clogged", "increasing", "increased"
    ],
    "active_controls_ok": [
        "contained", "drip tray", "absorbent", "caught pre-use", "tagged out",
        "shut down cleanly", "barricaded immediately", "spare unit", "fire watch extinguished",
        "immediately extinguished", "verified zero", "zero gas", "work order logged",
        "steel-toe", "caution tape", "warning cone", "zero exposure", "slightly loose",
        "no exposed wiring", "no electrical malfunction", "no fire or electrical",
        "office corridor", "door hinge"
    ],
    "exposure_workers": [
        "worker", "workers", "crew", "technician", "technicians", "operator",
        "operators", "riggers", "pedestrian", "personnel", "staff", "attendants"
    ],
    "repeated_emergency": [
        "repeated", "consecutive", "prior", "emergency shutdown", "esd", "pull-cord",
        "eyewash", "safety shower", "fire exit", "egress", "alarm"
    ],
}


def get_risk_priority(score: int) -> str:
    """Maps a 0-100 risk score to the configured priority band."""
    s = max(0, min(100, int(round(score))))
    for low, high, label in RISK_PRIORITY_BANDS:
        if low <= s <= high:
            return label
    return "Low"


def _load_calibrated_model() -> Optional[Dict[str, Any]]:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    model_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "ml", "models", "calibrated_risk_model.json")
    )
    if not os.path.exists(model_path):
        return None
    try:
        with open(model_path, "r", encoding="utf-8") as f:
            _MODEL_CACHE = json.load(f)
        return _MODEL_CACHE
    except Exception:
        return None


def _strip_negated_hazards(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"\bno\s+(?:exposed\s+wiring|electrical\s+malfunction|fire\s+or\s+electrical(?:\s+hazard)?|fire|smoke|flames|malfunction|leaks?|structural\s+stress|hot\s+work(?:\s+or\s+ignition\s+source)?|ignition\s+source|sparks|injury|immediate\s+danger)\b", " ", t)
    t = re.sub(r"\b(?:without|zero)\s+(?:exposed\s+wiring|electrical\s+malfunction|fire|injury|exposure|gas\s+readings?)\b", " ", t)
    return t


def _extract_domain_features(text: str) -> List[float]:
    t_raw = (text or "").lower()
    t = _strip_negated_hazards(t_raw)
    feats = []
    group_counts = []
    for key in [
        "gas_vapour", "chemical", "ignition_fire", "overheating_equip",
        "electrical", "pressure_kinetic", "control_failure",
        "active_controls_ok", "exposure_workers", "repeated_emergency"
    ]:
        src = t_raw if key == "active_controls_ok" else t
        terms = _LEXICON_GROUPS[key]
        hits = sum(1 for term in terms if term in src)
        group_counts.append(hits)
        feats.append(min(1.0, hits / 3.0))

    hazard_groups_active = sum(1 for c in group_counts[:6] if c > 0)
    has_failure = 1.0 if group_counts[6] > 0 else 0.0
    has_exposure = 1.0 if group_counts[8] > 0 else 0.0
    has_mitigation = 1.0 if group_counts[7] > 0 else 0.0

    feats.append(min(1.0, hazard_groups_active / 3.0))
    feats.append(1.0 if (group_counts[0] > 0 and group_counts[2] > 0) else 0.0)
    feats.append(1.0 if (group_counts[1] > 0 and has_failure > 0) else 0.0)
    feats.append(1.0 if (group_counts[3] > 0 and (has_failure > 0 or group_counts[9] > 0)) else 0.0)
    feats.append(has_failure * (1.0 - 0.5 * has_mitigation))
    feats.append(has_exposure * has_failure)
    return feats


def _predict_ml_risk(text: str) -> Tuple[Optional[float], Optional[float]]:
    model = _load_calibrated_model()
    if not model:
        return None, None
    try:
        vocab: Dict[str, int] = model["vocab"]
        idf: List[float] = model["idf"]
        w_ridge = np.array(model["ridge_weights"], dtype=np.float64)
        w_sif = np.array(model["sif_logistic_weights"], dtype=np.float64)

        tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        tf = Counter(tokens + bigrams)

        n_vocab = len(vocab)
        row_tfidf = np.zeros(n_vocab, dtype=np.float64)
        for tok, cnt in tf.items():
            idx = vocab.get(tok)
            if idx is not None:
                row_tfidf[idx] = (1.0 + math.log(cnt)) * idf[idx]
        norm = np.linalg.norm(row_tfidf)
        if norm > 0:
            row_tfidf /= norm

        dom = np.array(_extract_domain_features(text), dtype=np.float64)
        x = np.concatenate([row_tfidf, dom, np.array([1.0])])

        ml_score = float(np.clip(x @ w_ridge, 0.0, 100.0))
        logit = float(np.clip(x @ w_sif, -20.0, 20.0))
        ml_sif_prob = 1.0 / (1.0 + math.exp(-logit))
        return ml_score, ml_sif_prob
    except Exception:
        return None, None


def compute_structured_risk_assessment(
    text: str,
    report_type: str = "NEAR_MISS",
    hazard: Optional[str] = None,
    energy_source: Optional[str] = None,
    exposure: Optional[str] = None,
    barrier_status: str = "BARRIER_INSUFFICIENT_INFO",
    all_hazards: Optional[List[str]] = None,
    all_energy_sources: Optional[List[str]] = None,
    energy_utility: float = 0.5,
    exposure_utility: float = 0.5,
    barrier_effectiveness: float = 0.5,
) -> Dict[str, Any]:
    """
    Computes a structured, explainable industrial risk assessment (0-100)
    with interacting hazard synergy and calibrated ML blending.
    """
    t_raw = (text or "").lower()
    t = _strip_negated_hazards(t_raw)
    hazards_list = list(dict.fromkeys([h for h in (all_hazards or []) if h] + ([hazard] if hazard else [])))
    energies = list(dict.fromkeys([e for e in (all_energy_sources or []) if e and e != "UNKNOWN"]))

    is_minor_cover_only = (
        bool(re.search(r"\b(cable cover|protective cover|office corridor|slightly loose|door hinge|storage room cabinet)\b", t_raw))
        and bool(re.search(r"\bno\s+(?:exposed\s+wiring|electrical\s+malfunction|fire\s+or\s+electrical|malfunction)\b", t_raw))
    )
    is_minor_controlled = (
        bool(re.search(r"\b(small\s+(?:oil|caustic|water)?\s*drip|minor\s+(?:fitting\s+)?weep)\b", t_raw))
        and bool(re.search(r"\b(intact\s+drip\s+tray|absorbent\s+pad|work\s+order\s+logged)\b", t_raw))
    )
    is_fire_contained = (
        bool(re.search(r"\b(immediately extinguished|fire watch extinguished)\b", t_raw))
        and (bool(re.search(r"\b(verified zero gas|zero gas)\b", t_raw)) or bool(re.search(r"\b(zero worker exposure|no exposure)\b", t_raw)))
    )
    is_small_controlled_fire = (
        bool(re.search(r"\b(small|minor|trash bin)\b", t_raw))
        and bool(re.search(r"\bfire\b", t))
        and bool(re.search(r"\b(immediately extinguished|extinguished)\b", t_raw))
    )
    is_explosion_with_fire = bool(re.search(r"\bexplosion\b", t)) and bool(re.search(r"\b(fire|flames|heavy flames|structural damage)\b", t))
    is_actual_uncontrolled_fire = (
        not is_fire_contained
        and not is_small_controlled_fire
        and (
            is_explosion_with_fire
            or bool(re.search(r"\b(heavy fire|major fire|fire erupted|has erupted|fire outbreak|uncontrolled flames|spreading rapidly|flames erupting)\b", t))
            or (bool(re.search(r"\bfire\b", t)) and bool(re.search(r"\b(lift|elevator|occupied|trapped|sprinklers?\s+offline|suppression.*not\s+(?:yet\s+)?activated|warehouse)\b", t)))
        )
    )
    is_smoke_uncertain = (
        not is_actual_uncontrolled_fire
        and not is_small_controlled_fire
        and bool(re.search(r"\bsmoke\b", t))
    )

    # 1. Hazard Severity & Flammable Release (0-1)
    has_gas_flammable = bool(re.search(r"\b(hydrocarbon|gas smell|gas odor|gas leak|gas leakage|flammable gas|methane|h2s|vapour|vapor|fuel vapour|fuel vapor)\b", t))
    has_chemical = bool(re.search(r"\b(chemical|acid|caustic|corrosive|toxic|solvent|outlet valve)\b", t))
    has_ignition = (not is_fire_contained) and bool(re.search(r"\b(welding|hot work|sparks|ignition|fire|flame|burning smell|burning odor|arc flash|explosion)\b", re.sub(r"\bline[- ]of[- ]fire\b", "", t)))
    has_overheat = bool(re.search(r"\b(overheating|overheat|burning smell|burning odor|unusual vibration|grinding|motor assembly)\b", t))
    has_electrical = (not is_minor_cover_only) and bool(re.search(r"\b(11kv|415v|high voltage|switchgear|live wire|exposed wiring|energized|arc flash|loto|lockout)\b", t))
    has_height_load = bool(re.search(r"\b(work at height|missing grating|open void|suspended load|dropped object|crane|rigging|fall from height)\b", t))
    has_pressure = (not is_minor_controlled) and bool(re.search(r"\b(high[- ]pressure|pressurized|steam|steam escaping|hydraulic|pneumatic|mawp|blowout)\b", t))

    flammable_release = 0.90 if has_gas_flammable else 0.0
    if "vapour accumulation" in t or "vapor accumulation" in t or "vapour formation" in t:
        flammable_release = max(flammable_release, 0.95)

    hazard_severity = max(energy_utility, 0.25)
    if is_minor_cover_only:
        hazard_severity = 0.15
    elif is_minor_controlled:
        hazard_severity = 0.22
    elif is_small_controlled_fire:
        hazard_severity = 0.68
    elif is_fire_contained:
        hazard_severity = 0.45
    elif is_smoke_uncertain:
        hazard_severity = 0.62
    elif is_actual_uncontrolled_fire:
        hazard_severity = 0.98 if (is_explosion_with_fire or "spreading rapidly" in t or "trapped" in t) else 0.94
    else:
        if has_gas_flammable or has_electrical or has_height_load or has_pressure:
            hazard_severity = max(hazard_severity, 0.90 if (has_pressure and "steam" in t) or has_gas_flammable else 0.85)
        if "explosion" in t or "fire and explosion" in t or "fire/explosion" in t:
            hazard_severity = max(hazard_severity, 0.92)
        if has_chemical and (has_gas_flammable or "vapour" in t or "vapor" in t or "corrosion" in t):
            hazard_severity = max(hazard_severity, 0.82)
        if has_overheat and ("burning" in t or "vibration" in t):
            hazard_severity = max(hazard_severity, 0.78)
        if any(k in t_raw for k in ["minor", "housekeeping", "slippery", "clutter", "drip tray", "empty plastic pallet", "empty pallet", "hand truck", "lighting", "office corridor"]):
            if not (has_gas_flammable or has_chemical or has_ignition or has_overheat or has_electrical or has_height_load or has_pressure):
                hazard_severity = min(hazard_severity, 0.20)

    # 2. Control Failure Severity & Missing Controls list
    missing_or_failed_controls: List[str] = []
    control_failure = max(0.0, min(1.0, 1.0 - barrier_effectiveness))

    if re.search(r"\b(ventilation.*not functioning|ventilation.*offline|exhaust.*failed)\b", t):
        missing_or_failed_controls.append("Ventilation / vapour extraction system not functioning properly")
        control_failure = max(control_failure, 0.90)
    if re.search(r"\b(detector.*fluctuating|detector.*erratic|detector.*failed|sensor.*failed)\b", t):
        missing_or_failed_controls.append("Gas / hazard detection instrumentation fluctuating or unreliable")
        control_failure = max(control_failure, 0.88)
    if re.search(r"\b(without.*isolation|no isolation|not locked out|without.*loto|loto not followed)\b", t):
        missing_or_failed_controls.append("Positive energy / process isolation (LOTO) not applied")
        control_failure = max(control_failure, 0.92)
    if re.search(r"\b(temporarily covered|temporary cover|without proper maintenance)\b", t):
        missing_or_failed_controls.append("Temporary containment patch used instead of engineered repair")
        control_failure = max(control_failure, 0.85)
    if re.search(r"\b(emergency shutdown.*not.*inspected|not been inspected|unverified|esd.*failed|overdue inspection)\b", t):
        missing_or_failed_controls.append("Emergency shutdown (ESD) protection uninspected / unverified")
        control_failure = max(control_failure, 0.88)
    if re.search(r"\b(production continued|kept running|continued operating|remained operational)\b", t):
        missing_or_failed_controls.append("Operations continued without stop-work intervention")
        control_failure = max(control_failure, 0.88)
    if re.search(r"\b(damaged insulation|insulation was damaged)\b", t):
        missing_or_failed_controls.append("Thermal / protective pipeline insulation damaged")
        control_failure = max(control_failure, 0.84)
    if re.search(r"\b(abnormal fluctuations|pressure gauge.*fluctuat)\b", t):
        missing_or_failed_controls.append("Abnormal pressure fluctuations indicating containment/control instability")
        control_failure = max(control_failure, 0.86)
    if re.search(r"\b(no barricade|unbarricaded|no harness|without harness|missing guard|bypassed)\b", t):
        missing_or_failed_controls.append("Physical barrier / fall protection / safeguard missing or bypassed")
        control_failure = max(control_failure, 0.90)

    if is_minor_cover_only:
        missing_or_failed_controls = []
        control_failure = 0.18
    elif is_minor_controlled:
        missing_or_failed_controls = []
        control_failure = 0.22
    elif is_small_controlled_fire:
        missing_or_failed_controls = []
        control_failure = 0.48
    elif is_fire_contained:
        missing_or_failed_controls = []
        control_failure = 0.30
    elif is_actual_uncontrolled_fire:
        if not missing_or_failed_controls:
            missing_or_failed_controls.append("Fire suppression / containment status unverified or overwhelmed by active fire")
        control_failure = max(control_failure, 0.95 if re.search(r"\b(offline|not\s+(?:yet\s+)?activated|failed)\b", t) else 0.85)
    elif not missing_or_failed_controls and barrier_status in ["BARRIER_FAILED", "BARRIER_MISSING", "BARRIER_BYPASSED", "BARRIER_COMPROMISED"]:
        missing_or_failed_controls.append(f"Control deficiency detected ({barrier_status.replace('BARRIER_', '').lower()})")
        control_failure = max(control_failure, 0.82)
    elif barrier_status == "BARRIER_PRESENT" and not missing_or_failed_controls:
        control_failure = min(control_failure, 0.20)
    elif any(k in t_raw for k in ["cleared immediately", "zero injury", "caught pre-use", "tagged out", "drip tray", "contained"]) and not missing_or_failed_controls:
        control_failure = min(control_failure, 0.25)

    # Active flammable gas/vapour leak at pipeline implies containment seal failure
    if has_gas_flammable and ("pipeline" in t or "valve" in t or "flange" in t) and not is_minor_controlled:
        control_failure = max(control_failure, 0.78)
        if not any("containment" in c.lower() or "seal" in c.lower() for c in missing_or_failed_controls):
            missing_or_failed_controls.append("Pipeline/valve containment seal failure allowing flammable release")

    # 3. Equipment Condition & Degradation (0-1)
    degradation_hits = sum(1 for pat in [
        r"\b(corrosion|corroded)\b", r"\b(leak|leakage|leaking|escaping)\b", r"\b(fluctuating|fluctuations|erratic)\b",
        r"\b(unusual vibration|abnormal vibration|grinding)\b", r"\b(overheating|overheat)\b",
        r"\b(burning smell|burning odor)\b", r"\b(not functioning|malfunction|damaged|cracked)\b"
    ] if re.search(pat, t))
    equipment_degradation = 0.15 if (is_minor_cover_only or is_minor_controlled) else min(1.0, degradation_hits * 0.26)

    # 4. Ignition or Escalation Source (0-1)
    ignition_source = 0.0
    if is_small_controlled_fire:
        ignition_source = 0.65
    elif is_fire_contained:
        ignition_source = 0.35
    elif is_actual_uncontrolled_fire:
        ignition_source = 1.0
    elif is_smoke_uncertain:
        ignition_source = 0.60
    elif has_ignition:
        ignition_source = 0.95 if re.search(r"\b(welding|hot work|sparks|arc flash|flames|burning smell)\b", t) else 0.72
    elif has_overheat or (has_pressure and re.search(r"\b(increasing|increased|fluctuations|damaged insulation|remained operational)\b", t)):
        ignition_source = 0.80

    # 5. Exposed Workers & Duration (0-1)
    exposed_workers = max(exposure_utility, 0.25)
    if is_minor_cover_only or is_minor_controlled:
        exposed_workers = 0.22
    elif is_actual_uncontrolled_fire:
        exposed_workers = 0.96 if re.search(r"\b(lift|elevator|occupied|hall|warehouse|exit|trapped|workers|people|station)\b", t) else 0.85
    elif re.search(r"\b(workers|crew|operators|technicians|maintenance|riggers|welding activities|pipeline)\b", t):
        exposed_workers = max(exposed_workers, 0.85)
    if re.search(r"\b(zero exposure|caught pre-use|no worker)\b", t_raw):
        exposed_workers = 0.10

    exposure_duration = 0.45
    if is_minor_cover_only or is_minor_controlled:
        exposure_duration = 0.22
    elif re.search(r"\b(production continued|remained operational|previous shift|ongoing|carried out|repeated|consecutive|hours|shift|accumulating|accumulation)\b", t):
        exposure_duration = 0.90
    elif re.search(r"\b(immediate|barricaded immediately|shut down cleanly|tagged out|immediately extinguished)\b", t_raw):
        exposure_duration = 0.25

    # 6. Repeated Warning Signs / Escalation (0-1)
    repeated_warnings = 0.10 if (is_minor_cover_only or is_minor_controlled) else 0.20
    if re.search(r"\b(repeated|consecutive|prior|not been inspected|overdue|production continued|remained operational|fluctuating|fluctuations|increased|increasing|accumulating|accumulation)\b", t):
        repeated_warnings = 0.90

    # 7. Probability of Occurrence (0-1)
    probability = 0.18 if (is_minor_cover_only or is_minor_controlled) else min(1.0, 0.40 * control_failure + 0.35 * equipment_degradation + 0.25 * exposure_duration)
    if is_actual_uncontrolled_fire:
        probability = 1.0
    elif is_small_controlled_fire:
        probability = 0.70
    elif is_smoke_uncertain:
        probability = max(probability, 0.60)
    elif not (is_minor_cover_only or is_minor_controlled or is_fire_contained or is_small_controlled_fire) and re.search(r"\b(active|leakage|leak|escaping|fluctuating|fluctuations|overheating|vapour|vapor|sparks|bypassed|increasing)\b", t):
        probability = max(probability, 0.80)

    # 8. Interacting Hazard Synergy & SIF Fatality Potential
    interacting_clusters = sum([
        1 if has_gas_flammable else 0,
        1 if has_chemical else 0,
        1 if (has_ignition or has_overheat) else 0,
        1 if has_electrical else 0,
        1 if has_height_load else 0,
        1 if has_pressure else 0,
        1 if len(missing_or_failed_controls) >= 2 else 0,
    ])
    synergy_bonus = 0.0
    synergy_reasons: List[str] = []

    if is_explosion_with_fire:
        synergy_bonus += 24.0
        synergy_reasons.append("Actual explosion followed by active fire with severe structural and cascading hazard potential")
    elif is_actual_uncontrolled_fire:
        if "spreading rapidly" in t or "trapped" in t or "sprinklers offline" in t:
            synergy_bonus += 20.0
            synergy_reasons.append("Major spreading fire with exposed personnel and unavailable fire suppression")
        else:
            synergy_bonus += 17.0
            synergy_reasons.append("Actual uncontrolled fire incident near occupied/egress area (lift/building)")
    elif is_small_controlled_fire:
        synergy_bonus += 14.0
        synergy_reasons.append("Actual fire event occurred, mitigated by immediate extinguisher response and zero exposure")
    if has_gas_flammable and has_ignition:
        synergy_bonus += 10.0
        synergy_reasons.append("Flammable gas/vapour atmosphere combined with nearby ignition/hot-work source")
        if len(missing_or_failed_controls) >= 2:
            synergy_bonus += 5.0
            synergy_reasons.append("Multiple failed safeguards (detection, ventilation, or isolation) during active flammable/ignition hazard")
    elif has_gas_flammable and not has_ignition:
        synergy_bonus += 12.0
        synergy_reasons.append("Uncontrolled flammable gas/vapour release creates credible fire and explosion hazard even without confirmed ignition")
    if has_chemical and ("vapour" in t or "vapor" in t) and control_failure >= 0.75:
        synergy_bonus += 8.0
        synergy_reasons.append("Hazardous chemical leak with vapour release and missing isolation/engineered repair")
    if has_overheat and ("burning" in t or "vibration" in t) and control_failure >= 0.75:
        synergy_bonus += 6.0
        synergy_reasons.append("Equipment overheating with burning/vibration warning signs and unverified emergency protection")
    if has_electrical and (has_pressure or has_gas_flammable or has_chemical or "water" in t) and control_failure >= 0.75:
        synergy_bonus += 8.0
        synergy_reasons.append("Live electrical hazard combined with fluid/pressure/flammable release and missing isolation")
    if has_pressure and ("steam" in t or "damaged insulation" in t or "fluctuations" in t) and (control_failure >= 0.75 or repeated_warnings >= 0.75):
        synergy_bonus += 12.0
        synergy_reasons.append("High-pressure steam leakage with damaged insulation, abnormal fluctuations, and continued operation")
    if interacting_clusters >= 3 and synergy_bonus == 0.0:
        synergy_bonus += 6.0
        synergy_reasons.append("Multiple interacting operational hazards and control failures")

    sif_potential = min(1.0, 0.45 * hazard_severity + 0.35 * control_failure + 0.20 * max(exposed_workers, ignition_source))

    # Weighted structured score (0-100)
    factors = {
        "hazard_severity": round(hazard_severity, 3),
        "control_failure_severity": round(control_failure, 3),
        "sif_fatality_potential": round(sif_potential, 3),
        "probability_of_occurrence": round(probability, 3),
        "ignition_or_escalation_source": round(ignition_source, 3),
        "equipment_condition_degradation": round(equipment_degradation, 3),
        "exposed_workers_factor": round(exposed_workers, 3),
        "exposure_duration_factor": round(exposure_duration, 3),
        "repeated_warning_signs": round(repeated_warnings, 3),
    }

    weighted_sum = sum(factors[k] * RISK_FACTOR_WEIGHTS[k] for k in RISK_FACTOR_WEIGHTS)
    structured_score = min(98.0, weighted_sum * 90.0 + synergy_bonus)

    # Calibrated ML blend (35% ML, 65% structured domain model)
    ml_score, ml_sif_prob = _predict_ml_risk(text)
    if ml_score is not None:
        blended = 0.65 * structured_score + 0.35 * ml_score
    else:
        blended = structured_score

    final_score = int(round(max(0.0, min(100.0, blended))))
    risk_priority = get_risk_priority(final_score)

    # Build human-readable reasons for the assigned score
    score_reasons: List[str] = []
    if synergy_reasons:
        score_reasons.extend(synergy_reasons)
    if missing_or_failed_controls:
        score_reasons.append(f"{len(missing_or_failed_controls)} missing or failed safety control(s) identified")
    if equipment_degradation >= 0.5:
        score_reasons.append("Active equipment degradation or abnormal operating indicators detected")
    if exposed_workers >= 0.7:
        score_reasons.append("Active worker exposure in the operational hazard zone")
    if not score_reasons:
        score_reasons.append(f"Assessed as {risk_priority} priority based on hazard severity, exposure, and barrier condition")

    # Near-miss classification (consequence-driven)
    is_near_miss = (
        (report_type or "").upper() == "NEAR_MISS"
        or bool(re.search(r"\b(near miss|almost|narrowly|slipped|dropped|developing|without injury)\b", t))
        or (final_score >= 60 and not re.search(r"\b(fatality|died|hospitalized|amputation)\b", t))
    )
    near_miss_classification = "NEAR_MISS" if is_near_miss else (report_type or "UNSAFE_CONDITION").upper()

    # Uncertainty & Missing Information XAI (Requirement 6)
    uncertainty_items: List[str] = []
    if is_actual_uncontrolled_fire:
        uncertainty_items.append("Fire spread rate, exact occupant count, and injury status not fully specified; treated conservatively as high-consequence emergency.")
    if has_gas_flammable and not has_ignition and not re.search(r"\bno\s+(?:hot\s+work|ignition)\b", t_raw):
        uncertainty_items.append("Presence of nearby ignition sources not explicitly confirmed in report.")
    if not re.search(r"\b(gas detector|ventilation|loto|isolation|extinguisher|drip tray|guard|harness|shutdown)\b", t_raw):
        uncertainty_items.append("Status of secondary detection, isolation, or emergency shutdown controls not specified.")
    if not re.search(r"\b(worker|workers|crew|operator|technician|employee|team|zero exposure)\b", t_raw):
        uncertainty_items.append("Exact number of exposed personnel in the hazard zone not specified.")

    gas_det_vent_condition = 0.90 if any("ventilation" in c.lower() or "detector" in c.lower() for c in missing_or_failed_controls) else (0.50 if has_gas_flammable else 0.20)
    fire_explosion_hazards = [h for h in hazards_list if any(k in h.lower() for k in ["fire", "gas", "explosion", "thermal", "overheating"])]

    emergency_review_required = is_actual_uncontrolled_fire or is_explosion_with_fire or final_score >= 85
    emergency_classification = "IMMEDIATE_EMERGENCY_RESPONSE" if emergency_review_required else ("URGENT_SAFETY_REVIEW" if final_score >= 60 else "STANDARD_REVIEW")
    emergency_escalation_actions = [
        "Activate site emergency response procedures immediately.",
        "Evacuate occupied and adjacent areas (prohibit lift/elevator use during fire).",
        "Escalate to emergency fire and rescue services per site protocol."
    ] if (is_actual_uncontrolled_fire or is_explosion_with_fire) else []

    return {
        "risk_score": final_score,
        "risk_priority": risk_priority,
        "risk_classification": risk_priority,
        "risk_level": risk_priority.upper(),
        "emergency_review_required": emergency_review_required,
        "emergency_classification": emergency_classification,
        "critical_hazard_notification": emergency_review_required,
        "emergency_escalation_actions": emergency_escalation_actions,
        "severity": round(hazard_severity, 3),
        "likelihood": round(probability, 3),
        "flammable_material_release": round(flammable_release, 3),
        "ignition_source_presence": round(ignition_source, 3),
        "gas_detection_ventilation_condition": round(gas_det_vent_condition, 3),
        "pipeline_equipment_integrity": round(equipment_degradation, 3),
        "escalation_cascading_potential": round(repeated_warnings, 3),
        "requires_immediate_human_review": final_score >= 60,
        "fire_explosion_hazards": fire_explosion_hazards,
        "extracted_evidence": {
            "flammable_release": has_gas_flammable,
            "ignition_source": has_ignition,
            "equipment_degradation": equipment_degradation >= 0.5,
            "control_failures": missing_or_failed_controls,
            "energy_vectors": energies,
        },
        "missing_information_and_uncertainty": uncertainty_items,
        "structured_score": round(structured_score, 1),
        "ml_predicted_score": round(ml_score, 1) if ml_score is not None else None,
        "ml_sif_probability": round(ml_sif_prob, 4) if ml_sif_prob is not None else None,
        "synergy_bonus": round(synergy_bonus, 1),
        "interacting_hazard_clusters": interacting_clusters,
        "identified_hazards": hazards_list,
        "energy_vectors": energies,
        "contributing_factors": factors,
        "score_reasons": score_reasons,
        "missing_or_failed_controls": missing_or_failed_controls,
        "near_miss_classification": near_miss_classification,
        "scoring_model": "calibrated_hybrid_risk_v2",
    }
