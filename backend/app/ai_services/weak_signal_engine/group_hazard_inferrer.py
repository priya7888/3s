"""
Step E: Multi-Record Group-Level Hazard Inference.
Analyzes each dynamically discovered group collectively to infer one or more
emerging hazards:
  - Fire and explosion exposure
  - Unexpected energy release
  - Working at height exposure
  - Confined space exposure
  - Line of fire exposure
  - Mechanical injury exposure
  - Chemical exposure

Combines trained multi-label ML (OneVsRest LogisticRegression), domain safety
rules, and group-level relationship evidence. Never invents a hazard when
there is insufficient evidence.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

logger = logging.getLogger("weak_signal_engine.group_hazard_inferrer")

PROJECT_ROOT = Path(__file__).resolve().parents[4]
GROUP_MODEL_PATH = PROJECT_ROOT / "models" / "weak_signal_engine" / "group_hazard_classifier.joblib"

HAZARD_LABELS = [
    "Fire and explosion exposure",
    "Unexpected energy release",
    "Working at height exposure",
    "Confined space exposure",
    "Line of fire exposure",
    "Mechanical injury exposure",
    "Chemical exposure",
]

_GROUP_BUNDLE: Optional[Dict[str, Any]] = None


def _load_group_model() -> Optional[Dict[str, Any]]:
    global _GROUP_BUNDLE
    if _GROUP_BUNDLE is not None:
        return _GROUP_BUNDLE
    if GROUP_MODEL_PATH.exists():
        try:
            _GROUP_BUNDLE = joblib.load(GROUP_MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load group hazard model (%s): %s", GROUP_MODEL_PATH, exc)
            _GROUP_BUNDLE = None
    return _GROUP_BUNDLE


def infer_group_hazards(
    group_entities: List[Dict[str, Any]],
    group_edges: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Infers emerging multi-label hazards for a connected group of observations.
    Returns:
      - hazards: list of emerging hazard labels (or ['Insufficient evidence'])
      - ml_probabilities: dict of hazard -> prob
      - severity: Critical | High | Medium | Low
      - supporting_evidence: list of grounded evidence strings
      - preventive_actions: list of recommended preventive actions
    """
    combined_text = " ".join(e["sentence"] for e in group_entities)
    t = combined_text.lower()

    # 1. ML Multi-label predictions
    ml_probs: Dict[str, float] = {}
    bundle = _load_group_model()
    if bundle is not None:
        X = bundle["tfidf"].transform([combined_text])
        probs = bundle["clf"].predict_proba(X)[0]
        for label, p in zip(bundle["labels"], probs):
            ml_probs[str(label)] = round(float(p), 4)

    # 2. Domain-specific multi-record hazard rules + relationship synergy
    has_gas = bool(re.search(r"\b(gas\s*leak\w*|lpg|propane|methane|hydrocarbon|vapor\s*cloud|vapour\s*cloud|flammable\s+(?:gas|vapor)|lel)\b", t))
    has_oil = bool(re.search(r"\b(oil\s*spill\w*|oil\s*mist|diesel|fuel\s*leak\w*|leaking\s+fuel|flammable\s+liquid|solvent\s+drum)\b", t))
    has_ign = bool(re.search(r"\b(ignition\s*(?:source)?|spark\w*|embers|welding|grinding|hot\s*work|open\s+flame|hot\s+exhaust|steam\s+tracer|space\s+heater)\b", t))
    has_vent = bool(re.search(r"\b(poor\s+ventilation|unventilated|ventilation.*offline|blower\s+offline|fan\s+belt\s+snapped|fan.*offline|louvers?\s+jammed|airflow\s+stagnant)\b", t))
    has_unresolved = bool(re.search(r"\b(previous|prior|not\s+resolved|unresolved|silenced|overdue)\b", t))

    has_elec = bool(re.search(r"\b(11kv|415v|switchgear|mcc|busbar|breaker|energized|arcing|loto)\b", t))
    has_press = bool(re.search(r"\b(high[-\s]?pressure|steam|hydraulic|surging|\d+\s*bar|relief\s+valve|whip-check)\b", t))
    has_height = bool(re.search(r"\b(height|scaffold|guardrail|harness|tie-off|6m|8m|fall\s+arrest)\b", t))
    has_confined = bool(re.search(r"\b(confined\s+space|manhole|reactor\s+vessel|tank\s+entry|hole-watch|oxygen)\b", t))
    has_lof = bool(re.search(r"\b(line[\s-]of[\s-]fire|suspended|drop\s+zone|directly\s+in\s+front|below\s+scaffold|jammed\s+material|nip\s+point|reversing.*spotter)\b", t))
    has_mech = bool(re.search(r"\b(conveyor|machine\s+guard|guard\s+removed|interlock|rotating|coupling|vibrating|crane|forklift)\b", t))
    has_chem = bool(re.search(r"\b(acid|caustic|corrosive|toxic|h2s|chemical|eyewash|safety\s+shower|respiratory)\b", t))

    has_escalation_edge = any(e.get("relation_type") == "Potential escalation" for e in group_edges)
    has_contrib_edge = any(e.get("relation_type") == "Contributing condition" for e in group_edges)

    rule_hits: Dict[str, bool] = {
        "Fire and explosion exposure": (has_gas and has_ign) or (has_oil and has_ign) or (has_gas and has_vent) or (has_gas and has_oil and (has_vent or has_unresolved)),
        "Unexpected energy release": has_elec or (has_press and (has_unresolved or "seized" in t or "missing" in t or "jammed" in t)),
        "Working at height exposure": has_height,
        "Confined space exposure": has_confined,
        "Line of fire exposure": has_lof,
        "Mechanical injury exposure": has_mech,
        "Chemical exposure": has_chem,
    }

    # Combine ML probability (>= 0.50) with domain rules
    inferred_hazards: List[str] = []
    for label in HAZARD_LABELS:
        ml_p = ml_probs.get(label, 0.0)
        if rule_hits.get(label, False) or ml_p >= 0.55:
            inferred_hazards.append(label)

    # Check if group actually lacks sufficient hazardous evidence (e.g. minor housekeeping)
    is_benign_only = bool(re.search(r"\b(routine\s+housekeeping|admin\s+office|intact\s+drip\s+tray|door\s+hinge|inspection\s+tag\s+verified)\b", t)) and not any(rule_hits.values())
    if not inferred_hazards or is_benign_only:
        return {
            "hazards": ["Insufficient evidence"],
            "has_sufficient_evidence": False,
            "ml_probabilities": ml_probs,
            "severity": "Low",
            "supporting_evidence": ["Observations share context but lack verified high-energy or barrier-failure evidence."],
            "preventive_actions": ["Continue routine monitoring and log observation for trend tracking."],
        }

    # Evidence & Preventive actions
    evidence: List[str] = []
    actions: List[str] = []

    if "Fire and explosion exposure" in inferred_hazards:
        evidence.append("Combination of flammable gas/oil release with ignition/ventilation/unresolved-leak factors.")
        actions.extend([
            "Isolate flammable gas/oil leak sources immediately and verify 0% LEL via continuous gas monitoring.",
            "Eliminate all hot work, sparking equipment, and ignition sources; restore mechanical ventilation.",
        ])
    if "Unexpected energy release" in inferred_hazards:
        evidence.append("Uncontrolled electrical or pressurized system energy with missing isolation/relief safeguards.")
        actions.append("Apply positive Lockout/Tagout (LOTO) and depressurize/de-energize systems before work.")
    if "Working at height exposure" in inferred_hazards:
        evidence.append("Elevated work activity with missing guardrail or fall-arrest protection.")
        actions.append("Install compliant guardrails, enforce 100% harness tie-off, and barricade drop zones.")
    if "Confined space exposure" in inferred_hazards:
        evidence.append("Confined space entry indicators with missing atmospheric testing, ventilation, or standby.")
        actions.append("Halt entry until valid Confined Space Permit, gas test, forced ventilation, and standby sentry are verified.")
    if "Line of fire exposure" in inferred_hazards:
        evidence.append("Personnel positioned in trajectory of pressurized, suspended, or moving energy.")
        actions.append("Establish hard physical barricades and clear all personnel from the line-of-fire zone.")
    if "Mechanical injury exposure" in inferred_hazards:
        evidence.append("Rotating/moving machinery operating with defeated interlocks or missing guards.")
        actions.append("Stop equipment, restore physical machine guards, and recertify safety interlocks.")
    if "Chemical exposure" in inferred_hazards:
        evidence.append("Hazardous chemical/toxic substance release with inadequate PPE or emergency wash access.")
        actions.append("Contain chemical leak, verify SCBA/chemical PPE, and clear access to safety showers/eyewash.")

    if has_unresolved:
        evidence.append("Prior/unresolved complaints indicate chronic safeguard degradation.")
        actions.append("Escalate unresolved maintenance backlog to Plant HSE & Operations leadership for permanent closure.")

    # Severity assessment
    n_recs = len(group_entities)
    if len(inferred_hazards) >= 2 or (has_escalation_edge and (has_contrib_edge or has_unresolved)) or n_recs >= 4:
        severity = "Critical" if ("Fire and explosion exposure" in inferred_hazards or "Confined space exposure" in inferred_hazards or len(inferred_hazards) >= 2) else "High"
    elif has_escalation_edge or n_recs >= 3:
        severity = "High"
    else:
        severity = "Medium"

    # Deduplicate actions
    dedup_actions = list(dict.fromkeys(actions))

    return {
        "hazards": inferred_hazards,
        "has_sufficient_evidence": True,
        "ml_probabilities": ml_probs,
        "severity": severity,
        "supporting_evidence": evidence,
        "preventive_actions": dedup_actions,
    }
