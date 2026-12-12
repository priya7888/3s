"""
Step C: Pairwise Safety Relationship Classifier.
Classifies candidate observation pairs into:
  - Shared hazard mechanism
  - Contributing condition
  - Common equipment or location
  - Potential escalation
  - Related unsafe activity
  - Unrelated observations

Never uses cosine similarity alone as proof of a relationship.
Combines trained pairwise ML classification with structural compatibility
checks (location/equipment mismatch guards for hard negatives) and clearly
reports DistilBERT/BERT status ('untrained_scaffold' unless fine-tuned).
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

logger = logging.getLogger("weak_signal_engine.relation_classifier")

PROJECT_ROOT = Path(__file__).resolve().parents[4]
MODEL_PATH = PROJECT_ROOT / "models" / "weak_signal_engine" / "relation_classifier.joblib"
DISTILBERT_DIR = PROJECT_ROOT / "models" / "weak_signal_engine" / "distilbert_relation"

RELATION_CLASSES = [
    "Shared hazard mechanism",
    "Contributing condition",
    "Common equipment or location",
    "Potential escalation",
    "Related unsafe activity",
    "Unrelated observations",
]

_REL_BUNDLE: Optional[Dict[str, Any]] = None

_IMPLICIT_SAME_AREA = re.compile(r"\b(same\s+(?:operating\s+)?area|nearby|adjacent|previous\s+.*not\s+resolved|unresolved)\b", re.I)
_CONTROLLED_BENIGN = re.compile(r"\b(passed\s+scheduled|zero\s+lel\s+verified|cleaned\s+and\s+absorbed|properly\s+closed|drill\s+completed|intact\s+drip\s+tray|green\s+tag|legible)\b", re.I)

_ROLE_REGEX = {
    "gas": re.compile(r"\b(gas|lpg|propane|methane|hydrocarbon|vapor\s*cloud|vapour\s*cloud|vapor|vapour|lel)\b", re.I),
    "oil": re.compile(r"\b(oil\s*mist|oil|diesel|fuel|hydraulic|lubricant|solvent)\b", re.I),
    "ignition": re.compile(r"\b(ignition|spark\w*|embers|welding|grinding|hot\s*work|flame|arcing|hot\s+exhaust|hot\s+surface|steam\s+tracer|space\s+heater)\b", re.I),
    "ventilation": re.compile(r"\b(poor\s+ventilation|unventilated|ventilation.*offline|blower\s+offline|fan\s+belt\s+snapped|fan.*offline|louvers?\s+jammed|airflow\s+stagnant|stagnant)\b", re.I),
    "unresolved": re.compile(r"\b(previous|prior|repeated|not\s+resolved|unresolved|overdue|silenced|ignored)\b", re.I),
    "electrical": re.compile(r"\b(11kv|415v|switchgear|mcc|busbar|breaker|loto|arcing|cable|rainwater)\b", re.I),
    "height": re.compile(r"\b(height|scaffold|ladder|guardrail|harness|tie-off|drop\s+zone|6m|8m)\b", re.I),
    "confined": re.compile(r"\b(confined\s+space|vessel|manhole|tank\s+entry|hole-watch|h2s|oxygen)\b", re.I),
    "mechanical": re.compile(r"\b(conveyor|guard\s+removed|interlock|rotating|nip\s+point|crane|forklift|vibrating)\b", re.I),
    "pressure": re.compile(r"\b(pressure|bar|psi|relief\s+valve|steam|hydraulic|surging|whip-check)\b", re.I),
    "chemical": re.compile(r"\b(acid|caustic|chemical|corrosive|toxic|eyewash|safety\s+shower)\b", re.I),
    "unsafe_act": re.compile(r"\b(without\s+(?:loto|permit|harness|gas\s+test|fire\s+watch|spotter)|bypassed|taped\s+over|silenced|speeding)\b", re.I),
}


def get_distilbert_status() -> str:
    """Explicitly reports whether fine-tuned DistilBERT weights exist."""
    if DISTILBERT_DIR.exists() and (DISTILBERT_DIR / "config.json").exists():
        return "trained_distilbert_available"
    return "untrained_scaffold"


def _norm_str(val: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (val or "").strip().lower())


def extract_pair_structured_features(ent_a: Dict[str, Any], ent_b: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Computes domain-grounded pairwise features + evidence metadata between two
    extracted observation entities.
    """
    ta = ent_a.get("sentence", "")
    tb = ent_b.get("sentence", "")
    loc_a = _norm_str(ent_a.get("location"))
    loc_b = _norm_str(ent_b.get("location"))
    eq_a = _norm_str(ent_a.get("equipment"))
    eq_b = _norm_str(ent_b.get("equipment"))

    # Location compatibility
    implicit_area = bool(_IMPLICIT_SAME_AREA.search(ta) or _IMPLICIT_SAME_AREA.search(tb))
    if loc_a and loc_b:
        same_loc = 1.0 if (loc_a == loc_b or loc_a in loc_b or loc_b in loc_a) else 0.0
        diff_loc = 1.0 if (same_loc == 0.0 and not implicit_area) else 0.0
    else:
        same_loc = 1.0 if implicit_area else 0.0
        diff_loc = 0.0

    # Equipment compatibility
    if eq_a and eq_b:
        same_eq = 1.0 if (eq_a == eq_b or eq_a in eq_b or eq_b in eq_a) else 0.0
    else:
        same_eq = 0.0

    # Energy & substance overlap
    en_a = _norm_str(ent_a.get("energy_source"))
    en_b = _norm_str(ent_b.get("energy_source"))
    same_energy = 1.0 if (en_a and en_b and en_a == en_b and en_a not in {"unknown", "none"}) else 0.0

    sub_a = _norm_str(ent_a.get("substance"))
    sub_b = _norm_str(ent_b.get("substance"))
    same_sub = 1.0 if (sub_a and sub_b and sub_a == sub_b) else 0.0

    # Role flags
    ra = {k: bool(p.search(ta)) for k, p in _ROLE_REGEX.items()}
    rb = {k: bool(p.search(tb)) for k, p in _ROLE_REGEX.items()}

    # Complementary escalation pairs
    gas_ign = 1.0 if ((ra["gas"] and rb["ignition"]) or (rb["gas"] and ra["ignition"])) else 0.0
    oil_ign = 1.0 if ((ra["oil"] and rb["ignition"]) or (rb["oil"] and ra["ignition"])) else 0.0
    fuel_vent = 1.0 if (((ra["gas"] or ra["oil"] or ra["chemical"]) and rb["ventilation"]) or ((rb["gas"] or rb["oil"] or rb["chemical"]) and ra["ventilation"])) else 0.0
    leak_unres = 1.0 if (((ra["gas"] or ra["oil"] or ra["chemical"] or ra["mechanical"]) and rb["unresolved"]) or ((rb["gas"] or rb["oil"] or rb["chemical"] or rb["mechanical"]) and ra["unresolved"])) else 0.0
    elec_water = 1.0 if ((ra["electrical"] and rb["electrical"]) or (ra["electrical"] and "water" in tb.lower()) or (rb["electrical"] and "water" in ta.lower())) else 0.0
    height_pair = 1.0 if (ra["height"] and rb["height"]) else 0.0
    confined_pair = 1.0 if (ra["confined"] and rb["confined"]) else 0.0
    mech_pair = 1.0 if (ra["mechanical"] and rb["mechanical"]) else 0.0
    press_pair = 1.0 if (ra["pressure"] and rb["pressure"]) else 0.0
    chem_pair = 1.0 if (ra["chemical"] and rb["chemical"]) else 0.0
    both_unsafe_act = 1.0 if (ra["unsafe_act"] and rb["unsafe_act"]) else 0.0
    any_controlled = 1.0 if (_CONTROLLED_BENIGN.search(ta) or _CONTROLLED_BENIGN.search(tb)) else 0.0

    # Shared lexical tokens (non-stopword)
    toks_a = set(re.findall(r"[a-z0-9]{3,}", ta.lower()))
    toks_b = set(re.findall(r"[a-z0-9]{3,}", tb.lower()))
    jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))

    vec = np.array([
        same_loc, diff_loc, implicit_area, same_eq, same_energy, same_sub,
        gas_ign, oil_ign, fuel_vent, leak_unres, elec_water,
        height_pair, confined_pair, mech_pair, press_pair, chem_pair,
        both_unsafe_act, any_controlled, jaccard,
    ], dtype=np.float64)

    meta = {
        "same_location": bool(same_loc),
        "different_location": bool(diff_loc),
        "implicit_same_area": bool(implicit_area),
        "same_equipment": bool(same_eq),
        "same_energy": bool(same_energy),
        "same_substance": bool(same_sub),
        "gas_ignition_synergy": bool(gas_ign),
        "oil_ignition_synergy": bool(oil_ign),
        "fuel_ventilation_synergy": bool(fuel_vent),
        "unresolved_recurrence_synergy": bool(leak_unres),
        "height_synergy": bool(height_pair),
        "confined_synergy": bool(confined_pair),
        "mechanical_synergy": bool(mech_pair),
        "pressure_synergy": bool(press_pair),
        "chemical_synergy": bool(chem_pair),
        "controlled_benign": bool(any_controlled),
    }
    return vec, meta


def _load_relation_bundle() -> Optional[Dict[str, Any]]:
    global _REL_BUNDLE
    if _REL_BUNDLE is not None:
        return _REL_BUNDLE
    if MODEL_PATH.exists():
        try:
            _REL_BUNDLE = joblib.load(MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load relation classifier (%s): %s", MODEL_PATH, exc)
            _REL_BUNDLE = None
    return _REL_BUNDLE


def classify_pair_relationship(ent_a: Dict[str, Any], ent_b: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predicts the safety relationship between two observation entities.
    Returns relation_type, confidence, is_connected, and supporting_evidence.
    """
    struct_vec, meta = extract_pair_structured_features(ent_a, ent_b)

    # Duplicate-sentence guard: identical text is a duplicate submission, not a weak-signal correlation
    if _norm_str(ent_a.get("sentence")) == _norm_str(ent_b.get("sentence")):
        return {
            "relation_type": "Unrelated observations",
            "confidence": 0.90,
            "is_connected": False,
            "supporting_evidence": "Duplicate/identical observation text; not a multi-record interaction.",
            "model_status": "trained_ml_with_structural_guard" if _load_relation_bundle() else "untrained_fallback",
            "distilbert_status": get_distilbert_status(),
        }

    # Hard-negative & benign-state guard:
    # Two observations explicitly in DIFFERENT locations/units without any shared
    # equipment or multi-area escalation are unrelated, even if lexically similar.
    if meta["different_location"] and not meta["same_equipment"]:
        return {
            "relation_type": "Unrelated observations",
            "confidence": 0.92,
            "is_connected": False,
            "supporting_evidence": f"Different locations ({ent_a.get('location')} vs {ent_b.get('location')}) with no shared equipment.",
            "model_status": "trained_ml_with_structural_guard" if _load_relation_bundle() else "untrained_fallback",
            "distilbert_status": get_distilbert_status(),
        }

    if meta["controlled_benign"]:
        return {
            "relation_type": "Unrelated observations",
            "confidence": 0.88,
            "is_connected": False,
            "supporting_evidence": "At least one observation describes a controlled/verified-safe condition.",
            "model_status": "trained_ml_with_structural_guard" if _load_relation_bundle() else "untrained_fallback",
            "distilbert_status": get_distilbert_status(),
        }

    # Same-location compatibility guard: sharing a location alone without
    # shared equipment, energy vector, substance, or escalation/contributing synergy
    # is NOT enough to merge unrelated hazards (e.g., Fire vs Working at Height).
    has_synergy = (
        meta["gas_ignition_synergy"]
        or meta["oil_ignition_synergy"]
        or meta["fuel_ventilation_synergy"]
        or meta["unresolved_recurrence_synergy"]
        or meta["height_synergy"]
        or meta["confined_synergy"]
        or meta["mechanical_synergy"]
        or meta["pressure_synergy"]
        or meta["chemical_synergy"]
        or meta["same_equipment"]
        or meta["same_energy"]
        or meta["same_substance"]
    )
    haz_a = (ent_a.get("hazard") or "").lower()
    haz_b = (ent_b.get("hazard") or "").lower()
    if meta["same_location"] and not has_synergy and haz_a and haz_b and haz_a != haz_b:
        return {
            "relation_type": "Unrelated observations",
            "confidence": 0.86,
            "is_connected": False,
            "supporting_evidence": f"Same area ({ent_a.get('location') or ent_b.get('location')}) but unrelated hazard mechanisms ({ent_a.get('hazard')} vs {ent_b.get('hazard')}).",
            "model_status": "trained_ml_with_structural_guard" if _load_relation_bundle() else "untrained_fallback",
            "distilbert_status": get_distilbert_status(),
        }

    bundle = _load_relation_bundle()
    if bundle is not None:
        vec_a = bundle["tfidf"].transform([ent_a["sentence"]])
        vec_b = bundle["tfidf"].transform([ent_b["sentence"]])
        pair_cos = float((vec_a.multiply(vec_b)).sum())
        X = np.hstack([struct_vec, [pair_cos], np.abs(vec_a - vec_b).toarray()[0][:64]])
        # Ensure exact feature width match
        expected_dim = bundle["clf"].n_features_in_
        if X.shape[0] < expected_dim:
            X = np.pad(X, (0, expected_dim - X.shape[0]))
        elif X.shape[0] > expected_dim:
            X = X[:expected_dim]

        probs = bundle["clf"].predict_proba([X])[0]
        classes = list(bundle["clf"].classes_)
        best_idx = int(np.argmax(probs))
        rel_type = str(classes[best_idx])
        conf = float(probs[best_idx])
        model_status = "trained_ml"

        if rel_type == "Unrelated observations" and has_synergy:
            rel_type, conf = _rule_fallback_relation(meta)
            model_status = "trained_ml_with_domain_assist"
    else:
        # Honest fallback if model artifact has not been trained yet
        rel_type, conf = _rule_fallback_relation(meta)
        model_status = "untrained_fallback"

    # Build human-readable evidence
    ev_parts: List[str] = []
    if meta["gas_ignition_synergy"] or meta["oil_ignition_synergy"]:
        ev_parts.append("flammable release + ignition source escalation")
    if meta["fuel_ventilation_synergy"]:
        ev_parts.append("hazardous release + poor/offline ventilation")
    if meta["unresolved_recurrence_synergy"]:
        ev_parts.append("active hazard + unresolved/prior complaint")
    if meta["same_location"]:
        ev_parts.append(f"same operating area ({ent_a.get('location') or ent_b.get('location') or 'shared zone'})")
    if meta["same_equipment"]:
        ev_parts.append(f"common equipment ({ent_a.get('equipment') or ent_b.get('equipment')})")
    if meta["same_energy"]:
        ev_parts.append(f"shared energy vector ({ent_a.get('energy_source')})")

    is_connected = rel_type != "Unrelated observations" and (conf >= 0.42 or len(ev_parts) > 0)
    if not ev_parts and is_connected:
        ev_parts.append(f"ML-classified {rel_type.lower()}")

    return {
        "relation_type": rel_type,
        "confidence": round(conf, 4),
        "is_connected": is_connected,
        "supporting_evidence": "; ".join(ev_parts) if ev_parts else "No causal or structural safety link identified.",
        "model_status": model_status,
        "distilbert_status": get_distilbert_status(),
    }


def _rule_fallback_relation(meta: Dict[str, Any]) -> Tuple[str, float]:
    if meta["gas_ignition_synergy"] or meta["oil_ignition_synergy"]:
        return "Potential escalation", 0.82
    if meta["fuel_ventilation_synergy"] or meta["unresolved_recurrence_synergy"]:
        return "Contributing condition", 0.78
    if (
        meta["same_energy"]
        or meta["same_substance"]
        or meta["height_synergy"]
        or meta["confined_synergy"]
        or meta["mechanical_synergy"]
        or meta["pressure_synergy"]
        or meta["chemical_synergy"]
    ):
        return "Shared hazard mechanism", 0.72
    if meta["same_equipment"] or meta["same_location"]:
        return "Common equipment or location", 0.65
    return "Unrelated observations", 0.75
