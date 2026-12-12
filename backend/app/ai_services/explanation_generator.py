import re
from typing import Dict, Any, List, Optional

def generate_explanation(
    sif_assessment: str,
    hazard: Optional[str],
    signals: List[str],
    energy_source: Optional[str],
    exposure: Optional[str],
    barrier_desc: str,
    potential_consequence: Optional[str],
    report_type: str,
    safety_factors: Optional[List[str]] = None
) -> str:
    """
    Constructs explainable, evidence-grounded safety intelligence commentary.
    Strictly integrates the current observation, classification context, barrier status,
    and user-selected checklist safety factors. Avoids deterministic injury predictions.
    """
    clean_type = (report_type or "NEAR_MISS").upper().replace("-", "_").replace(" ", "_")
    type_desc = (
        "an Unsafe Act regarding worker action and operational discipline"
        if "ACT" in clean_type
        else "an Unsafe Condition regarding workplace physical environment and barrier integrity"
        if "CONDITION" in clean_type
        else "a Near Miss observation with potential incident escalation"
    )

    factors_clause = ""
    if safety_factors and len(safety_factors) > 0:
        factors_clause = f"Evaluated safety factors: {', '.join(safety_factors)}."

    if sif_assessment == "INSUFFICIENT_INFORMATION":
        parts = [
            "Insufficient information is available for a reliable SIF precursor assessment.",
            f"Observation evaluated as {type_desc}."
        ]
        if factors_clause:
            parts.append(factors_clause)
        parts.append(
            "The report text does not provide adequate detail regarding specific hazardous energy sources, "
            "personnel exposure points, or safety barrier controls."
        )
        return " ".join(parts)

    if sif_assessment == "YES":
        parts = [
            "Potential SIF precursor identified based on the available safety report information.",
            f"Observation evaluated as {type_desc}."
        ]
        
        if hazard:
            parts.append(f"Identified hazard involves {hazard}.")
        
        if exposure and exposure != "Possible":
            parts.append(f"Operational context indicates that {exposure.lower()}.")
        elif signals:
            parts.append(f"Detected safety signal: {signals[0].lower()}.")
            
        if energy_source and energy_source not in ["UNKNOWN", "Insufficient Information"]:
            parts.append(f"Primary energy vector identified as {energy_source}.")
            
        parts.append(f"Barrier analysis note: {barrier_desc}")
        
        if factors_clause:
            parts.append(factors_clause)

        if potential_consequence and "Not identified" not in potential_consequence and "Insufficient" not in potential_consequence:
            parts.append(f"Potential consequence severity: {potential_consequence}")
            
        return " ".join(parts)

    else: # NO
        parts = [
            "Based on the available report information, this observation does not indicate a high-energy SIF precursor.",
            f"Observation evaluated as {type_desc}."
        ]
        if hazard:
            parts.append(f"The documented situation relates to {hazard}.")
        parts.append(f"Barrier condition: {barrier_desc}")
        if factors_clause:
            parts.append(factors_clause)
        return " ".join(parts)


_ENERGY_MECHANISMS = {
    "THERMAL": "Uncontrolled thermal ignition or flammable fuel accumulation",
    "CHEMICAL": "Loss of primary hazardous chemical/gas containment",
    "ELECTRICAL": "Unisolated live electrical energy or insulation breakdown",
    "GRAVITY": "Unsecured elevated mass or loss of fall-arrest protection",
    "PRESSURE": "Pressurized system containment or relief-control failure",
    "KINETIC": "Uncontrolled equipment motion or line-of-fire exposure",
}


def generate_root_cause(
    text: str,
    hazard: Optional[str],
    energy_source: Optional[str],
    barrier_status: Optional[str],
    lsr_match: Optional[Dict[str, Any]] = None,
    signals: Optional[List[str]] = None,
) -> str:
    """
    Synthesizes a concise 1-2 line technical root cause from causal phrases,
    energy vector, barrier condition, and matched IOGP Life-Saving Rule.
    Never echoes the raw report text verbatim when no causal phrase is stated.
    """
    raw = re.sub(r"\s+", " ", (text or "")).strip()
    if raw:
        cause_match = re.search(
            r"(?:due to|because of|because|caused by|resulting from)\s+([^.;!\n]+)",
            raw,
            flags=re.IGNORECASE,
        )
        if cause_match and cause_match.group(1):
            phrase = cause_match.group(1).strip()
            return f"Caused by {phrase[0].lower() + phrase[1:]}."

    energy_key = (energy_source or "").upper()
    mechanism = _ENERGY_MECHANISMS.get(energy_key)
    if not mechanism:
        if hazard and hazard not in ("UNKNOWN", "Insufficient Information"):
            mechanism = f"Uncontrolled {hazard.lower()} exposure"
        else:
            mechanism = "Unverified operational hazard and control deficiency"

    barrier_map = {
        "BARRIER_MISSING": "with missing physical/engineered barrier",
        "BARRIER_FAILED": "due to primary safety barrier failure",
        "BARRIER_BYPASSED": "due to bypassed or overridden safety controls",
        "BARRIER_COMPROMISED": "with degraded or compromised safeguard integrity",
        "BARRIER_PRESENT": "despite active containment controls requiring verification",
        "BARRIER_INSUFFICIENT_INFO": "with unverified containment and preventive controls",
    }
    barrier_clause = barrier_map.get(barrier_status or "", "with unverified preventive controls")

    lsr_clause = ""
    if isinstance(lsr_match, dict) and lsr_match.get("rule_code") and lsr_match.get("rule_name"):
        lsr_clause = f" (IOGP {lsr_match['rule_code']}: {lsr_match['rule_name']})"
    elif signals:
        lsr_clause = f" — {signals[0].lower()}"

    return f"{mechanism} {barrier_clause}{lsr_clause}."
