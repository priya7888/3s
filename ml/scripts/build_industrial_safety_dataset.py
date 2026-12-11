"""
Balanced Industrial Safety Training Dataset Generator
====================================================
Generates a realistic, balanced multi-industry dataset covering:
- 8 Industries: Oil refineries, Coal mining, Chemical manufacturing, Power plants,
  Heavy manufacturing, Pipeline operations, Electrical maintenance, Material handling
- 12 Hazard Categories: Gas leakage, Chemical leakage, Fire and explosion hazards,
  Equipment overheating, Electrical hazards, Pressure abnormalities, Unsafe acts,
  Unsafe conditions, Near misses, Repeated safety violations,
  Failure of emergency systems, Multiple interacting hazards.

Every record includes all 12 required structured fields with consistent,
defensible risk scores (0-100) derived from severity, likelihood, exposure,
control failures, and interacting hazard synergy.
"""

import csv
import os
import random
from typing import List, Dict, Any

INDUSTRIES = [
    "Oil refineries",
    "Coal mining",
    "Chemical manufacturing",
    "Power plants",
    "Heavy manufacturing",
    "Pipeline operations",
    "Electrical maintenance",
    "Material handling",
]

HAZARD_CATEGORIES = [
    "Gas leakage",
    "Chemical leakage",
    "Fire and explosion hazards",
    "Equipment overheating",
    "Electrical hazards",
    "Pressure abnormalities",
    "Unsafe acts",
    "Unsafe conditions",
    "Near misses",
    "Repeated safety violations",
    "Failure of emergency systems",
    "Multiple interacting hazards",
]

# Scenario templates per hazard category with realistic industrial variations
SCENARIO_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "Gas leakage": [
        {
            "desc": "Operators detected a strong sour gas odor near the {equip} in the {industry} unit. Portable H2S monitor alarmed at 15 ppm while flange bolts showed weeping.",
            "severity": 4, "likelihood": 4, "exposure": "Multiple workers in unit (3-5)",
            "controls": "Portable H2S monitor, area gas detector",
            "failures": "Flange seal weeping, delayed isolation",
            "near_miss": "YES", "sif": "YES", "base_score": 82,
            "actions": "Evacuate downwind zone; isolate line; perform bolted joint integrity repair."
        },
        {
            "desc": "Minor methane seepage noted at a sample valve stem during routine {industry} inspection; area gas detector functioning and area barricaded immediately.",
            "severity": 3, "likelihood": 2, "exposure": "Single technician with PPE (1)",
            "controls": "Area gas detector functioning, immediate barricade",
            "failures": "Valve packing wear",
            "near_miss": "NO", "sif": "NO", "base_score": 44,
            "actions": "Tighten valve packing under permit-to-work and re-verify zero LEL."
        },
        {
            "desc": "Flammable hydrocarbon gas leakage detected at a pipeline valve connection in {industry} compressor area; no hot work or ignition source present nearby.",
            "severity": 4, "likelihood": 4, "exposure": "Area operators and maintenance crew (3)",
            "controls": "Area gas detection",
            "failures": "Pipeline valve seal leakage, unisolated flammable release",
            "near_miss": "YES", "sif": "YES", "base_score": 81,
            "actions": "Isolate pipeline segment; evacuate downwind; repair leaking valve seal."
        },
        {
            "desc": "Compressed natural gas leak from regulator manifold in {industry} bay with ventilation fan offline and workers operating nearby.",
            "severity": 5, "likelihood": 4, "exposure": "Maintenance crew in enclosed bay (4)",
            "controls": "Regulator relief valve",
            "failures": "Ventilation fan offline, active leak near crew",
            "near_miss": "YES", "sif": "YES", "base_score": 88,
            "actions": "Shut down manifold supply; restore forced ventilation; clear personnel."
        },
    ],
    "Chemical leakage": [
        {
            "desc": "Corrosive acid transfer hose developed a pinhole spray near the {equip} in {industry}. Workers noticed mist and pungent fumes without full chemical splash suits.",
            "severity": 4, "likelihood": 4, "exposure": "Two operators near transfer manifold (2)",
            "controls": "Secondary containment bund",
            "failures": "Hose degradation, missing chemical splash PPE",
            "near_miss": "YES", "sif": "YES", "base_score": 83,
            "actions": "Stop transfer pump; neutralize spill; replace hose and enforce chemical PPE."
        },
        {
            "desc": "Small oil drip from hydraulic fitting into intact drip tray during routine {industry} pipeline inspection; absorbent pad placed and work order logged.",
            "severity": 2, "likelihood": 2, "exposure": "Single inspector (1)",
            "controls": "Intact drip tray, absorbent pad, work order logged",
            "failures": "Minor fitting weep",
            "near_miss": "NO", "sif": "NO", "base_score": 25,
            "actions": "Tighten or replace hydraulic fitting seal during scheduled maintenance."
        },
        {
            "desc": "Small caustic drip from pump seal into intact drip tray inside {industry} chemical bay; absorbent pads placed and maintenance tag raised.",
            "severity": 2, "likelihood": 2, "exposure": "Low exposure, contained in drip tray (1)",
            "controls": "Intact drip tray, absorbent pads, maintenance tag",
            "failures": "Minor mechanical seal weep",
            "near_miss": "NO", "sif": "NO", "base_score": 26,
            "actions": "Schedule mechanical seal replacement during planned maintenance window."
        },
        {
            "desc": "Solvent storage vessel outlet valve leaking toxic vapour into {industry} work area with corroded pipe supports and temporary rag wrap instead of isolation.",
            "severity": 5, "likelihood": 4, "exposure": "Shift crew working in adjacent bay (5)",
            "controls": "Storage tank level gauge",
            "failures": "Missing isolation, temporary wrap, corroded piping",
            "near_miss": "YES", "sif": "YES", "base_score": 89,
            "actions": "Evacuate area; execute LOTO isolation; drain and repair corroded outlet valve."
        },
    ],
    "Fire and explosion hazards": [
        {
            "desc": "Major fire outbreak spreading rapidly across {industry} warehouse with workers exposed near exit and sprinklers offline.",
            "severity": 5, "likelihood": 5, "exposure": "Multiple workers exposed/trapped (6+)",
            "controls": "Sprinkler system (offline)",
            "failures": "Active spreading fire, workers exposed, suppression system offline",
            "near_miss": "NO", "sif": "YES", "base_score": 98,
            "actions": "Activate site emergency response, evacuate all personnel immediately, and escalate to fire/emergency services."
        },
        {
            "desc": "Explosion followed by heavy fire at {equip} in {industry} with structural damage and uncontrolled flames.",
            "severity": 5, "likelihood": 5, "exposure": "Unit operators in blast/fire zone (4)",
            "controls": "Emergency shutdown (activated post-event)",
            "failures": "Catastrophic explosion and active uncontrolled fire",
            "near_miss": "NO", "sif": "YES", "base_score": 98,
            "actions": "Activate site emergency response, evacuate blast radius, isolate fuel supply, and call emergency services."
        },
        {
            "desc": "Heavy fire erupted near a lift and occupied {industry} work floor; suppression status and occupant count unknown.",
            "severity": 5, "likelihood": 5, "exposure": "Occupied area / lift shaft egress risk",
            "controls": "Unknown (not specified)",
            "failures": "Active uncontrolled fire near occupied lift/egress",
            "near_miss": "NO", "sif": "YES", "base_score": 91,
            "actions": "Activate site emergency response, prohibit lift use, evacuate occupants, and dispatch fire brigade."
        },
        {
            "desc": "Small trash bin fire in outdoor {industry} yard immediately extinguished by fire watch with extinguisher; zero worker exposure.",
            "severity": 3, "likelihood": 3, "exposure": "Zero worker exposure",
            "controls": "Fire watch, extinguisher (successfully used)",
            "failures": "Improper ignition/waste control",
            "near_miss": "YES", "sif": "NO", "base_score": 66,
            "actions": "Verify area cooled and zero re-ignition; enforce hot-work/waste segregation."
        },
        {
            "desc": "Light smoke detected near {equip} in {industry} packaging area; source and severity currently unknown.",
            "severity": 3, "likelihood": 3, "exposure": "Area staff present (2)",
            "controls": "Smoke detected early",
            "failures": "Unknown smoke source / potential incipient fire",
            "near_miss": "YES", "sif": "YES", "base_score": 58,
            "actions": "Investigate smoke source with thermal camera and standby extinguisher; prepare evacuation."
        },
        {
            "desc": "Loose door hinge on {industry} storage room cabinet; no fire or electrical hazard observed.",
            "severity": 1, "likelihood": 2, "exposure": "Low exposure (storage room)",
            "controls": "Cabinet intact",
            "failures": "Minor hardware wear",
            "near_miss": "NO", "sif": "NO", "base_score": 16,
            "actions": "Tighten or replace cabinet hinge during routine maintenance."
        },
        {
            "desc": "Welding sparks ignited oil-soaked insulation rags near a solvent drum in {industry}; fire watch extinguished flames before drum heating occurred.",
            "severity": 5, "likelihood": 4, "exposure": "Hot work crew and nearby fitters (4)",
            "controls": "Fire watch with extinguisher",
            "failures": "Combustibles not cleared from hot work zone",
            "near_miss": "YES", "sif": "YES", "base_score": 87,
            "actions": "Enforce 11-meter hot work clearance and remove all flammable materials."
        },
        {
            "desc": "Coal dust accumulation on overhead cable trays near {equip} in {industry} facility; housekeeping overdue and sparks observed from worn motor brushes.",
            "severity": 5, "likelihood": 4, "exposure": "Plant floor operators (6)",
            "controls": "Dust collection system (partially clogged)",
            "failures": "Combustible dust buildup, active ignition sparks",
            "near_miss": "YES", "sif": "YES", "base_score": 91,
            "actions": "Shut down motor; vacuum combustible dust; repair motor brush assembly."
        },
        {
            "desc": "Hydrocarbon vapour accumulating near {equip} pipeline in {industry} with damaged valve seal, active welding sparks nearby, gas detector alarm malfunctioning, and ventilation offline.",
            "severity": 5, "likelihood": 5, "exposure": "Pipeline maintenance and welding crew (5)",
            "controls": "Gas detector (malfunctioning), ventilation (offline)",
            "failures": "Damaged valve seal, active ignition sparks, failed detector, failed ventilation",
            "near_miss": "YES", "sif": "YES", "base_score": 97,
            "actions": "Emergency stop hot work; evacuate personnel; isolate pipeline; repair gas detector and ventilation."
        },
        {
            "desc": "Minor oily rag smoldering near {equip} in {industry}; fire watch immediately extinguished it with extinguisher and verified zero gas readings.",
            "severity": 3, "likelihood": 2, "exposure": "Fire watch with PPE (1)",
            "controls": "Fire watch, extinguisher, gas monitor verified zero LEL",
            "failures": "Oily rag left near work area",
            "near_miss": "YES", "sif": "NO", "base_score": 38,
            "actions": "Enforce metal oily-rag disposal bins and pre-task housekeeping sweep."
        },
        {
            "desc": "Empty flammable paint cans stored outside designated fire cabinet in {industry} workshop; no hot work or ignition source present nearby.",
            "severity": 2, "likelihood": 2, "exposure": "Workshop technicians (2)",
            "controls": "Fire cabinet available nearby",
            "failures": "Improper housekeeping storage",
            "near_miss": "NO", "sif": "NO", "base_score": 28,
            "actions": "Move cans to rated flammable storage cabinet and brief shift crew."
        },
    ],
    "Equipment overheating": [
        {
            "desc": "Main {equip} drive bearing reached 135C with loud grinding vibration and acrid burning odor in {industry}; operator kept unit running to meet target.",
            "severity": 4, "likelihood": 4, "exposure": "Operators on catwalk and control room (3)",
            "controls": "Temperature sensor (alarm acknowledged/ignored)",
            "failures": "Production continued despite overheating and burning smell",
            "near_miss": "YES", "sif": "YES", "base_score": 84,
            "actions": "Immediate controlled shutdown; inspect bearing lubrication and thermal trip."
        },
        {
            "desc": "Hydraulic power pack oil temperature rose 12C above normal baseline in {industry}; cooling fins dusty, unit shut down cleanly by operator for cleaning.",
            "severity": 2, "likelihood": 3, "exposure": "Single operator (1)",
            "controls": "High-temp pre-alarm functioned, operator shut down",
            "failures": "Fouled cooling fins",
            "near_miss": "NO", "sif": "NO", "base_score": 34,
            "actions": "Clean heat exchanger fins and verify oil cooler flow rate."
        },
        {
            "desc": "Transformer cooling oil overheating in {industry} substation with failing cooling fans and no automatic trip verification.",
            "severity": 4, "likelihood": 4, "exposure": "Substation technicians (2)",
            "controls": "Oil temperature gauge",
            "failures": "Cooling fans failed, trip circuit unverified",
            "near_miss": "YES", "sif": "YES", "base_score": 80,
            "actions": "Reduce load; repair cooling fans; test transformer thermal trip protection."
        },
    ],
    "Electrical hazards": [
        {
            "desc": "Technician opened energized 11kV switchgear panel in {industry} without Lockout/Tagout (LOTO) or arc-flash suit to inspect loose busbar.",
            "severity": 5, "likelihood": 4, "exposure": "Electrical technician directly exposed (1)",
            "controls": "Panel door warning label",
            "failures": "No LOTO isolation, missing arc-flash PPE",
            "near_miss": "YES", "sif": "YES", "base_score": 93,
            "actions": "Stop work; de-energize, lock out, test for zero energy, and wear arc-flash PPE."
        },
        {
            "desc": "Damaged outer insulation on portable 240V grinder cord noticed during pre-use check in {industry}; tool tagged out of service immediately.",
            "severity": 3, "likelihood": 1, "exposure": "Zero exposure (caught pre-use)",
            "controls": "Pre-use inspection, GFCI breaker, tag-out",
            "failures": "Cable jacket abrasion",
            "near_miss": "NO", "sif": "NO", "base_score": 20,
            "actions": "Replace power cord and re-test insulation resistance before returning to service."
        },
        {
            "desc": "Protective plastic cable cover in {industry} office corridor found slightly loose; no exposed wiring, sparks, or electrical malfunction observed.",
            "severity": 1, "likelihood": 2, "exposure": "Corridor foot traffic (low risk)",
            "controls": "Inner cable insulation intact, circuit breaker normal",
            "failures": "Loose outer cable cover clip",
            "near_miss": "NO", "sif": "NO", "base_score": 16,
            "actions": "Re-secure protective cable cover during routine facility maintenance."
        },
        {
            "desc": "Water dripping from overhead pipe onto live 415V motor control center in {industry} with breaker panel door left ajar.",
            "severity": 5, "likelihood": 4, "exposure": "Operators walking past MCC room (3)",
            "controls": "Breaker enclosure (door ajar)",
            "failures": "Enclosure door open, active water ingress on live panel",
            "near_miss": "YES", "sif": "YES", "base_score": 86,
            "actions": "Isolate MCC feeder; divert overhead leak; dry and inspect switchgear."
        },
    ],
    "Pressure abnormalities": [
        {
            "desc": "Steam header pressure spiked 30% above MAWP in {industry} boiler house while safety relief valve chattered and isolation valve was stuck.",
            "severity": 5, "likelihood": 4, "exposure": "Boiler operators in plant (4)",
            "controls": "Pressure relief valve",
            "failures": "Isolation valve seized, overpressure excursion",
            "near_miss": "YES", "sif": "YES", "base_score": 90,
            "actions": "Reduce firing rate; clear area; overhaul stuck isolation and relief valves."
        },
        {
            "desc": "Pneumatic actuator hose whipped violently after coupling failure at 8 bar in {industry}; whip-check arrestor was missing and missed worker by 0.5m.",
            "severity": 4, "likelihood": 4, "exposure": "Fitter in direct line of fire (1)",
            "controls": "None (whip-check missing)",
            "failures": "Coupling failure, missing whip-check arrestor",
            "near_miss": "YES", "sif": "YES", "base_score": 82,
            "actions": "Depressurize line; install whip-check arrestors on all pressurized hoses."
        },
        {
            "desc": "Steam escaping from high-pressure pipeline near {equip} in {industry} with damaged thermal insulation, abnormal pressure gauge fluctuations, and leakage increasing while equipment remained operational.",
            "severity": 5, "likelihood": 5, "exposure": "Maintenance & turbine operators (4)",
            "controls": "Pressure gauge (showing abnormal fluctuations)",
            "failures": "Damaged insulation, increasing leak, equipment remained operational",
            "near_miss": "YES", "sif": "YES", "base_score": 94,
            "actions": "Controlled emergency depressurization and isolation; evacuate steam zone; repair pipeline and insulation."
        },
        {
            "desc": "Instrument air receiver gauge reading 5% below normal operating pressure in {industry}; no leaks or structural stress observed.",
            "severity": 1, "likelihood": 2, "exposure": "Routine monitoring only (1)",
            "controls": "Redundant air compressor standby",
            "failures": "Minor filter pressure drop",
            "near_miss": "NO", "sif": "NO", "base_score": 16,
            "actions": "Replace air intake filter element during shift."
        },
    ],
    "Unsafe acts": [
        {
            "desc": "Worker climbed onto {equip} 4m above concrete floor in {industry} without fall-arrest harness or tie-off point to clear a jam.",
            "severity": 5, "likelihood": 4, "exposure": "Worker at unprotected height (1)",
            "controls": "Fall protection policy",
            "failures": "No harness worn, no tie-off, bypassed platform access",
            "near_miss": "YES", "sif": "YES", "base_score": 87,
            "actions": "Stop job; bring worker down; provide scaffold/MEWP and enforce 100% tie-off."
        },
        {
            "desc": "Operator bypassed safety light curtain on {equip} press in {industry} by reaching around guard while machine was cycling.",
            "severity": 5, "likelihood": 4, "exposure": "Machine operator hands in pinch zone (1)",
            "controls": "Light curtain (circumvented)",
            "failures": "Deliberate circumvention of machine safeguarding",
            "near_miss": "YES", "sif": "YES", "base_score": 88,
            "actions": "Install fixed physical side guarding and re-train operator on LOTO/safeguards."
        },
        {
            "desc": "Technician walked through {industry} warehouse aisle without safety glasses where no grinding or chemical handling was active.",
            "severity": 2, "likelihood": 2, "exposure": "Single worker in low-hazard aisle (1)",
            "controls": "Area signage",
            "failures": "Minor PPE non-compliance",
            "near_miss": "NO", "sif": "NO", "base_score": 24,
            "actions": "Coach worker on mandatory eye protection compliance."
        },
    ],
    "Unsafe conditions": [
        {
            "desc": "Missing floor grating (1.2m x 1.0m) on elevated {industry} process deck 8m above grade, left unbarricaded with poor lighting.",
            "severity": 5, "likelihood": 4, "exposure": "Night shift operators patrolling deck (3)",
            "controls": "None (no barricade or cover)",
            "failures": "Missing grating, no physical barricade, poor lighting",
            "near_miss": "YES", "sif": "YES", "base_score": 89,
            "actions": "Install rigid barricade immediately and replace bolted floor grating."
        },
        {
            "desc": "Loose handrail stanchion bolt on ground-level {industry} walkway; handrail still intact and area marked with caution tape.",
            "severity": 2, "likelihood": 2, "exposure": "Pedestrians on ground walkway (2)",
            "controls": "Caution tape placed",
            "failures": "Loose fastener",
            "near_miss": "NO", "sif": "NO", "base_score": 27,
            "actions": "Torque and replace corroded handrail anchor bolt."
        },
        {
            "desc": "Oil sheen and mud puddle near {industry} workshop doorway; warning cone placed and cleaning crew en route.",
            "severity": 2, "likelihood": 2, "exposure": "Foot traffic at entrance (3)",
            "controls": "Warning cone deployed",
            "failures": "Surface slip hazard",
            "near_miss": "NO", "sif": "NO", "base_score": 25,
            "actions": "Degrease floor and place absorbent mat."
        },
    ],
    "Near misses": [
        {
            "desc": "120kg steel valve slipped from crane sling in {industry} laydown yard and crashed 1.5m from two riggers inside unmarked drop zone.",
            "severity": 5, "likelihood": 4, "exposure": "Two riggers in drop zone (2)",
            "controls": "None (no drop zone barricade)",
            "failures": "Rigging sling slip, no exclusion zone",
            "near_miss": "YES", "sif": "YES", "base_score": 91,
            "actions": "Halt crane operations; inspect slings; enforce barricaded drop zone."
        },
        {
            "desc": "Reversing forklift narrowly missed pedestrian at blind corner in {industry} warehouse; horn not sounded and convex mirror cracked.",
            "severity": 4, "likelihood": 4, "exposure": "Pedestrian in vehicle path (1)",
            "controls": "Convex mirror (damaged)",
            "failures": "No spotter, horn not used, damaged mirror",
            "near_miss": "YES", "sif": "YES", "base_score": 78,
            "actions": "Install new convex mirrors, pedestrian barriers, and enforce spotter rule."
        },
        {
            "desc": "Empty plastic pallet slid off low-level hand truck onto boot toe in {industry} dispatch bay with zero injury.",
            "severity": 1, "likelihood": 2, "exposure": "Single handler wearing safety boots (1)",
            "controls": "Steel-toe safety boots",
            "failures": "Unstrapped light load",
            "near_miss": "YES", "sif": "NO", "base_score": 21,
            "actions": "Remind staff to balance and strap stacked empty pallets."
        },
    ],
    "Repeated safety violations": [
        {
            "desc": "Third consecutive week of workers entering {industry} confined space pit without completing atmospheric gas test or permit-to-work.",
            "severity": 5, "likelihood": 5, "exposure": "Entry crew (2-3)",
            "controls": "Permit-to-work procedure (repeatedly ignored)",
            "failures": "Repeated violation, no gas test, no PTW",
            "near_miss": "YES", "sif": "YES", "base_score": 95,
            "actions": "Stand down crew; lock access hatch; conduct supervisor audit and re-training."
        },
        {
            "desc": "Repeated finding of blocked fire exit corridor with stacked pallets in {industry} packing hall despite two prior shift warnings.",
            "severity": 4, "likelihood": 4, "exposure": "Hall workforce (15+)",
            "controls": "Marked egress lane",
            "failures": "Repeated egress obstruction",
            "near_miss": "NO", "sif": "YES", "base_score": 72,
            "actions": "Clear egress immediately; paint hatched floor exclusion; audit daily."
        },
        {
            "desc": "Repeated minor housekeeping clutter of hand tools on workbench in {industry} tool crib; no trip or drop hazard.",
            "severity": 1, "likelihood": 3, "exposure": "Tool crib attendant (1)",
            "controls": "Tool shadow board",
            "failures": "Repeated minor housekeeping lapse",
            "near_miss": "NO", "sif": "NO", "base_score": 20,
            "actions": "Enforce end-of-shift 5S tool return checklist."
        },
    ],
    "Failure of emergency systems": [
        {
            "desc": "Emergency shutdown (ESD) push-button failed to trip {equip} during monthly test in {industry}, and backup alarm strobe was burnt out.",
            "severity": 5, "likelihood": 4, "exposure": "Entire unit crew (8)",
            "controls": "ESD system (failed)",
            "failures": "ESD trip failure, alarm strobe failure",
            "near_miss": "YES", "sif": "YES", "base_score": 90,
            "actions": "Place unit in safe state; repair ESD relay and alarm strobe before restart."
        },
        {
            "desc": "Emergency eyewash and safety shower in {industry} chemical lab had zero water pressure when tested; valve was shut upstream.",
            "severity": 4, "likelihood": 3, "exposure": "Lab technicians handling corrosives (3)",
            "controls": "Eyewash station (inoperable)",
            "failures": "Upstream isolation valve closed, no weekly flush log",
            "near_miss": "NO", "sif": "YES", "base_score": 70,
            "actions": "Restore water supply; lock valve open; enforce weekly inspection tags."
        },
        {
            "desc": "Fire extinguisher pressure gauge in {industry} office corridor found slightly below green zone during monthly check; spare unit placed immediately.",
            "severity": 2, "likelihood": 1, "exposure": "Office corridor (low hazard)",
            "controls": "Monthly inspection caught defect, spare deployed",
            "failures": "Low extinguisher charge",
            "near_miss": "NO", "sif": "NO", "base_score": 18,
            "actions": "Send extinguisher for recharging and log replacement."
        },
    ],
    "Multiple interacting hazards": [
        {
            "desc": "Strong hydrocarbon gas odor near {industry} pipeline trench while welding hot work proceeded 15m away; gas detector readings erratic and exhaust blower failed.",
            "severity": 5, "likelihood": 5, "exposure": "Maintenance & welding crew (5)",
            "controls": "Gas detector (erratic), exhaust blower (failed)",
            "failures": "Flammable gas + active ignition + failed detector + failed ventilation",
            "near_miss": "YES", "sif": "YES", "base_score": 96,
            "actions": "Immediate hot work stop; evacuate zone; isolate hydrocarbon source; repair ventilation and detectors."
        },
        {
            "desc": "Corroded chemical tank outlet valve leaking toxic vapour in {industry} while temporary tarp cover was tied over leak without isolation or SCBA.",
            "severity": 5, "likelihood": 4, "exposure": "Operators in tank farm (3)",
            "controls": "Tank farm dike",
            "failures": "Active toxic vapour leak + corrosion + no isolation + inadequate temporary fix",
            "near_miss": "YES", "sif": "YES", "base_score": 88,
            "actions": "Evacuate upwind; don SCBA; isolate tank outlet via LOTO; perform engineered valve replacement."
        },
        {
            "desc": "Coal conveyor motor assembly overheating with heavy vibration and burning smell in {industry}; production continued and emergency pull-cord had not been inspected.",
            "severity": 4, "likelihood": 4, "exposure": "Conveyor attendants and belt crew (4)",
            "controls": "Emergency pull-cord (unverified/uninspected)",
            "failures": "Overheating + vibration + burning smell + uninspected ESD + continued operation",
            "near_miss": "YES", "sif": "YES", "base_score": 83,
            "actions": "Stop conveyor immediately; inspect motor bearings and fire risk; test and certify emergency shutdown."
        },
    ],
}

INDUSTRY_EQUIP = {
    "Oil refineries": ["crude distillation pump", "hydrocracker flange", "flare knock-out drum"],
    "Coal mining": ["underground conveyor drive", "methane drainage fan", "longwall shearer"],
    "Chemical manufacturing": ["reactor feed manifold", "acid storage tank", "scrubber column"],
    "Power plants": ["steam turbine header", "main step-up transformer", "pulverizer mill"],
    "Heavy manufacturing": ["hydraulic forging press", "overhead gantry crane", "induction furnace"],
    "Pipeline operations": ["compressor station valve", "pig launcher trap", "booster pump seal"],
    "Electrical maintenance": ["11kV switchgear bay", "415V MCC panel", "busbar isolator"],
    "Material handling": ["automated palletizer", "warehouse forklift aisle", "bulk hopper conveyor"],
}


def priority_from_score(score: int) -> str:
    if score >= 85:
        return "Critical"
    if score >= 60:
        return "High"
    if score >= 30:
        return "Medium"
    return "Low"


def build_dataset(output_path: str = "ml/data/industrial_safety_training_dataset.csv", seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    # Generate balanced coverage across all 8 industries x 12 hazard categories (3 variations each = 288 base + extra = 384 rows)
    for industry in INDUSTRIES:
        equips = INDUSTRY_EQUIP[industry]
        for category in HAZARD_CATEGORIES:
            templates = SCENARIO_TEMPLATES[category]
            for idx, tpl in enumerate(templates):
                equip = equips[idx % len(equips)]
                desc = tpl["desc"].format(industry=industry.lower(), equip=equip)
                # Small deterministic jitter (+/- 2) to avoid rigid identical targets while preserving band consistency
                jitter = rng.choice([-2, -1, 0, 1, 2])
                score = max(5, min(99, tpl["base_score"] + jitter))
                rows.append({
                    "industry": industry,
                    "hazard_category": category,
                    "incident_description": desc,
                    "severity": tpl["severity"],
                    "likelihood": tpl["likelihood"],
                    "worker_exposure": tpl["exposure"],
                    "existing_safety_controls": tpl["controls"],
                    "control_failure_indicators": tpl["failures"],
                    "near_miss_classification": tpl["near_miss"],
                    "sif_precursor_classification": tpl["sif"],
                    "risk_score": score,
                    "risk_priority": priority_from_score(score),
                    "recommended_preventive_controls": tpl["actions"],
                })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fieldnames = [
        "industry",
        "hazard_category",
        "incident_description",
        "severity",
        "likelihood",
        "worker_exposure",
        "existing_safety_controls",
        "control_failure_indicators",
        "near_miss_classification",
        "sif_precursor_classification",
        "risk_score",
        "risk_priority",
        "recommended_preventive_controls",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} balanced industrial safety training records -> {output_path}")
    return rows


if __name__ == "__main__":
    build_dataset()
