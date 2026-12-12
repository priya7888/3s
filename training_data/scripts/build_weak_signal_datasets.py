"""
Synthetic Dataset Builder for the Weak Signal Correlation Engine
================================================================
Generates 3 strictly separated synthetic datasets (never mixed with real reports):
1. observation_entities_synthetic.jsonl   (Individual observation entity extraction)
2. relation_classification_synthetic.csv  (Pairwise relationship classification + hard negatives)
3. group_hazard_inference_synthetic.jsonl (Variable-size 2..9+ record multi-label hazard groups)

Includes group_id on all relational/group records to guarantee leak-free
train / validation / test splitting.
"""

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "training_data" / "weak_signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

RELATION_CLASSES = [
    "Shared hazard mechanism",
    "Contributing condition",
    "Common equipment or location",
    "Potential escalation",
    "Related unsafe activity",
    "Unrelated observations",
]

HAZARD_LABELS = [
    "Fire and explosion exposure",
    "Unexpected energy release",
    "Working at height exposure",
    "Confined space exposure",
    "Line of fire exposure",
    "Mechanical injury exposure",
    "Chemical exposure",
]

UNITS = ["Processing Unit A", "Compressor House B", "Tank Farm East", "Distillation Column C", "Boiler Bay 2", "Loading Gantry 4"]
EQUIPMENTS = ["gas compressor", "storage tank valve", "heat exchanger", "overhead crane", "switchgear panel", "conveyor belt", "scaffold platform", "reactor vessel"]


def build_entity_dataset() -> List[Dict[str, Any]]:
    templates = [
        {
            "sentence": "Gas leakage detected near the processing unit flange.",
            "hazard": "Gas Leakage & Flammable Atmosphere",
            "equipment": "flange",
            "location": "processing unit",
            "activity": "process operation",
            "unsafe_act": None,
            "unsafe_condition": "Active hydrocarbon gas leak",
            "energy_source": "CHEMICAL",
            "substance": "flammable gas",
            "potential_consequence": "Fire or vapor cloud explosion",
        },
        {
            "sentence": "Oil spillage observed in the same operating area near pump P-102.",
            "hazard": "Flammable Liquid Spill",
            "equipment": "pump P-102",
            "location": "operating area",
            "activity": "fluid transfer",
            "unsafe_act": None,
            "unsafe_condition": "Uncontained oil spillage",
            "energy_source": "CHEMICAL",
            "substance": "oil",
            "potential_consequence": "Pool fire or slip hazard",
        },
        {
            "sentence": "Welding sparks observed near the compressor without a fire watch.",
            "hazard": "Fire & Thermal Ignition Hazard",
            "equipment": "compressor",
            "location": "compressor area",
            "activity": "welding",
            "unsafe_act": "Hot work without fire watch",
            "unsafe_condition": "Uncontrolled ignition source",
            "energy_source": "THERMAL",
            "substance": None,
            "potential_consequence": "Ignition of flammable vapors",
        },
        {
            "sentence": "Technician opened 11kV switchgear panel without LOTO isolation.",
            "hazard": "Electrical Arc Flash & Shock Hazard",
            "equipment": "11kV switchgear panel",
            "location": "substation",
            "activity": "electrical maintenance",
            "unsafe_act": "Working on energized equipment without LOTO",
            "unsafe_condition": "Exposed live electrical conductors",
            "energy_source": "ELECTRICAL",
            "substance": None,
            "potential_consequence": "Electrocution or arc flash burn",
        },
        {
            "sentence": "Scaffold guardrail missing on 6m platform during pipe fitting.",
            "hazard": "Work at Height & Fall Hazard",
            "equipment": "scaffold platform",
            "location": "pipe rack",
            "activity": "pipe fitting",
            "unsafe_act": None,
            "unsafe_condition": "Missing fall protection guardrail at height",
            "energy_source": "GRAVITY",
            "substance": None,
            "potential_consequence": "Fatal fall from elevation",
        },
        {
            "sentence": "Worker entered storage tank confined space before atmospheric gas test.",
            "hazard": "Atmospheric & Confined Space Hazard",
            "equipment": "storage tank",
            "location": "tank farm",
            "activity": "confined space entry",
            "unsafe_act": "Entry without atmospheric testing",
            "unsafe_condition": "Unverified toxic or oxygen-deficient atmosphere",
            "energy_source": "CHEMICAL",
            "substance": "toxic vapor",
            "potential_consequence": "Asphyxiation or toxic inhalation",
        },
        {
            "sentence": "Conveyor machine guard removed while drive belt remained running.",
            "hazard": "Mechanical Entanglement Hazard",
            "equipment": "conveyor belt",
            "location": "packaging line",
            "activity": "conveyor inspection",
            "unsafe_act": "Operating unguarded rotating machinery",
            "unsafe_condition": "Missing machine guard",
            "energy_source": "KINETIC",
            "substance": None,
            "potential_consequence": "Amputation or severe crushing injury",
        },
        {
            "sentence": "High-pressure steam line relief valve chattering above 12 bar.",
            "hazard": "High-Pressure Release Hazard",
            "equipment": "steam line relief valve",
            "location": "boiler bay",
            "activity": "steam generation",
            "unsafe_act": None,
            "unsafe_condition": "Overpressure fluctuation on steam line",
            "energy_source": "PRESSURE",
            "substance": "steam",
            "potential_consequence": "Line rupture and thermal blast",
        },
        {
            "sentence": "Corrosive acid dripping from cracked outlet valve onto concrete floor.",
            "hazard": "Chemical Spill & Exposure Hazard",
            "equipment": "outlet valve",
            "location": "chemical dosing bay",
            "activity": "chemical transfer",
            "unsafe_act": None,
            "unsafe_condition": "Cracked valve leaking corrosive acid",
            "energy_source": "CHEMICAL",
            "substance": "acid",
            "potential_consequence": "Chemical burns and toxic fume exposure",
        },
    ]

    records = []
    idx = 1
    for rep in range(12):
        for tpl in templates:
            unit = UNITS[(idx + rep) % len(UNITS)]
            rec = dict(tpl)
            rec["record_id"] = f"ENT-{idx:04d}"
            if rep > 0:
                rec["sentence"] = f"At {unit}: {tpl['sentence']}"
                rec["location"] = unit
            rec["data_origin"] = "SYNTHETIC_WEAK_SIGNAL_BENCHMARK"
            records.append(rec)
            idx += 1
    return records


def build_relation_dataset(rng: random.Random) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    pair_id = 1

    # Scenario templates per relation class
    positive_scenarios = [
        # Potential escalation
        ("Potential escalation", [
            ("Gas leakage detected near {unit} {equip}.", "An ignition source was reported near {unit} {equip}."),
            ("Flammable hydrocarbon vapor detected in {unit}.", "Grinding sparks observed in {unit} without hot work permit."),
            ("Pressure rising rapidly on {unit} {equip}.", "Emergency relief valve on {unit} {equip} is seized shut."),
            ("Corrosive acid mist escaping in {unit}.", "Ventilation exhaust fan in {unit} is offline."),
            ("Oil spillage accumulated beneath {unit} {equip}.", "Uninsulated hot exhaust manifold running in {unit}."),
            ("Live 11kV cable insulation damaged in {unit}.", "Rainwater pooling around {unit} cable trench."),
        ]),
        # Contributing condition
        ("Contributing condition", [
            ("Gas leakage detected near {unit} {equip}.", "Poor ventilation observed in {unit}."),
            ("Gas leakage detected near {unit} {equip}.", "Previous leakage complaints at {unit} were not resolved."),
            ("Worker working at 6m height on {unit} scaffold.", "Scaffold toe-boards and mid-rails are missing in {unit}."),
            ("Confined space entry underway at {unit} vessel.", "Portable gas detector calibration is overdue at {unit}."),
            ("Chemical transfer ongoing at {unit} {equip}.", "Emergency eyewash station in {unit} has no water pressure."),
            ("Heavy lifting with crane at {unit}.", "High wind gusts recorded at {unit} above safe limit."),
        ]),
        # Shared hazard mechanism
        ("Shared hazard mechanism", [
            ("Methane seepage found at {unit} valve stem.", "Hydrocarbon odor reported near {unit} flange seal."),
            ("Arcing noticed inside {unit} MCC cabinet.", "Exposed live busbar cover loose in {unit} substation."),
            ("Hydraulic hose weeping under pressure at {unit}.", "Pressure gauge spiking erratically on {unit} manifold."),
            ("Acid spill observed near {unit} dosing pump.", "Caustic drum leaking around bung seal in {unit}."),
            ("Worker standing under suspended pipe at {unit}.", "Unbarricaded crane swing radius at {unit}."),
        ]),
        # Common equipment or location
        ("Common equipment or location", [
            ("Abnormal vibration detected on {unit} {equip}.", "Oil seal weeping around {unit} {equip} bearing."),
            ("Guardrail bolt loose on {unit} {equip}.", "Walkway grating corroded near {unit} {equip}."),
            ("Permit log incomplete at {unit} {equip}.", "Fire extinguisher tag expired near {unit} {equip}."),
            ("Insulation torn on {unit} {equip}.", "Minor steam hiss noted at {unit} {equip}."),
        ]),
        # Related unsafe activity
        ("Related unsafe activity", [
            ("Operator bypassed safety interlock on {unit} {equip}.", "Maintenance crew worked on {unit} {equip} without LOTO."),
            ("Welder started hot work in {unit} without permit.", "Standby fire watch left {unit} area unattended."),
            ("Technician climbed {unit} ladder without fall arrest.", "Tools carried by hand up {unit} ladder without tool lanyard."),
            ("Forklift reversed in {unit} without spotter.", "Pedestrians walking through {unit} loading lane."),
        ]),
    ]

    for rel_label, pairs in positive_scenarios:
        for g_idx in range(30):
            unit = UNITS[g_idx % len(UNITS)]
            equip = EQUIPMENTS[(g_idx + len(rel_label)) % len(EQUIPMENTS)]
            t_idx = g_idx % len(pairs)
            t1, t2 = pairs[t_idx]
            rows.append({
                "pair_id": f"PAIR-{pair_id:05d}",
                "group_id": f"RELGRP-{rel_label[:4].upper()}-T{t_idx:02d}",
                "text_a": t1.format(unit=unit, equip=equip),
                "text_b": t2.format(unit=unit, equip=equip),
                "location_a": unit,
                "location_b": unit,
                "equipment_a": equip,
                "equipment_b": equip,
                "relation_label": rel_label,
                "is_hard_negative": 0,
                "data_origin": "SYNTHETIC_WEAK_SIGNAL_BENCHMARK",
            })
            pair_id += 1

    # Hard negatives: lexically similar sentences, DIFFERENT units/equipment or controlled/unrelated!
    hard_negatives = [
        ("Gas leakage detected near Processing Unit A compressor.", "Gas detector passed scheduled bump test in Tank Farm East.", "Processing Unit A", "Tank Farm East", "compressor", "gas detector"),
        ("Welding sparks observed in Boiler Bay 2.", "Oil spillage cleaned and absorbed in Loading Gantry 4.", "Boiler Bay 2", "Loading Gantry 4", "welder", "drum"),
        ("Poor ventilation reported in Compressor House B.", "Scaffold inspection passed with green tag in Distillation Column C.", "Compressor House B", "Distillation Column C", "fan", "scaffold"),
        ("Gas smell reported in Processing Unit A; zero LEL verified and isolated.", "Gas cylinder stored properly in fenced rack at Tank Farm East.", "Processing Unit A", "Tank Farm East", "valve", "cylinder"),
        ("11kV switchgear locked and tagged out in Substation 1.", "Office corridor cable cover slightly loose in Admin Block.", "Substation 1", "Admin Block", "switchgear", "cable cover"),
        ("Crane lifting steel beam in Loading Gantry 4.", "Conveyor guard inspected and intact in Packaging Line 2.", "Loading Gantry 4", "Packaging Line 2", "crane", "conveyor"),
        ("Steam pressure normal after maintenance in Boiler Bay 2.", "Minor water drip in drip tray under Tank Farm East.", "Boiler Bay 2", "Tank Farm East", "boiler", "drip tray"),
        ("Fire drill completed cleanly at Assembly Point B.", "Hot work permit properly closed in Processing Unit A.", "Assembly Point B", "Processing Unit A", "alarm", "torch"),
    ]

    for g_idx in range(90):
        hn_idx = g_idx % len(hard_negatives)
        t1, t2, loc_a, loc_b, eq_a, eq_b = hard_negatives[hn_idx]
        rows.append({
            "pair_id": f"PAIR-{pair_id:05d}",
            "group_id": f"RELGRP-HARDNEG-T{hn_idx:02d}",
            "text_a": t1,
            "text_b": t2,
            "location_a": loc_a,
            "location_b": loc_b,
            "equipment_a": eq_a,
            "equipment_b": eq_b,
            "relation_label": "Unrelated observations",
            "is_hard_negative": 1,
            "data_origin": "SYNTHETIC_WEAK_SIGNAL_BENCHMARK",
        })
        pair_id += 1

    # Standard unrelated negative pairs across distinct hazards & locations
    unrelated_pool = [
        ("Empty cardboard box moved from hallway in Admin Block.", "Admin Block", "none"),
        ("Routine forklift pre-use checklist signed in Warehouse 3.", "Warehouse 3", "forklift"),
        ("Printer paper jammed in Control Room 1.", "Control Room 1", "printer"),
        ("Handrail painted yellow along Walkway South.", "Walkway South", "handrail"),
        ("Water bottle left on breakroom table.", "Breakroom", "none"),
        ("Safety poster replaced at Gate 2.", "Gate 2", "signage"),
    ]
    for g_idx in range(70):
        a_idx = g_idx % len(unrelated_pool)
        b_idx = (g_idx + 2) % len(unrelated_pool)
        ta, la, ea = unrelated_pool[a_idx]
        tb, lb, eb = unrelated_pool[b_idx]
        rows.append({
            "pair_id": f"PAIR-{pair_id:05d}",
            "group_id": f"RELGRP-NEG-T{a_idx:02d}_{b_idx:02d}",
            "text_a": ta,
            "text_b": tb,
            "location_a": la,
            "location_b": lb,
            "equipment_a": ea,
            "equipment_b": eb,
            "relation_label": "Unrelated observations",
            "is_hard_negative": 0,
            "data_origin": "SYNTHETIC_WEAK_SIGNAL_BENCHMARK",
        })
        pair_id += 1

    rng.shuffle(rows)
    return rows


def build_group_hazard_dataset(rng: random.Random) -> List[Dict[str, Any]]:
    """
    Variable-size groups (2 to 8+ records) with multi-label emerging hazards.
    Includes the canonical 5-record Fire/Explosion scenario and negative/benign groups.
    """
    group_templates = [
        # 5-record Fire & explosion
        (["Fire and explosion exposure"], [
            "Gas leakage detected near the processing unit.",
            "Oil spillage observed in the same operating area.",
            "An ignition source reported near the equipment.",
            "Poor ventilation observed in the operating area.",
            "Previous leakage complaints were not resolved.",
        ]),
        # 6-record Fire & explosion + Chemical exposure
        (["Fire and explosion exposure", "Chemical exposure"], [
            "Hydrocarbon vapor detected around storage tank manifold.",
            "Flammable solvent drum left uncapped nearby.",
            "Welding sparks observed 4 meters away.",
            "Ventilation blower offline in tank enclosure.",
            "Gas detector alarm silenced by operator.",
            "Operators present in area without respiratory protection.",
        ]),
        # 3-record Unexpected energy release + Line of fire
        (["Unexpected energy release", "Line of fire exposure"], [
            "Technician opened 11kV switchgear without LOTO isolation.",
            "Breaker interlock was bypassed during testing.",
            "Worker standing directly in front of energized panel.",
        ]),
        # 4-record Unexpected energy release + Mechanical injury
        (["Unexpected energy release", "Mechanical injury exposure"], [
            "High-pressure hydraulic line surging above 250 bar.",
            "Hose whip-check restraint missing on manifold.",
            "Isolation valve handle jammed partially open.",
            "Maintenance fitter working adjacent to pressurized line.",
        ]),
        # 3-record Working at height + Line of fire
        (["Working at height exposure", "Line of fire exposure"], [
            "Scaffold guardrail missing on 8m elevation deck.",
            "Worker observed without harness tie-off on upper deck.",
            "Unbarricaded walkway directly below scaffold drop zone.",
        ]),
        # 4-record Confined space + Chemical exposure
        (["Confined space exposure", "Chemical exposure"], [
            "Worker entered reactor vessel manhole without entry permit.",
            "Pre-entry atmospheric oxygen and H2S gas test skipped.",
            "Forced air ventilation duct disconnected from vessel.",
            "Standby hole-watch absent from vessel entrance.",
        ]),
        # 7-record multi-hazard Mechanical + Unexpected energy release + Line of fire
        (["Mechanical injury exposure", "Unexpected energy release", "Line of fire exposure"], [
            "Conveyor machine guard removed on line 2.",
            "Safety interlock switch taped over to keep belt running.",
            "Motor coupling vibrating excessively during shift.",
            "LOTO lock missing from local isolator.",
            "Operators clearing jammed material by hand near nip point.",
            "Emergency pull-cord slack and unresponsive.",
            "Previous maintenance request for guard repair overdue.",
        ]),
        # 2-record Chemical exposure
        (["Chemical exposure"], [
            "Corrosive acid leaking from cracked dosing valve.",
            "Emergency safety shower and eyewash blocked by pallets.",
        ]),
        # 2-record Benign / Insufficient evidence (NO hazard)
        ([], [
            "Routine housekeeping audit completed in admin office.",
            "Safety signage cleaned and legible at main gate.",
        ]),
        # 3-record Benign / Controlled (NO hazard)
        ([], [
            "Small water drip caught cleanly in intact drip tray.",
            "Work order logged for minor door hinge adjustment.",
            "Fire extinguisher monthly inspection tag verified.",
        ]),
    ]

    groups = []
    gid = 1
    for rep in range(25):
        for tpl_idx, (labels, sentences) in enumerate(group_templates):
            unit = UNITS[(gid + rep) % len(UNITS)]
            recs = []
            for i, s in enumerate(sentences):
                recs.append({
                    "record_id": f"GRP{gid:04d}-R{i+1:02d}",
                    "sentence": f"[{unit}] {s}" if rep > 0 else s,
                    "location": unit,
                })
            groups.append({
                "group_id": f"GRP-{gid:04d}",
                "split_group": f"TPL-{tpl_idx:02d}",
                "record_count": len(recs),
                "records": recs,
                "hazard_labels": labels,
                "data_origin": "SYNTHETIC_WEAK_SIGNAL_BENCHMARK",
            })
            gid += 1
    rng.shuffle(groups)
    return groups


def main() -> None:
    rng = random.Random(SEED)

    entities = build_entity_dataset()
    ent_path = OUT_DIR / "observation_entities_synthetic.jsonl"
    with open(ent_path, "w", encoding="utf-8") as f:
        for row in entities:
            f.write(json.dumps(row) + "\n")

    relations = build_relation_dataset(rng)
    rel_path = OUT_DIR / "relation_classification_synthetic.csv"
    with open(rel_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(relations[0].keys()))
        writer.writeheader()
        writer.writerows(relations)

    groups = build_group_hazard_dataset(rng)
    grp_path = OUT_DIR / "group_hazard_inference_synthetic.jsonl"
    with open(grp_path, "w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")

    print(f"[+] Wrote {len(entities)} entity records -> {ent_path}")
    print(f"[+] Wrote {len(relations)} relation pairs -> {rel_path}")
    print(f"[+] Wrote {len(groups)} variable-size hazard groups -> {grp_path}")


if __name__ == "__main__":
    main()
