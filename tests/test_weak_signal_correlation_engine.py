import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ai_services.weak_signal_engine import correlate_safety_records


REQUIRED_13_FIELDS = [
    "weak_signal_id",
    "potential_hazard_title",
    "potential_severity",
    "confidence_level",
    "connected_record_count",
    "original_record_ids",
    "original_sentences",
    "identified_relationships",
    "connection_explanation",
    "combined_potential_hazard",
    "supporting_evidence",
    "recommended_preventive_actions",
    "human_validation_status",
]


class TestWeakSignalCorrelationEngine(unittest.TestCase):
    def test_five_record_fire_explosion_scenario_and_13_fields(self):
        records = [
            {"record_id": "R001", "sentence": "Gas leakage detected near the processing unit."},
            {"record_id": "R002", "sentence": "Oil spillage observed in the same operating area."},
            {"record_id": "R003", "sentence": "An ignition source reported near the equipment."},
            {"record_id": "R004", "sentence": "Poor ventilation observed."},
            {"record_id": "R005", "sentence": "Previous leakage complaints were not resolved."},
        ]
        res = correlate_safety_records(records, use_embeddings=False)
        self.assertGreaterEqual(res["weak_signals_detected"], 1)
        for ws in res["weak_signals"]:
            for field in REQUIRED_13_FIELDS:
                self.assertIn(field, ws, f"Missing required field: {field}")
            self.assertIn(ws["connected_record_count"], (2, 3))
        all_hazards = {h for ws in res["weak_signals"] for h in ws["combined_potential_hazard"]}
        self.assertIn("Fire and explosion exposure", all_hazards)

    def test_large_input_partitioned_into_2_or_3_record_groups(self):
        records = [
            {"record_id": "M01", "sentence": "Conveyor machine guard removed on Packaging Line 2."},
            {"record_id": "M02", "sentence": "Safety interlock switch taped over on Packaging Line 2."},
            {"record_id": "M03", "sentence": "Motor coupling vibrating excessively on Packaging Line 2."},
            {"record_id": "M04", "sentence": "LOTO lock missing from local isolator on Packaging Line 2."},
            {"record_id": "M05", "sentence": "Operators clearing jammed material by hand near nip point on Packaging Line 2."},
            {"record_id": "M06", "sentence": "Emergency pull-cord slack and unresponsive on Packaging Line 2."},
            {"record_id": "M07", "sentence": "Previous maintenance request for guard repair overdue on Packaging Line 2."},
        ]
        res = correlate_safety_records(records, use_embeddings=False)
        self.assertGreaterEqual(res["weak_signals_detected"], 2)
        for ws in res["weak_signals"]:
            self.assertIn(ws["connected_record_count"], (2, 3), "Each weak signal group must have 2 or 3 records")

    def test_hard_negatives_different_locations_not_merged(self):
        records = [
            {"record_id": "U1-A", "sentence": "Gas leakage detected near Processing Unit A compressor.", "location": "Processing Unit A"},
            {"record_id": "U1-B", "sentence": "Welding sparks observed near Processing Unit A compressor.", "location": "Processing Unit A"},
            {"record_id": "U2-A", "sentence": "Scaffold guardrail missing on 6m platform in Tank Farm East.", "location": "Tank Farm East"},
            {"record_id": "U2-B", "sentence": "Worker observed without harness on 6m platform in Tank Farm East.", "location": "Tank Farm East"},
        ]
        res = correlate_safety_records(records, use_embeddings=False)
        self.assertEqual(res["weak_signals_detected"], 2)
        id_sets = [set(ws["original_record_ids"]) for ws in res["weak_signals"]]
        self.assertIn({"U1-A", "U1-B"}, id_sets)
        self.assertIn({"U2-A", "U2-B"}, id_sets)

    def test_low_evidence_group_visible_not_invented(self):
        records = [
            {"record_id": "B01", "sentence": "Routine housekeeping audit completed in Admin Block.", "location": "Admin Block"},
            {"record_id": "B02", "sentence": "Safety signage cleaned and legible in Admin Block.", "location": "Admin Block"},
        ]
        res = correlate_safety_records(records, use_embeddings=False)
        # Either 0 groups or a Low confidence Insufficient evidence group (never invented fire/explosion)
        for ws in res["weak_signals"]:
            self.assertEqual(ws["confidence_level"], "Low confidence")
            self.assertEqual(ws["combined_potential_hazard"], ["Insufficient evidence"])


if __name__ == "__main__":
    unittest.main()
