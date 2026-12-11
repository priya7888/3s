"""
Unit, Regression & Generalization Tests for Industrial Risk Scoring & XAI
"""

import unittest
from backend.app.ai_services.ai_service import analyze_safety_report
from backend.app.ai_services.risk_scoring import get_risk_priority


class TestRiskScoringCalibration(unittest.TestCase):
    def test_priority_bands(self):
        self.assertEqual(get_risk_priority(0), "Low")
        self.assertEqual(get_risk_priority(29), "Low")
        self.assertEqual(get_risk_priority(30), "Medium")
        self.assertEqual(get_risk_priority(59), "Medium")
        self.assertEqual(get_risk_priority(60), "High")
        self.assertEqual(get_risk_priority(84), "High")
        self.assertEqual(get_risk_priority(85), "Critical")
        self.assertEqual(get_risk_priority(100), "Critical")

    def test_regression_three_sample_reports(self):
        r1 = (
            "A maintenance worker reported a strong hydrocarbon gas smell near the pipeline maintenance area. "
            "Welding activities were being carried out approximately 20 metres away. "
            "Gas detector readings were fluctuating, and the ventilation system was not functioning properly."
        )
        r2 = (
            "A chemical storage tank developed a leakage near its outlet valve. "
            "Workers noticed unusual vapour formation and corrosion around the connecting pipeline. "
            "The leakage was temporarily covered without proper maintenance or isolation."
        )
        r3 = (
            "A coal conveyor belt started producing unusual vibration and overheating near its motor assembly. "
            "Workers noticed a burning smell, but production continued. "
            "The emergency shutdown mechanism had not been inspected recently."
        )

        res1 = analyze_safety_report("NEAR_MISS", r1)
        res2 = analyze_safety_report("UNSAFE_CONDITION", r2)
        res3 = analyze_safety_report("NEAR_MISS", r3)

        self.assertGreaterEqual(res1["ai_sif_score"], 90)
        self.assertLessEqual(res1["ai_sif_score"], 98)
        self.assertEqual(res1["score_breakdown"]["risk_priority"], "Critical")
        self.assertEqual(res1["sif_precursor_assessment"], "YES")

        self.assertGreaterEqual(res2["ai_sif_score"], 80)
        self.assertLessEqual(res2["ai_sif_score"], 95)
        self.assertIn(res2["score_breakdown"]["risk_priority"], ["High", "Critical"])
        self.assertEqual(res2["sif_precursor_assessment"], "YES")

        self.assertGreaterEqual(res3["ai_sif_score"], 75)
        self.assertLessEqual(res3["ai_sif_score"], 92)
        self.assertIn(res3["score_breakdown"]["risk_priority"], ["High", "Critical"])
        self.assertEqual(res3["sif_precursor_assessment"], "YES")

    def test_minor_hazards_do_not_receive_critical_scores(self):
        minor_cases = [
            "Empty plastic pallet slid off low-level hand truck in dispatch bay with zero injury and area was cleared immediately.",
            "Small caustic drip from pump seal into intact drip tray inside chemical bay; absorbent pads placed and maintenance tag raised.",
            "Fire extinguisher pressure gauge in office corridor found slightly below green zone during monthly check; spare unit placed immediately.",
        ]
        for txt in minor_cases:
            res = analyze_safety_report("UNSAFE_CONDITION", txt)
            self.assertLess(res["ai_sif_score"], 60, f"Minor case scored too high: {txt} -> {res['ai_sif_score']}")
            self.assertNotEqual(res["score_breakdown"]["risk_priority"], "Critical")

    def test_interacting_hazards_higher_than_isolated_observation(self):
        isolated = "Minor methane seepage noted at a sample valve stem during routine inspection; area gas detector functioning and area barricaded immediately."
        combined = (
            "A maintenance worker reported a strong hydrocarbon gas smell near the pipeline maintenance area. "
            "Welding activities were being carried out approximately 20 metres away. "
            "Gas detector readings were fluctuating, and the ventilation system was not functioning properly."
        )
        res_iso = analyze_safety_report("UNSAFE_CONDITION", isolated)
        res_comb = analyze_safety_report("NEAR_MISS", combined)
        self.assertGreater(res_comb["ai_sif_score"], res_iso["ai_sif_score"] + 25)

    def test_unseen_generalization_and_xai_completeness(self):
        unseen_high = (
            "In the power plant turbine hall, high-pressure steam header flange began hissing near an open 415V switchgear cabinet "
            "while two technicians were working without LOTO isolation or arc-flash barriers."
        )
        res = analyze_safety_report("NEAR_MISS", unseen_high)
        self.assertGreaterEqual(res["ai_sif_score"], 75)
        self.assertEqual(res["sif_precursor_assessment"], "YES")

        bd = res["score_breakdown"]
        self.assertIn("risk_priority", bd)
        self.assertIn("score_reasons", bd)
        self.assertIn("contributing_factors", bd)
        self.assertIn("missing_or_failed_controls", bd)
        self.assertIn("near_miss_classification", bd)
        self.assertTrue(len(bd["score_reasons"]) >= 1)
        self.assertTrue(len(res["all_detected_hazards"]) >= 1)
        self.assertTrue(bool(res["potential_consequence"]))

    def test_minor_cable_cover_vs_serious_steam_leak_and_consistency(self):
        from backend.app.ai_services.sif_assessment import compute_maut_risk_score

        tc1 = (
            "An employee noticed that a protective cable cover in an office corridor was slightly loose. "
            "No exposed wiring or electrical malfunction was observed."
        )
        tc2 = (
            "A maintenance team noticed steam escaping from a high-pressure pipeline near the turbine room. "
            "The surrounding insulation was damaged, and the pressure gauge showed abnormal fluctuations. "
            "Workers reported that the leakage had increased during the previous shift, but the equipment remained operational."
        )

        res1 = analyze_safety_report("UNSAFE_CONDITION", tc1)
        res2 = analyze_safety_report("UNSAFE_CONDITION", tc2)

        # TC1: Low risk, non-SIF, no immediate human review
        self.assertGreaterEqual(res1["ai_sif_score"], 10)
        self.assertLessEqual(res1["ai_sif_score"], 25)
        self.assertEqual(res1["score_breakdown"]["risk_priority"], "Low")
        self.assertEqual(res1["sif_precursor_assessment"], "NO")
        self.assertFalse(res1["score_breakdown"]["requires_immediate_human_review"])

        # TC2: Critical risk, SIF, immediate human review required
        self.assertGreaterEqual(res2["ai_sif_score"], 90)
        self.assertLessEqual(res2["ai_sif_score"], 98)
        self.assertEqual(res2["score_breakdown"]["risk_priority"], "Critical")
        self.assertEqual(res2["sif_precursor_assessment"], "YES")
        self.assertTrue(res2["score_breakdown"]["requires_immediate_human_review"])

        # Consistency check: direct compute_maut_risk_score matches analyze_safety_report
        direct_score_1 = compute_maut_risk_score(
            hazard=res1.get("identified_hazard"),
            energy_source=res1.get("energy_source"),
            exposure=res1.get("exposure"),
            barrier_status=res1.get("barrier_information") or "BARRIER_INSUFFICIENT_INFO",
            text=tc1,
        )
        direct_score_2 = compute_maut_risk_score(
            hazard=res2.get("identified_hazard"),
            energy_source=res2.get("energy_source"),
            exposure=res2.get("exposure"),
            barrier_status=res2.get("barrier_information") or "BARRIER_INSUFFICIENT_INFO",
            text=tc2,
        )
        self.assertEqual(res1["ai_sif_score"], direct_score_1)
        self.assertEqual(res2["ai_sif_score"], direct_score_2)

    def test_unseen_minor_electrical_vs_exposed_live_wiring(self):
        minor_panel = "Junction box label faded on low-voltage lighting circuit in break room; cover closed and no exposed wiring or heat."
        live_fault = "Exposed live 415V wiring sparking inside open motor control panel while technician worked without LOTO isolation."
        res_minor = analyze_safety_report("UNSAFE_CONDITION", minor_panel)
        res_live = analyze_safety_report("UNSAFE_CONDITION", live_fault)
        self.assertLess(res_minor["ai_sif_score"], 45)
        self.assertGreaterEqual(res_live["ai_sif_score"], 80)
        self.assertGreater(res_live["ai_sif_score"], res_minor["ai_sif_score"] + 40)

    def test_pipeline_fire_explosion_and_safeguard_differentiation(self):
        # 1. Pipeline fire/explosion hazard without injury mentioned
        fire_exp = analyze_safety_report(
            "NEAR_MISS",
            "High fire and explosion hazard observed near the main industrial hydrocarbon pipeline due to fuel vapour accumulation and a leaking flange seal."
        )
        self.assertGreaterEqual(fire_exp["ai_sif_score"], 75)
        self.assertIn(fire_exp["score_breakdown"]["risk_classification"], ["High", "Critical"])
        self.assertTrue(fire_exp["score_breakdown"]["requires_immediate_human_review"])

        # 2. Flammable gas leak without confirmed ignition source (75-90)
        gas_no_ign = analyze_safety_report(
            "UNSAFE_CONDITION",
            "Flammable hydrocarbon gas leakage detected at a pipeline valve connection in the compressor area. No hot work or ignition source is present nearby."
        )
        self.assertGreaterEqual(gas_no_ign["ai_sif_score"], 75)
        self.assertLessEqual(gas_no_ign["ai_sif_score"], 90)
        self.assertTrue(len(gas_no_ign["score_breakdown"]["missing_information_and_uncertainty"]) >= 1)

        # 3. Fire hazard with functioning safety controls < Fire hazard with failed controls
        fire_ok = analyze_safety_report(
            "NEAR_MISS",
            "Minor oily rag smoldering near pipeline maintenance bay; fire watch immediately extinguished it with an extinguisher and verified zero gas readings."
        )
        fire_fail = analyze_safety_report(
            "NEAR_MISS",
            "Hydrocarbon vapour accumulating near an industrial pipeline with damaged valve seal, active welding sparks nearby, gas detector alarm malfunctioning, and ventilation offline."
        )
        self.assertLess(fire_ok["ai_sif_score"], 55)
        self.assertGreaterEqual(fire_fail["ai_sif_score"], 94)
        self.assertGreater(fire_fail["ai_sif_score"], fire_ok["ai_sif_score"] + 40)

        # 4. Small controlled maintenance issue (20-35)
        small_maint = analyze_safety_report(
            "UNSAFE_CONDITION",
            "Small oil drip from hydraulic fitting into intact drip tray during routine pipeline inspection; absorbent pad placed and work order logged."
        )
        self.assertGreaterEqual(small_maint["ai_sif_score"], 15)
        self.assertLessEqual(small_maint["ai_sif_score"], 35)
        self.assertEqual(small_maint["sif_precursor_assessment"], "NO")

    def test_actual_fire_incidents_and_emergency_priority(self):
        # 1. "A heavy fire has erupted near a lift." (85-95, Critical, IMMEDIATE_EMERGENCY_RESPONSE)
        heavy_lift = analyze_safety_report("NEAR_MISS", "A heavy fire has erupted near a lift.")
        self.assertGreaterEqual(heavy_lift["ai_sif_score"], 85)
        self.assertLessEqual(heavy_lift["ai_sif_score"], 95)
        self.assertEqual(heavy_lift["score_breakdown"]["risk_classification"], "Critical")
        self.assertTrue(heavy_lift["score_breakdown"]["emergency_review_required"])
        self.assertEqual(heavy_lift["score_breakdown"]["emergency_classification"], "IMMEDIATE_EMERGENCY_RESPONSE")
        self.assertTrue(len(heavy_lift["score_breakdown"]["emergency_escalation_actions"]) >= 2)

        # 2. Minor maintenance with no fire (10-30, Low)
        minor = analyze_safety_report("UNSAFE_CONDITION", "Loose door hinge on storage room cabinet; no fire or electrical hazard observed.")
        self.assertGreaterEqual(minor["ai_sif_score"], 10)
        self.assertLessEqual(minor["ai_sif_score"], 30)
        self.assertEqual(minor["score_breakdown"]["risk_classification"], "Low")
        self.assertFalse(minor["score_breakdown"]["emergency_review_required"])

        # 3. Smoke detected, source/severity uncertain (45-70)
        smoke = analyze_safety_report("UNSAFE_CONDITION", "Light smoke detected near the packaging area; source and severity are currently unknown.")
        self.assertGreaterEqual(smoke["ai_sif_score"], 45)
        self.assertLessEqual(smoke["ai_sif_score"], 70)

        # 4. Small controlled fire with no exposure (60-75)
        small_fire = analyze_safety_report("NEAR_MISS", "Small trash bin fire in outdoor yard immediately extinguished by fire watch; zero worker exposure.")
        self.assertGreaterEqual(small_fire["ai_sif_score"], 60)
        self.assertLessEqual(small_fire["ai_sif_score"], 75)

        # 5. Uncontrolled fire near occupied area (85-95)
        occ_fire = analyze_safety_report("NEAR_MISS", "Uncontrolled flames erupting near the occupied assembly hall and elevator shaft; suppression system not yet activated.")
        self.assertGreaterEqual(occ_fire["ai_sif_score"], 85)
        self.assertLessEqual(occ_fire["ai_sif_score"], 95)
        self.assertTrue(occ_fire["score_breakdown"]["emergency_review_required"])

        # 6. Major spreading fire with people exposed (95-100)
        major_fire = analyze_safety_report("NEAR_MISS", "Major fire outbreak spreading rapidly across the warehouse with workers trapped near the exit and sprinklers offline.")
        self.assertGreaterEqual(major_fire["ai_sif_score"], 95)
        self.assertLessEqual(major_fire["ai_sif_score"], 100)

        # 7. Explosion followed by fire (95-100)
        explosion_fire = analyze_safety_report("NEAR_MISS", "Explosion followed by fire at the main compressor station with heavy flames and structural damage.")
        self.assertGreaterEqual(explosion_fire["ai_sif_score"], 95)
        self.assertLessEqual(explosion_fire["ai_sif_score"], 100)

    def test_seven_natural_language_descriptions_pass_validation_and_analyze(self):
        from backend.app.ai_services.safety_validity import classify_safety_observation_validity
        from backend.app.routers.analysis import handle_live_analysis, LiveAnalysisRequest

        descriptions = [
            "High gas explosion near an industrial pipeline.",
            "A worker noticed a slightly loose cable cover.",
            "Heavy fire erupted near a lift.",
            "Chemical leakage from a storage tank.",
            "Steam escaping from a high-pressure pipeline.",
            "Unusual vibration in a coal conveyor motor.",
            "Worker almost slipped on an oily floor.",
        ]

        for desc in descriptions:
            validity = classify_safety_observation_validity(desc)
            self.assertTrue(validity["is_valid_safety_observation"], f"Rejected by validity: {desc} -> {validity}")
            self.assertFalse(validity["is_unrelated"], f"Marked unrelated: {desc}")

            live_res = handle_live_analysis(LiveAnalysisRequest(report_text=desc, location="Unit 1"))
            self.assertFalse(live_res.get("is_unrelated", False), f"handle_live_analysis rejected: {desc}")
            self.assertGreater(live_res.get("sif_potential_score", 0), 0)

        # Vague input preserves description and asks for details instead of "Enter correct issue"
        vague_res = handle_live_analysis(LiveAnalysisRequest(report_text="something happened", location="Unit 1"))
        self.assertTrue(vague_res.get("is_insufficient_information"))
        self.assertEqual(vague_res.get("description"), "something happened")

    def test_active_lpg_leak_failed_isolation_and_cross_module_consistency(self):
        from backend.app.ai_services.sif_assessment import compute_maut_risk_score
        from backend.app.routers.analysis import handle_live_analysis, LiveAnalysisRequest
        from backend.app.services.risk_assessment_service import assess_safety_report_hybrid

        lpg_text = (
            "An operator detected a continuous LPG leak from a storage tank connection. "
            "A strong gas smell was reported across the surrounding area, and the gas detection system activated an alarm. "
            "The isolation valve was not responding properly, and nearby workers were still present."
        )

        # 1. Direct centralized hybrid service
        hybrid = assess_safety_report_hybrid(lpg_text, report_type="NEAR_MISS")
        # 2. Full AI pipeline
        ai_res = analyze_safety_report("NEAR_MISS", lpg_text)
        # 3. Live analysis endpoint handler
        live_res = handle_live_analysis(LiveAnalysisRequest(report_text=lpg_text, location="Unit 1"))
        # 4. Direct compute_maut_risk_score (used by report_service, batch_upload, sif_precursors, weak_signals)
        maut_score = compute_maut_risk_score(
            hazard=ai_res.get("identified_hazard"),
            energy_source=ai_res.get("energy_source"),
            exposure=ai_res.get("exposure"),
            barrier_status=ai_res.get("barrier_information") or "BARRIER_INSUFFICIENT_INFO",
            text=lpg_text,
        )

        self.assertGreaterEqual(hybrid["risk_score"], 90)
        self.assertLessEqual(hybrid["risk_score"], 98)
        self.assertEqual(hybrid["risk_classification"], "Critical")
        self.assertTrue(hybrid["emergency_priority"])
        self.assertEqual(hybrid["emergency_classification"], "IMMEDIATE_EMERGENCY_RESPONSE")
        self.assertTrue(any("isolation" in c.lower() for c in hybrid["missing_or_failed_controls"]))
        self.assertIn("fire", ai_res["potential_consequence"].lower())
        self.assertIn("explosion", ai_res["potential_consequence"].lower())
        # Do not assume ignition source or exact gas concentration when unstated
        self.assertTrue(any("ignition" in u.lower() for u in hybrid["missing_information_and_uncertainty"]))
        self.assertTrue(any("concentration" in u.lower() for u in hybrid["missing_information_and_uncertainty"]))

        # Cross-module score consistency
        self.assertEqual(ai_res["ai_sif_score"], hybrid["risk_score"])
        self.assertEqual(live_res["sif_potential_score"], hybrid["risk_score"])
        self.assertEqual(maut_score, hybrid["risk_score"])


if __name__ == "__main__":
    unittest.main()
