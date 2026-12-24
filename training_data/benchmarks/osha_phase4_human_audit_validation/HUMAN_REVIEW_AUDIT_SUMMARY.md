# Human Label Audit Summary — Phase 4 Unresolved Label-Quality & Review Queue

> **Status:** Audit Complete — **NO LABELS AUTO-APPROVED / ALL ORIGINAL RECORDS & ANNOTATIONS PRESERVED**
> **Generated Artifact Directory:** `training_data/benchmarks/osha_phase4_human_audit_validation/`
> **Prioritized Review Queue CSV (`2,163` rows):** [prioritized_human_review_summary.csv](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase4_human_audit_validation/prioritized_human_review_summary.csv)

---

## 1. Inspection of Five Baseline Reports & Unresolved Label-Quality Issues

| Baseline Artifact Audited | Key Finding / Unresolved Label-Quality Issue Quantified |
| --- | --- |
| 1. [human_review_annotation_queue.csv](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase3_validation/human_review_annotation_queue.csv) | **`0 / 1,503`** rows verified (`human_verified_sif_label` is 100% blank). Further audit caught **`33` `PHASE3_AUDIT_HEURISTIC_FALSE_ALARM` traps** where Phase 3's own audit rule spuriously flagged real machinery/gas-ignition/high-temp caustic incidents (e.g., `"Food and beverage processing machinery"` matched `"food"`). Proves automated audit flags must **not** auto-flip labels without human sign-off. |
| 2. [FINAL_PHASE_ABC_COMPARISON_REPORT.md](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase3_validation/FINAL_PHASE_ABC_COMPARISON_REPORT.md) | **`63,226`** unseen OSHA SIF records remain `UNCERTAIN_NEEDS_REVIEW` (`59.8%` of `105,772`). On the `1,503` review queue, Phase 2 vs Rebalanced SIF candidates disagree on **`403`** rows (`Production` vs `Rebalanced` disagree on **`579`**), and Rebalanced leans `SIF-potential` on **`365`** vs `Non-SIF-potential` on **`238`** of the `603` queued `UNCERTAIN` rows. |
| 3. [PHASE2_SIF_IOGP_REPORT.md](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase2_sif_iogp/PHASE2_SIF_IOGP_REPORT.md) | **`60,689`** OSHA IOGP records (`57,127` `UNMATCHED_UNCERTAIN` + `3,562` `MULTI_RULE_MATCH`) were excluded from single-label training without any human-review queue, and **`0`** OSHA rows could be used for Risk Scoring or Weak Signal models (`98.14%` missing `barrier_failure`). |
| 4. [phase2_evaluation_results.json](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase2_sif_iogp/phase2_evaluation_results.json) (IOGP) | On the `8,689`-row held-out OSHA IOGP test, **`215` (`2.47%`)** are `CONTRADICTED_OR_INCIDENTAL` keyword matches (`190` `Driving` FPs on `Fall on same level` / `Trailers` / `Parking lot`; `22` `Working at Height` FPs; `3` `Other`), **`1,521` (`17.50%`)** are `UNCONFIRMED_BY_OIICS`, `Work Authorisation` has **`0`** OSHA test support, and synthetic IOGP has only **`142`** unique 4-word opening prefixes (template memorization). |
| 5. [CANDIDATE_COMPARISON_REPORT.md](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_hazard_phase1/candidate_model/CANDIDATE_COMPARISON_REPORT.md) | `PRESSURE_THERMAL` has `70.9:1` train imbalance (`79` test rows, F1 `0.6769`); `653` bidirectional boundary errors occur between `MATERIAL_HANDLING_VEHICLE` and `MACHINERY_CAUGHT_STRUCK` plus `309` `FALL_SLIP_TRIP` → `MATERIAL_HANDLING_VEHICLE` collisions; and `unified_test.csv` (`MSHA`/`NRC`/`NOAA`) is missing on disk. |

### Top Excluded Multi-Rule IOGP Combinations (`3,562` Rows Excluded from Single-Label Training)
- `Driving + Line of Fire`: `1,151`
- `Driving + Safe Mechanical Lifting`: `776`
- `Driving + Working at Height`: `474`
- `Safe Mechanical Lifting + Working at Height`: `208`
- `Driving + Hot Work`: `180`
- `Line of Fire + Safe Mechanical Lifting`: `134`
- `Hot Work + Working at Height`: `111`

---

## 2. Prioritized Human-Review Queue Structure (`2,163` Records)

All `2,163` records in [prioritized_human_review_summary.csv](file:///c:/Users/yagna/OneDrive/Desktop/SAFTEY%20AI/safety_intelligence/training_data/benchmarks/osha_phase4_human_audit_validation/prioritized_human_review_summary.csv) preserve `human_verified_label = ""` and `human_approval_status = "PENDING_HUMAN_REVIEW"`. Every row carries `report_id`, `source_upa`, `original_narrative`, `existing_rule_label`, model predictions (`prod_model_prediction`, `candidate_model_prediction`, `rebalanced_candidate_prediction`), a non-approved `proposed_label_for_human_review`, OIICS metadata, and `reason_for_review`.

| Priority Tier | Domain | Count | Scope & Review Focus |
| --- | --- | ---: | --- |
| `P1_CRITICAL_SIF_AUDIT_HEURISTIC_TRAP` | SIF | **33** | Phase 3 `SUSPECTED_FP_*` flag fired on severe machinery/caustic/ignition narratives — verify keeping `SIF-potential` |
| `P1_HIGH_SIF_OIICS_CONFLICT` | SIF | **667** | True OIICS vs rule-label conflicts (environmental heat/dehydration tagged SIF, or same-level intracranial/high-severity OIICS tagged Non-SIF) |
| `P2_HIGH_IOGP_KEYWORD_CONTRADICTION` | IOGP | **215** | All `CONTRADICTED_OR_INCIDENTAL` rows from `osha_iogp_test.csv` (primarily same-level parking-lot/trailer slips tagged `Driving` or `Working at Height`) |
| `P2_MEDIUM_IOGP_MULTI_RULE_CONFLICT` | IOGP | **200** | Stratified sample of `MULTI_RULE_MATCH` rows needing primary-rule priority or multi-label schema approval |
| `P2_MEDIUM_IOGP_OIICS_UNCONFIRMED` | IOGP | **245** | Stratified `UNCONFIRMED_BY_OIICS` rows across IOGP rules (e.g., furniture lifting vs crane/hoist rigging) |
| `P3_MEDIUM_SIF_UNCERTAIN` | SIF | **603** | Stratified `UNCERTAIN_NEEDS_REVIEW` rows (`343` high-signal narrative/OIICS + `260` ambiguous) excluded from supervised training |
| `P4_SPOT_CHECK_CLEAN_SIF` | SIF | **200** | Unconflicted `CLEAN` SIF (`100`) and Non-SIF (`100`) spot-check calibration samples |
| **Total** | **SIF + IOGP** | **2,163** | **0 auto-approved / 2,163 `PENDING_HUMAN_REVIEW`** |

---

## 3. Representative Human-Review Case Samples (Selected Across Priority Tiers)

### A. `P1_CRITICAL_SIF_AUDIT_HEURISTIC_TRAP` (`33` rows — Do Not Auto-Flip!)
1. **ID `2015063667` (`UPA: 992312`)**
   - **Original Narrative:** *"An employee was washing out the RS2 screw. While the employee's hand was in the RS2 screw, another employee activated/enabled the A station via the computer, causing the RS2 screw to turn. This action lacerated the employee's palm, severing the tendons. The RS2 screw was not locked out at the time..."*
   - **Labels & Predictions:** Rule=`SIF-potential` | Prod=`Non-SIF-potential (p=0.096)` | Phase 2 Cand=`SIF-potential (p=0.891)` | Rebalanced Cand=`SIF-potential (p=0.813)`
   - **Proposed Hypothesis:** `SIF-potential (Propose KEEP SIF — Audit Heuristic Misfire)`
   - **Reason for Review:** Phase 3 `SUSPECTED_FP_ENV_HEAT_OR_FOOD` matched substring `'Food and beverage processing machinery-specialized, n.e.c.'`, yet narrative/OIICS shows unisolated powered screw activation (`Caught in running equipment or machinery during maintenance, cleaning`; `Hospitalized`).
2. **ID `2015086065` (`UPA: 1013736`)**
   - **Original Narrative:** *"An maintenance employee opened a closed panel of an energized motor which activated unexpectedly catching the employee's index, ring and middle fingers in the pulley system and causing an amputation injury."*
   - **Labels & Predictions:** Rule=`SIF-potential` | Prod=`Non-SIF-potential (p=0.143)` | Phase 2 Cand=`SIF-potential (p=0.968)` | Rebalanced Cand=`SIF-potential (p=0.926)`
   - **Proposed Hypothesis:** `SIF-potential (Propose KEEP SIF — Audit Heuristic Misfire)`
   - **Reason for Review:** Same `'Food and beverage processing machinery'` substring misfire on an energized-motor amputation (`Hospitalized; Amputation`).

### B. `P1_HIGH_SIF_OIICS_CONFLICT` (`667` rows — True Rule vs. OIICS Disagreements)
3. **ID `2015063680` (`UPA: 993092`) — Environmental Heat Suspected False Positive**
   - **Original Narrative:** *"An employee, performing duties as a mail career, was hospitalized for dehydration due to heat stress."*
   - **Labels & Predictions:** Rule=`SIF-potential` | Prod=`Non-SIF-potential (p=0.066)` | Phase 2 Cand=`SIF-potential (p=0.995)` | Rebalanced Cand=`Non-SIF-potential (p=0.022)`
   - **Proposed Hypothesis:** `Non-SIF-potential or Heat-Specific Protocol (Propose RECLASSIFY / SEPARATE)`
   - **Reason for Review:** OIICS `Exposure to environmental heat` / `Heat-environmental` (`Hospitalized`); rule triggered thermal energy on outdoor heat stress, whereas Rebalanced SIF Candidate correctly rejects it (`p=0.022`).
4. **ID `2015063405` (`UPA: 990157`) — Mixed Heat + Welding Context**
   - **Original Narrative:** *"An employee welding on the hospital roof suffered heat-related symptoms."*
   - **Labels & Predictions:** Rule=`SIF-potential` | Prod=`Non-SIF-potential (p=0.120)` | Phase 2 Cand=`SIF-potential (p=1.000)` | Rebalanced Cand=`SIF-potential (p=0.964)`
   - **Proposed Hypothesis:** `Non-SIF-potential or Heat-Specific Protocol (Propose RECLASSIFY / SEPARATE)`
   - **Reason for Review:** Models predict SIF due to `"welding"` + `"roof"`, while OIICS records `Exposure to environmental heat` (`Hospitalized`). Human reviewer needed to confirm heat stress vs hot-work/height risk.
5. **ID `2015020501` (`UPA: 963022`) — Suspected False Negative (Intracranial Head Injury)**
   - **Original Narrative:** *"Employee fell and hit his head in the parking lot as he was coming to work. The employee had a bleeding wound to the head and was admitted to Reading Hospital."*
   - **Labels & Predictions:** Rule=`Non-SIF-potential` | Prod=`Non-SIF-potential (p=0.072)` | Phase 2 Cand=`Non-SIF-potential (p=0.069)` | Rebalanced Cand=`Non-SIF-potential (p=0.156)`
   - **Proposed Hypothesis:** `SIF-potential (Propose UPGRADE to SIF-potential if high energy/exposure confirmed)`
   - **Reason for Review:** Rule tagged `Non-SIF-potential`, while OIICS `nature_title` reports `Intracranial injuries, unspecified` (`Fall on same level, unspecified`, `Hospitalized`). Confirm whether same-level fall to concrete constitutes Non-SIF or head-impact SIF.

### C. `P2_HIGH_IOGP_KEYWORD_CONTRADICTION` (`215` rows — IOGP Keyword Traps)
6. **ID `2015010608` (`UPA: 934619`)**
   - **Original Narrative:** *"An employee was checking the lights on the trailer or truck, which had just been repaired. He climbed up onto the trailer to check the lights and slipped due to the morning dew on the trailer. He landed the wrong way and broke his left tibia."*
   - **Labels & Predictions:** Rule=`Driving` | Prod IOGP=`Safe Mechanical Lifting (p=0.132)` | Cand IOGP=`Driving (p=0.863)`
   - **Proposed Hypothesis:** `Other/No Life-Saving Rule (Propose RELABEL from Driving)`
   - **Reason for Review:** Word `"trailer"`/`"truck"` triggered `Driving`, while OIICS=`Fall on same level due to slipping` / Source=`Trailers` shows a slip on a parked trailer (`Working at Height` or `Other/No LSR`, not driving).
7. **ID `2015010960` (`UPA: 935367`)**
   - **Original Narrative:** *"An employee was at a Travel Centers of America truck stop. The employee was walking in the parking lot and slipped on the ice. The employee fell and hit their head causing a skull fracture. The employee was admitted to and hospitalized at OSU Medical Center."*
   - **Labels & Predictions:** Rule=`Driving` | Prod IOGP=`Safe Mechanical Lifting (p=0.132)` | Cand IOGP=`Driving (p=0.527)`
   - **Proposed Hypothesis:** `Other/No Life-Saving Rule (Propose RELABEL from Driving)`
   - **Reason for Review:** Word `"truck stop"` triggered `Driving`; OIICS=`Fall on same level due to slipping` / Source=`Parking lot, unspecified` confirms pedestrian ice slip, not Driving.

### D. `P2_MEDIUM_IOGP_MULTI_RULE_CONFLICT` (`200` rows sampled from `3,562`) & `P2_MEDIUM_IOGP_OIICS_UNCONFIRMED` (`245` rows sampled from `1,521`)
8. **ID `2015021048` (`UPA: 941768`) — Multi-Rule Overlap**
   - **Original Narrative:** *"A worker was exposed to a struck-by hazard during the unloading of PVC pipes. A forklift unloading pipes on one side of the truck accidentally caught pipes on the other side, causing them to tip and fall on a worker standing on the opposite side of the truck..."*
   - **Labels & Predictions:** Rule=`MULTI: Driving + Line of Fire` | Prod IOGP=`Safe Mechanical Lifting (p=0.139)` | Cand IOGP=`Driving (p=0.994)`
   - **Proposed Hypothesis:** `MULTI_LABEL or Primary Rule among [Driving + Line of Fire] (Human Priority Needed)`
   - **Reason for Review:** Excluded from single-label Phase 2 training because deterministic mapper triggered both `Driving` and `Line of Fire` (OIICS: `Struck by object falling from vehicle or machinery...`).
9. **ID `2015010538` (`UPA: 933093`) — Scope Mismatch in Safe Mechanical Lifting**
   - **Original Narrative:** *"Two employees were installing a murphy bed when the lifting mechanism snapped. One employee suffered a severe laceration to a thumb and was hospitalized for two days to reattach the finger."*
   - **Labels & Predictions:** Rule=`Safe Mechanical Lifting` | Prod IOGP=`Line of Fire (p=0.744)` | Cand IOGP=`Safe Mechanical Lifting (p=0.768)`
   - **Proposed Hypothesis:** `Line of Fire or Other/No Life-Saving Rule (Check Lifting Scope)`
   - **Reason for Review:** Keyword `"lifting mechanism"` matched `Safe Mechanical Lifting` despite OIICS `Compressed or pinched by shifting objects` / `Fasteners, n.e.c.` (not crane/hoist lifting).

### E. `P3_MEDIUM_SIF_UNCERTAIN` (`603` rows sampled from `63,226`)
10. **ID `2015010862` (`UPA: 935128`)**
    - **Original Narrative:** *"Employee was operating a drill tap machine. As he was making an adjustment for a new job on the tooling, his hand contacted the rotating spindle shaft. His glove got caught on the shaft, and his hand was entangled. This resulted in amputation to the first knuckle of his left-hand middle finger."*
    - **Labels & Predictions:** Rule=`UNCERTAIN` (`machinery_or_pinch_needs_energy_barrier_review`) | Prod=`Non-SIF-potential (p=0.118)` | Phase 2 Cand=`SIF-potential (p=0.654)` | Rebalanced Cand=`SIF-potential (p=0.756)`
    - **Proposed Hypothesis:** `SIF-potential (Propose CANDIDATE SIF — Pending Human Verification)`
    - **Reason for Review:** OIICS `Caught in running equipment or machinery during regular operation` / `Amputation`; verify barrier/lockout gap to confirm SIF vs localized pinch.
11. **ID `2015010737` (`UPA: 934536`)**
    - **Original Narrative:** *"Employee walking on the top of a form tripped and fell resulting in a broken left forearm."*
    - **Labels & Predictions:** Rule=`UNCERTAIN` (`fall_elevation_or_barrier_ambiguous`) | Prod=`Non-SIF-potential (p=0.066)` | Phase 2 Cand=`Non-SIF-potential (p=0.040)` | Rebalanced Cand=`Non-SIF-potential (p=0.008)`
    - **Proposed Hypothesis:** `REQUIRES_HUMAN_DETERMINATION (SIF vs Non-SIF)`
    - **Reason for Review:** Narrative does not state height above ground (`"top of a form"`, OIICS=`Fall, slip, trip, unspecified`, `Hospitalized`).

---

## 4. Checksum Verification of Preserved Datasets & Production Models
- `ml/data/osha_real_industrial_safety.csv` (`sha256: 0636461d67eb918075a6909ec43079d0a8bdfd76a7b9bd314935bf191a145950`): **Unchanged (`integrity_verified = true`)**
- `training_data/benchmarks/osha_phase2_sif_iogp/osha_annotation_manifest.csv` (`sha256: 85eb1db526b6e69572305a9fa7b9db488258e0a66765757fe9be25a08880d927`): **Unchanged**
- `training_data/benchmarks/osha_phase3_validation/human_review_annotation_queue.csv` (`sha256: 56a54f0c86147d38a06df456c2ca78482a9bcdde0207eebc3f36223109f1ac95`): **Unchanged**
