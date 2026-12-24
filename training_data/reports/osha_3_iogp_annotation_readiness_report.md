# 3. IOGP Life-Saving Rule Annotation Readiness Report (107,615 OSHA Records)

## 3.1 Mapping Coverage via `life_saving_rules.py`
Rules are mapped **only** when narrative evidence triggers SafetyAI's `LSR_DEFINITIONS`. Unmatched records are kept separate rather than forced into `Other/No Life-Saving Rule`.

| IOGP Match Tier | Count | Share | Recommended Action |
| --- | ---: | ---: | --- |
| `SINGLE_RULE_MATCH` | 31,269 | 29.06% | High-readiness candidates for IOGP rule annotation |
| `MULTI_RULE_MATCH` (2+ rules matched) | 3,616 | 3.36% | Keep separate for primary-rule disambiguation or multi-label review |
| `UNMATCHED_OUTSIDE_OR_UNCERTAIN` | 72,730 | 67.58% | Separate pool: verify whether genuinely `Other/No Life-Saving Rule` (e.g., slips/ergonomics/knife cuts) vs missing detail |

## 3.2 Per-Rule Distribution (Across All Triggered Matches)
| SafetyAI `LSR_DEFINITIONS` Key | IOGP ML Model Class (`iogp_lsr_model.joblib`) | Total Matches | Explicit Violation Cues |
| --- | --- | ---: | ---: |
| `MOBILE_EQUIPMENT` | `Driving` | 15,719 | 226 |
| `WORK_AT_HEIGHT` | `Working at Height` | 10,861 | 163 |
| `SAFE_MECHANICAL_LIFTING` | `Safe Mechanical Lifting` | 5,494 | 158 |
| `LINE_OF_FIRE` | `Line of Fire` | 3,004 | 37 |
| `HOT_WORK` | `Hot Work` | 2,420 | 52 |
| `ENERGY_ISOLATION` | `Energy Isolation` | 443 | 18 |
| `BYPASS_SAFETY_CONTROLS` | `Bypassing Safety Controls` | 425 | 31 |
| `CONFINED_SPACE` | `Confined Space` | 263 | 7 |
| `WORK_AUTHORIZATION` | `Work Authorisation` | 4 | 0 |

## 3.3 Key Compatibility Note Between `life_saving_rules.py` and `iogp_lsr_model.joblib`
- **`CONFINED_SPACE` (`Confined Space`), `ENERGY_ISOLATION` (`Energy Isolation`), `WORK_AUTHORIZATION` (`Work Authorisation`)** have low natural counts in raw OSHA narratives because OSHA descriptions emphasize injury mechanism rather than permit/LOTO paperwork.
- **`BYPASS_SAFETY_CONTROLS` (`Bypassing Safety Controls`)** and **`HOT_WORK` (`Hot Work`)** match moderately, whereas **`WORK_AT_HEIGHT` (`Working at Height`)**, **`LINE_OF_FIRE` (`Line of Fire`)**, and **`MOBILE_EQUIPMENT` (`Driving`)** dominate.
- Multi-rule records (`3,616`) should **not** be randomly assigned to a single class; review or keep in a multi-label/ambiguous holdout.

## 3.4 Sample Records
### Single-Rule Match Samples
- **ID `2015010019` (UPA `929711`)** | Rule: `Driving & Mobile Equipment` — *"An employee's leg was pinned between a truck and the powered pallet jack being operated. The employee was hospitalized for treatment/surgery at Navicent Health."*
- **ID `2015010024` (UPA `930006`)** | Rule: `Line of Fire` — *"One employee was hospitalized after being struck by a tire when he was airing the tire up during his pre-drive inspection."*
- **ID `2015010026` (UPA `930320`)** | Rule: `Line of Fire` — *"An employee was struck by an excavator on 01/02/2015 and hospitalized for injuries to his leg, several broken bones in his foot, and a fracture in his left arm."*
- **ID `2015010038` (UPA `929899`)** | Rule: `Work at Height` — *"The employee was coming down a ladder after placing media in a nitrogen generator. Employee missed a rung, fell about 10 feet to the floor, and sustained a compound fracture to the right arm."*
- **ID `2015010041` (UPA `929982`)** | Rule: `Bypassing Safety Controls` — *"Employees use a draw machine to extrude wire. The employee bypassed the guard or disabled it to remove soap build-up on the wire coming from the die. The employee amputated the middle, ring, and pinky"*
### Multi-Rule Overlap Samples
- **ID `2015010018` (UPA `929823`)** | Rule: `Work at Height, Driving & Mobile Equipment` — *"A truck driver fell approximately 4 feet while descending a tanker trailer ladder. The employee was kept overnight awaiting test results."*
- **ID `2015010063` (UPA `929770`)** | Rule: `Safe Mechanical Lifting, Driving & Mobile Equipment` — *"An employee was working on a vehicle being lifted off the ground. He stepped off the back and fell approximately 4 feet to the ground below. When the employee hit the ground, he fractured his wrist an"*
- **ID `2015010073` (UPA `930324`)** | Rule: `Work at Height, Hot Work & Fire Prevention` — *"A fire suppression system inadvertently went off, causing a white cloud. Employees working on a scaffold, 24 feet above the ground, scrambled to avoid the cloud. While descending a ladder, an employee"*
- **ID `2015010104` (UPA `930141`)** | Rule: `Safe Mechanical Lifting, Hot Work & Fire Prevention` — *"Employee 1 and employee 2 were operating a welding robot in the fabrication department. Employee 1 was loading a fin bank into the welding cell and was walking backwards into the welding cell while op"*
- **ID `2015010137` (UPA `930569`)** | Rule: `Line of Fire, Driving & Mobile Equipment` — *"Employee was walking in the warehouse and was struck by a forklift that was carrying insulation. The employee's head hit the ground, and the employee was hospitalized."*
### Unmatched / Outside-IOGP Samples
- **ID `2015010015` (UPA `931176`)** | Event: `Injured by physical contact with person while restraining, subduing-unintentional` — *"Three correctional facility guards were escorting a restrained federal prison inmate when he became disruptive, requiring the use of force. Two guards and the inmate fell onto the Lieutenant's right l"*
- **ID `2015010016` (UPA `930267`)** | Event: `Ignition of vapors, gases, or liquids` — *"Employee in the Machine Shop received second degree burns to the back of his legs after the torch he was using exploded."*
- **ID `2015010020` (UPA `929642`)** | Event: `Caught in running equipment or machinery during maintenance, cleaning` — *"An employee working on the Line 6 Auto-Beller reached into the machine to unjam two pipes and got his hand crushed, fracturing three left-hand fingers."*
- **ID `2015010021` (UPA `929709`)** | Event: `Fall on same level due to slipping` — *"An employee was hospitalized after slipping and falling while working as a member of the night freight crew, resulting in an injury to his right elbow."*
- **ID `2015010022` (UPA `932133`)** | Event: `Caught in running equipment or machinery during regular operation` — *"Employee working the flipping machine at the casting line had fingertip amputated after it was crushed by a jammed block."*
