# OSHA Phase 2 & 3: Isolated SIF & IOGP Candidate Training Report

> **Status:** Isolated Candidate Training Complete — **ALL PRODUCTION MODELS UNTOUCHED & NOT DEPLOYED**
> **Artifact Directory:** `training_data/benchmarks/osha_phase2_sif_iogp/`

## 1. Data Usage Summary (From 107,615 Cleaned OSHA Records)
- **SIF Candidate Pool (`42,546` eligible OSHA rows):** Train=`29,787`, Val=`6,381`, Test=`6,378` (plus `18,089` existing combined train rows). Excluded `63,226` `UNCERTAIN_NEEDS_REVIEW` rows.
- **IOGP Candidate Pool (`43,441` eligible OSHA rows):** Train=`34,752`, Test=`8,689` (plus `7,754` existing synthetic train rows). Excluded `60,689` multi-rule/uncertain rows.
- **Risk Scoring & Weak Signal Models:** `0` OSHA rows trained (no fabricated `risk_score`, `barrier_failure`, or synthetic group pairs).

## 2. SIF Classifier Comparison (Production vs. Isolated Candidate)
| Model | Eval Split | Samples | Accuracy | Macro F1 | SIF Prec | SIF Recall | SIF F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Production SIF** (`models/sif_classifier/`) | Held-Out Real OSHA | 6,378 | 0.3525 | 0.2608 | 1.0000 | 0.0002 | 0.0005 | 0.6784 |
| **Isolated SIF Candidate** (`C=4.0`) | Held-Out Real OSHA | 6,378 | **0.9770** | **0.9749** | **0.9894** | **0.9748** | **0.9821** | **0.9968** |
| **Production SIF** (`models/sif_classifier/`) | Existing Combined Test | 3,876 | 0.8736 | 0.8722 | 0.9080 | 0.8641 | 0.8855 | 0.9483 |
| **Isolated SIF Candidate** (`C=4.0`) | Existing Combined Test | 3,876 | **0.8439** | **0.8417** | **0.8700** | **0.8513** | **0.8606** | **0.9248** |

## 3. IOGP Life-Saving Rule Comparison (Production vs. Isolated Candidate)
| Model | Eval Split | Samples | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| **Production IOGP** (`ml/models/iogp_lsr_model.joblib`) | Held-Out Real OSHA | 8,689 | 0.3571 | 0.2269 | 0.3463 |
| **Isolated IOGP Candidate** | Held-Out Real OSHA | 8,689 | **0.9840** | **0.8539** | **0.9841** |
| **Production IOGP** (`ml/models/iogp_lsr_model.joblib`) | Existing Synthetic Test | 1,688 | 1.0000 | 1.0000 | 1.0000 |
| **Isolated IOGP Candidate** | Existing Synthetic Test | 1,688 | **1.0000** | **1.0000** | **1.0000** |

### Per-Class F1 on Held-Out Real OSHA IOGP Test (`N = 8,689`)
| IOGP Class | Support | Prod F1 | Candidate Prec | Candidate Rec | **Candidate F1** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Bypassing Safety Controls` | 52 | 0.0182 | 0.9767 | 0.8077 | **0.8842** |
| `Confined Space` | 30 | 0.1833 | 1.0000 | 0.8667 | **0.9286** |
| `Driving` | 2,498 | 0.3365 | 0.9980 | 0.9872 | **0.9926** |
| `Energy Isolation` | 77 | 0.2731 | 0.8784 | 0.8442 | **0.8609** |
| `Hot Work` | 375 | 0.2167 | 0.9839 | 0.9760 | **0.9799** |
| `Line of Fire` | 316 | 0.0568 | 0.9056 | 0.9715 | **0.9374** |
| `Other/No Life-Saving Rule` | 2,626 | 0.0443 | 0.9760 | 0.9893 | **0.9826** |
| `Safe Mechanical Lifting` | 793 | 0.2360 | 0.9773 | 0.9786 | **0.9779** |
| `Work Authorisation` | 0 | 0.0000 | 0.0000 | 0.0000 | **0.0000** |
| `Working at Height` | 1,922 | 0.9043 | 0.9984 | 0.9906 | **0.9945** |
