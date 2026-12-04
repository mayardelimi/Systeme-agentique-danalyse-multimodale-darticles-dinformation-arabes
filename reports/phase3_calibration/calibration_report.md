# Phase 3 Calibration & Validation Report

## 1. Ground-Truth & Data Integrity Disclosure
- `data/image_pairs.csv`, `reports/dataset_audit/annotation_template.csv`, and `reports/phase2_evaluation/manual_review_sample.csv` currently contain **0 human-verified coherence labels**.
- Therefore, calibration used **70 disjoint MUNIChus `dev` pairs** (`35` `original_unverified` + `35` `constructed_mismatch`) and validated on **70 disjoint MUNIChus `test` pairs** (`0` article or image SHA-256 overlap).
- Production `server/config/coherence.yaml` was **NOT modified**.

## 2. Similarity Distributions & Generic/Uncertain Cases (DEV)
- **Original unverified** (non-generic, `n=28`): mean=0.2497, median=0.2486, min=0.2121, max=0.2922
- **Constructed mismatch** (non-generic, `n=30`): mean=0.2090, median=0.2076, min=0.1763, max=0.2534
- **Generic images** (`n=12` in DEV, `n=10` in TEST): always routed to `indeterminee` (`image_generique`).

## 3. Threshold Comparison (Provisional vs. Proposed)
| Config | Split | Low | High | Contra P | Contra R | Contra F1 | Coh P | Coh R | Coh F1 | Indet Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| provisional | dev | 0.18 | 0.27 | 0.6061 | 0.5714 | 0.5882 | 1.0 | 0.0286 | 0.0556 | 0.5143 |
| provisional | test | 0.18 | 0.27 | 0.6875 | 0.6286 | 0.6567 | 0.0 | 0.0 | 0.0 | 0.5429 |
| recommended_calibrated | dev | 0.22 | 0.22 | 0.6111 | 0.6286 | 0.6197 | 0.875 | 0.2 | 0.3256 | 0.3714 |
| recommended_calibrated | test | 0.22 | 0.22 | 0.6316 | 0.6857 | 0.6575 | 0.75 | 0.2571 | 0.383 | 0.2857 |

## 4. Per-Category Performance on Reserved TEST (Proposed Thresholds)
| Text Category | n | Contra P | Contra R | Contra F1 | Coh P | Coh R | Indet Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| culture | 9 | 0.8 | 0.8 | 0.8 | 0.0 | 0.0 | 0.4444 |
| finance | 11 | 0.4 | 0.4 | 0.4 | 1.0 | 0.1667 | 0.4545 |
| medical | 10 | 0.625 | 1.0 | 0.7692 | 1.0 | 0.4 | 0.0 |
| politics | 10 | 0.8 | 0.8 | 0.8 | 0.75 | 0.6 | 0.1 |
| religion | 10 | 0.6 | 0.6 | 0.6 | 0.0 | 0.0 | 0.4 |
| sports | 10 | 0.5 | 0.4 | 0.4444 | 0.75 | 0.6 | 0.2 |
| tech | 10 | 0.6667 | 0.8 | 0.7273 | 0.0 | 0.0 | 0.4 |

## 5. False Positives & False Negatives (TEST, Proposed Thresholds)
- **False Positives (original_unverified -> coherence_faible)**: 14 examples
  - `TEST_002_AR01417`: txt=`medical`, vis=`politics` (0.7218), sim=`0.2218`, rule=`table_incompatible_ou_clip_bas`
  - `TEST_005_AR00785`: txt=`sports`, vis=`politics` (0.6181), sim=`0.2486`, rule=`table_incompatible_ou_clip_bas`
  - `TEST_006_AR00649`: txt=`tech`, vis=`tech` (0.8173), sim=`0.2129`, rule=`table_incompatible_ou_clip_bas`
  - `TEST_008_AR02140`: txt=`finance`, vis=`religion` (0.6647), sim=`0.2555`, rule=`table_incompatible_ou_clip_bas`
  - `TEST_014_AR02008`: txt=`culture`, vis=`politics` (0.5424), sim=`0.1926`, rule=`table_incompatible_ou_clip_bas`
- **False Negatives (constructed_mismatch -> not coherence_faible)**: 11 examples
  - `TEST_037_AR02241`: txt=`politics`, vis=`politics` (0.5487), sim=`0.2364`, pred=`coherence_elevee`, rule=`table_compatible_et_clip_haut`
  - `TEST_040_AR01435`: txt=`tech`, vis=`generic` (0.4102), sim=`0.2135`, pred=`indeterminee`, rule=`image_generique`
  - `TEST_046_AR01148`: txt=`sports`, vis=`sports` (0.8865), sim=`0.2322`, pred=`coherence_elevee`, rule=`table_compatible_et_clip_haut`
  - `TEST_049_AR01012`: txt=`finance`, vis=`politics` (0.5424), sim=`0.2215`, pred=`indeterminee`, rule=`intermediaire`
  - `TEST_052_AR00727`: txt=`religion`, vis=`religion` (0.4372), sim=`0.2595`, pred=`coherence_elevee`, rule=`table_compatible_et_clip_haut`

## 6. Proposed `server/config/coherence.yaml` Update (Awaiting Approval)
```yaml
provisional: true   # keep true until human-verified labels replace original_unverified
thresholds:
  high: 0.22
  low: 0.22
```