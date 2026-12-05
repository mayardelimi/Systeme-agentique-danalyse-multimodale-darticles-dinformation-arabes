# Phase 3 Additional Validation Checks (Automated Evaluation)

## 1. Label Audit & Ground-Truth Distinction
- **`original_unverified` (35 DEV / 35 TEST)**: Assigned automatically by taking an article and its native MUNIChus image. **Not human-verified ground truth**: some original news photos are generic portraits, archive photos, or weakly related illustrations.
- **`constructed_mismatch` (35 DEV / 35 TEST)**: Assigned automatically by pairing an article whose SANAD-predicted category is $c_1$ (high confidence) with a real image from an article whose SANAD-predicted category is $c_2$ where $(c_1, c_2)$ is `incompatible` in `server/config/coherence.yaml`. These represent **known structural category mismatches**, not human-annotated semantic contradictions.
- **Implication**: Metrics on `original_unverified` measure agreement with *unverified native pairing*, not verified semantic coherence.

## 2. Split Independence & Leakage Audit
- Cross-split `article_id` overlap: **0**
- Cross-split `image_path` overlap: **0**
- Cross-split `image_sha256` overlap: **0**
- Cross-split `content_hash` overlap: **0**
- Intra-split reuse (same article/image used in both an original pair and a mismatch pair *within* the same split): DEV articles=12, images=9; TEST articles=11, images=9.

## 3. Error Analysis: Provisional (0.18/0.27) vs. 0.22/0.22
- `candidate_0.22_0.22` | `dev` | `FN_contradiction` | rule=`confiance_faible`: **6**
- `candidate_0.22_0.22` | `dev` | `FN_contradiction` | rule=`image_generique`: **5**
- `candidate_0.22_0.22` | `dev` | `FN_contradiction` | rule=`intermediaire`: **1**
- `candidate_0.22_0.22` | `dev` | `FN_contradiction` | rule=`table_compatible_et_clip_haut`: **1**
- `candidate_0.22_0.22` | `dev` | `FP_contradiction` | rule=`table_incompatible_ou_clip_bas`: **14**
- `candidate_0.22_0.22` | `test` | `FN_contradiction` | rule=`confiance_faible`: **3**
- `candidate_0.22_0.22` | `test` | `FN_contradiction` | rule=`image_generique`: **4**
- `candidate_0.22_0.22` | `test` | `FN_contradiction` | rule=`intermediaire`: **1**
- `candidate_0.22_0.22` | `test` | `FN_contradiction` | rule=`table_compatible_et_clip_haut`: **3**
- `candidate_0.22_0.22` | `test` | `FP_contradiction` | rule=`table_incompatible_ou_clip_bas`: **14**
- `provisional_0.18_0.27` | `dev` | `FN_contradiction` | rule=`confiance_faible`: **6**
- `provisional_0.18_0.27` | `dev` | `FN_contradiction` | rule=`image_generique`: **5**
- `provisional_0.18_0.27` | `dev` | `FN_contradiction` | rule=`intermediaire`: **4**
- `provisional_0.18_0.27` | `dev` | `FP_contradiction` | rule=`table_incompatible_ou_clip_bas`: **13**
- `provisional_0.18_0.27` | `test` | `FN_contradiction` | rule=`confiance_faible`: **3**
- `provisional_0.18_0.27` | `test` | `FN_contradiction` | rule=`image_generique`: **4**
- `provisional_0.18_0.27` | `test` | `FN_contradiction` | rule=`intermediaire`: **6**
- `provisional_0.18_0.27` | `test` | `FP_contradiction` | rule=`table_incompatible_ou_clip_bas`: **10**

## 4. Bootstrap Robustness (1,000 resamples) & Disjoint Subset Check
| Split | Config | Contra F1 (95% CI) | Coh F1 (95% CI) | Indet Mean |
|---|---|---:|---:|---:|
| dev | provisional_0.18_0.27 | 0.5855 [0.4478, 0.7164] | 0.0559 [0.0, 0.1579] | 0.5126 |
| dev | band_0.20_0.24 | 0.588 [0.4544, 0.7165] | 0.2874 [0.1081, 0.4452] | 0.4413 |
| dev | band_0.20_0.25 | 0.582 [0.4444, 0.7042] | 0.2003 [0.0556, 0.3721] | 0.4782 |
| dev | zero_band_0.22_0.22 | 0.6171 [0.4928, 0.7368] | 0.3256 [0.15, 0.5002] | 0.3708 |
| test | provisional_0.18_0.27 | 0.6552 [0.5217, 0.7714] | 0.0 [0.0, 0.0] | 0.5412 |
| test | band_0.20_0.24 | 0.6781 [0.5423, 0.7941] | 0.3254 [0.1537, 0.5106] | 0.4114 |
| test | band_0.20_0.25 | 0.6754 [0.5455, 0.7826] | 0.3177 [0.1453, 0.5003] | 0.4166 |
| test | zero_band_0.22_0.22 | 0.6572 [0.5428, 0.7714] | 0.3775 [0.1951, 0.549] | 0.2855 |
| test_subset_politics_finance_culture | provisional_0.18_0.27 | 0.5714 | 0.0 | 0.5667 |
| test_subset_politics_finance_culture | band_0.20_0.24 | 0.6207 | 0.4211 | 0.4 |
| test_subset_politics_finance_culture | band_0.20_0.25 | 0.6207 | 0.4211 | 0.4 |
| test_subset_politics_finance_culture | zero_band_0.22_0.22 | 0.6667 | 0.4 | 0.3333 |
| test_subset_sports_med_tech_rel | provisional_0.18_0.27 | 0.7179 | 0.0 | 0.525 |
| test_subset_sports_med_tech_rel | band_0.20_0.24 | 0.7179 | 0.25 | 0.425 |
| test_subset_sports_med_tech_rel | band_0.20_0.25 | 0.7179 | 0.25 | 0.425 |
| test_subset_sports_med_tech_rel | zero_band_0.22_0.22 | 0.6512 | 0.3704 | 0.25 |

## 5. Alternative Thresholds (Preserving Uncertainty Band vs. Zero-Band)
| Config | Band | Split | Contra P | Contra R | Contra F1 | Coh P | Coh R | Coh F1 | Indet Rate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| provisional_0.18_0.27 | 0.09 | dev | 0.6061 | 0.5714 | 0.5882 | 1.0 | 0.0286 | 0.0556 | 0.5143 |
| provisional_0.18_0.27 | 0.09 | test | 0.6875 | 0.6286 | 0.6567 | 0.0 | 0.0 | 0.0 | 0.5429 |
| band_0.18_0.24 | 0.06 | dev | 0.6061 | 0.5714 | 0.5882 | 1.0 | 0.1714 | 0.2927 | 0.4429 |
| band_0.18_0.24 | 0.06 | test | 0.6875 | 0.6286 | 0.6567 | 0.875 | 0.2 | 0.3256 | 0.4286 |
| band_0.19_0.23 | 0.04 | dev | 0.6061 | 0.5714 | 0.5882 | 1.0 | 0.2 | 0.3333 | 0.4286 |
| band_0.19_0.23 | 0.04 | test | 0.697 | 0.6571 | 0.6765 | 0.7273 | 0.2286 | 0.3478 | 0.3714 |
| band_0.20_0.23 | 0.03 | dev | 0.6061 | 0.5714 | 0.5882 | 1.0 | 0.2 | 0.3333 | 0.4286 |
| band_0.20_0.23 | 0.03 | test | 0.697 | 0.6571 | 0.6765 | 0.7273 | 0.2286 | 0.3478 | 0.3714 |
| band_0.20_0.24 | 0.04 | dev | 0.6061 | 0.5714 | 0.5882 | 1.0 | 0.1714 | 0.2927 | 0.4429 |
| band_0.20_0.24 | 0.04 | test | 0.697 | 0.6571 | 0.6765 | 0.875 | 0.2 | 0.3256 | 0.4143 |
| band_0.20_0.25 | 0.05 | dev | 0.6061 | 0.5714 | 0.5882 | 1.0 | 0.1143 | 0.2051 | 0.4714 |
| band_0.20_0.25 | 0.05 | test | 0.697 | 0.6571 | 0.6765 | 0.875 | 0.2 | 0.3256 | 0.4143 |
| band_0.21_0.24 | 0.03 | dev | 0.6176 | 0.6 | 0.6087 | 1.0 | 0.1714 | 0.2927 | 0.4286 |
| band_0.21_0.24 | 0.03 | test | 0.6857 | 0.6857 | 0.6857 | 0.875 | 0.2 | 0.3256 | 0.3857 |
| zero_band_0.20_0.20 | 0.0 | dev | 0.6061 | 0.5714 | 0.5882 | 0.875 | 0.2 | 0.3256 | 0.4143 |
| zero_band_0.20_0.20 | 0.0 | test | 0.697 | 0.6571 | 0.6765 | 0.8 | 0.3429 | 0.48 | 0.3143 |
| zero_band_0.22_0.22 | 0.0 | dev | 0.6111 | 0.6286 | 0.6197 | 0.875 | 0.2 | 0.3256 | 0.3714 |
| zero_band_0.22_0.22 | 0.0 | test | 0.6316 | 0.6857 | 0.6575 | 0.75 | 0.2571 | 0.383 | 0.2857 |