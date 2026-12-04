# Phase 2 Evaluation Report: Arabic Multimodal News Agent

- **Model**: `groq/openai/gpt-oss-20b` (`mode: multi`, `temperature: 0`)
- **Text Classifier**: SANAD TF-IDF + Calibrated LinearSVC (`server/models/tfidf_svc.joblib`)
- **Vision Models**: `clip-ViT-B-32`, `sentence-transformers/clip-ViT-B-32-multilingual-v1`, `Salesforce/blip-image-captioning-base`
- **Coherence Thresholds**: Provisional (`high: 0.27`, `low: 0.18`, `min_text_confidence: 0.5`, `min_image_confidence: 0.4`, unchanged)

---

## 1. Executive Summary

| Evaluation Track | Dataset | Sample Size | Key Measured Result |
|---|---|---:|---|
| **External Text Classification** (`classify_text` via MCP) | AMINA (`test`, mapped) | 2,063 (`1` tool error) | **Accuracy = 0.6554**, **Macro-F1 = 0.5553** (vs. 0.989 on SANAD) |
| **Agentic E2E** (`--mode multi`, Groq `openai/gpt-oss-20b`) | MUNIChus (`test`) | 20 (`12` orig + `8` mismatch) | **JSON valid = 100%** (20/20), **Error rate = 25%** (5/20 `RateLimitError` at synthesis; fallback succeeded) |
| **Agentic E2E** (`--mode multi`, Groq `openai/gpt-oss-20b`) | AMINA (`test`, 8 sources) | 16 (`2`/newspaper) | **JSON valid = 50%** (8/16), **Error rate = 50%** (8/16 `RateLimitError` during `text_agent`) |
| **Contradiction Detection** (constructed mismatches) | MUNIChus (`test`) | 5 error-free (`8` total) | **Recall = 0.80** (4/5 `coherence_faible`; 1/5 `generic` image -> `indeterminee`) |

---

## 2. Text Classification Results (Separate by Dataset)

### A. AMINA External Generalization (`n = 2,063` valid, `1` tool error out of `2,064`)
- **Overall**: Accuracy = `0.6554`, Macro Precision = `0.6342`, Macro Recall = `0.5449`, **Macro F1 = `0.5553`** (6 classes present; `religion` had `0` rows in the AMINA `test` sample).
- **Per-class breakdown** (`reports/phase2_evaluation/classification_metrics.csv`):

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `sport` | 0.9387 | 0.9673 | **0.9528** | 459 |
| `culture` | 0.9046 | 0.6646 | **0.7663** | 328 |
| `medicine` | 0.7225 | 0.4935 | 0.5864 | 306 |
| `politics` | 0.4213 | 0.8593 | 0.5654 | 327 |
| `finance` | 0.9553 | 0.3808 | 0.5446 | 449 |
| `technology` | 0.4971 | 0.4485 | 0.4715 | 194 |
| `religion` | 0.0000 | 0.0000 | 0.0000 | 0 |

- **Per-newspaper breakdown** (`AMINA` sources):
  - `Youm7`: **Macro-F1 = 0.6447**, Acc = 0.7215 (`n=316`)
  - `Elspahe`: Macro-F1 = 0.5138, **Acc = 0.8353** (`n=334`)
  - `ElRai`: Macro-F1 = 0.5115, Acc = 0.7234 (`n=141`)
  - `RT`: Macro-F1 = 0.4667, Acc = 0.5265 (`n=264`)
  - `Hespress`: Macro-F1 = 0.4568, Acc = 0.8048 (`n=210`)
  - `CNN`: Macro-F1 = 0.4421, Acc = 0.5033 (`n=306`)
  - `BBC`: Macro-F1 = 0.4370, Acc = 0.5225 (`n=356`)
  - `ElSharq`: Macro-F1 = 0.3764, Acc = 0.6985 (`n=136`)
- **Confusion matrix**: saved at `reports/phase2_evaluation/confusion_matrix.png`.
- **Key finding**: `politics` acts as a high-recall sink (`R=0.8593`, `P=0.4213`), absorbing many `finance` (`R=0.3808`), `medicine` (`R=0.4935`), and `technology` (`R=0.4485`) articles from external newspapers (especially BBC/CNN/RT/ElSharq). Only `sport` (`F1=0.9528`) and `culture` (`F1=0.7663`) generalize strongly out-of-domain.

### B. MUNIChus (`n = 12` original `test` articles with Claude AI labels — NOT verified ground truth)
- Agreement with Claude's unverified pilot labels: **Accuracy = 0.50**, Macro-F1 = 0.3524 (`n=12`). Because Claude labels are AI-generated and not human-verified, this measures inter-model disagreement rather than true accuracy.

---

## 3. Image Analysis & Text-Image Coherence

- **Invalid/unusable images**: `0 / 20` on MUNIChus (`100%` readable JPEGs); `16 / 16` AMINA articles had no local images (`has_image=false`, all `8` error-free AMINA runs returned `coherence.statut = "indeterminee"` as required).
- **Constructed cross-category mismatches (MUNIChus, `n = 5` error-free, `8` total)**:
  - **Contradiction recall = 0.80 (4/5)** (`coherence_faible`).
  - **1 False Negative (`MUNI_CONS_017_AR00654`)**: `politics` text paired with a `culture` image that CLIP classified as `generic` (`confiance = 0.6187`), triggering `regle = "image_generique"` -> `indeterminee`. By design, generic images (portraits/logos) are never flagged as contradictions.
  - Note: Even on the 3 constructed mismatch runs where Groq hit `RateLimitError` during final synthesis, `check_coherence` had already executed and flagged all 3 as `coherence_faible`.
- **Original MUNIChus pairs (`n = 12`, coherence labels unverified — requires manual review)**:
  - `0 / 12` classified as `coherence_elevee`, `1 / 12` as `coherence_faible` (`MUNI_ORIG_005_AR01816`), and `11 / 12` as `indeterminee`.
  - **Critical finding**: Six compatible pairs (`politics/politics`, `sport/sport`, `religion/religion`, `technology/technology`) scored `similarite_clip` between **`0.2066` and `0.2456`**, falling into the `indeterminee` band (`[0.18, 0.27)`) solely because the provisional `high` threshold (`0.27`) is too high for `clip-ViT-B-32-multilingual-v1` on Arabic news titles/summaries.
- **Manual review**: `reports/phase2_evaluation/manual_review_sample.csv` exports all `20` MUNIChus runs with BLIP captions, CLIP scores, and syntheses for human verification of caption quality, synthesis faithfulness, and ground-truth coherence.

---

## 4. Agentic System & Performance Metrics

| Dataset | `n` | JSON Valid Rate | Failure Rate (`RateLimitError`) | Orchestrator Completion Rate | LLM Synthesis Rate | Mean LLM Calls | Mean Latency (ms) | Median Latency (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MUNIChus** | 20 | **1.0000** | 0.2500 | 0.3500 | 0.9000 | 9.75 | 33,870.1 | 19,932.2 | 10,883.8 | 97,484.8 |
| **AMINA** | 16 | 0.5000 | 0.5000 | **0.0000** | 0.5000 | 2.56 | 66,943.5 | 68,718.2 | 4,666.9 | 128,411.2 |

- **Unavailable information handling**: `100%` of error-free runs properly reported `entites: null` (with NER alert) and `analyse_image: null` on AMINA text-only articles without hallucinating image details.
- **Orchestrator resilience**: On `MUNIChus`, even when `RateLimitError` occurred during `write_synthesis` (5/20 runs), the system fell back to deterministic synthesis and preserved `schema_valide = true` (`100%` JSON validity). On `AMINA`, `RateLimitError` struck during `text_agent` (before `fuse_results`), causing `50%` run failures.

---

## 5. Representative Failure Examples (`reports/phase2_evaluation/failure_examples.json`)
1. **Groq 8,000 TPM Rate-Limit Failure (`AMINA_RT_0003168`, `MUNI_ORIG_007_AR00570`)**: Groq `on_demand` tier enforces `8,000` tokens/minute (`Used 6564, Requested 2506`). `multi` mode's ~7–12 LLM calls per article exhaust this budget rapidly.
2. **Provisional Threshold Miss (`MUNI_ORIG_002_AR00774`, `MUNI_ORIG_000_AR01528`)**: Both text and image clearly match (`sport/sport` at `0.9435` conf, `politics/politics` at `0.9036` conf), yet CLIP scores (`0.2316`, `0.2066`) fall below `high = 0.27` -> `indeterminee`.
3. **Generic Image Masking Mismatch (`MUNI_CONS_017_AR00654`)**: Deliberate mismatch classified as `generic` (`0.6187`) -> `indeterminee` (safe conservative behavior, reduces mismatch recall).
4. **Orchestrator Tool Fallback (`MUNIChus`, `35%` of runs)**: `openai/gpt-oss-20b` occasionally omitted `calculate_similarity` or `fuse_results` in `multi` mode; `ensure()` caught and executed them cleanly.

---

## 6. Conclusions & Recommendations

- **What works well**:
  - MCP client-server architecture, Pydantic schema validation (`100%` valid JSON on MUNIChus), `ensure()` fallback, unavailable-data handling, and mismatch detection (`100%` recall on non-generic constructed mismatches).
  - SANAD classifier generalizes well on `sport` (`F1=0.9528`) and `culture` (`F1=0.7663`) across external newspapers.
- **What requires threshold calibration (next approved task)**:
  - Lower/calibrate `thresholds.high` (and verify `thresholds.low`) in `server/config/coherence.yaml` using `eval/calibrate_thresholds.py` on manually reviewed `dev` pairs; `0.27` is empirically too strict for `clip-ViT-B-32-multilingual-v1` (compatible pairs cluster around `0.20–0.25`).
- **What requires workflow improvements**:
  - Catch `RateLimitError` inside `tool_loop` / `analyze_article` so an article degrades gracefully to `deterministic` mode instead of aborting when Groq's 8K TPM limit is reached, and reduce prompt/tool-result token size per turn.
- **Dataset roles confirmed**:
  - **MUNIChus** is well-suited as the primary multimodal benchmark once `manual_review_sample.csv` / `annotation_template.csv` is human-annotated.
  - **AMINA** is valuable as an external text-domain-shift benchmark (exposing `finance`/`politics`/`technology` cross-newspaper drift from `0.989` SANAD F1 down to `0.5553` macro-F1).
