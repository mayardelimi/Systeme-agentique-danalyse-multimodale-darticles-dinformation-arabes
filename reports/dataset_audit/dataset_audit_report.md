# Dataset Audit Report: MUNIChus Arabic & AMINA

## 1. Executive Summary
- **MUNIChus Arabic**: `2289` unique articles (`1,831` train / `458` test) and `6118` article-image pairs (`6118` readable images, `0` invalid, `0` unresolved paths).
- **AMINA (`MohamedZayton/AMINA`)**: `1,927,240` total rows across 8 Arabic newspapers (`91,068` intra-source duplicate articles). **Zero local image files** are shipped in the Hugging Face repository; `Youm7` has numeric `Image_id`, `ElSharq` has relative `Image Url` paths, and `ElRai` has partial `image_path` strings.

## 2. MUNIChus Arabic Audit
- **Articles**: 2289 | **Missing titles**: 0 | **Missing content**: 0 | **Duplicate articles**: 0
- **Image instances**: 6118 | **Readable**: 6118 | **Invalid/corrupt**: 0 | **Unresolved paths**: 0
- **Duplicate images (SHA-256)**: 10 files share a hash with another file (`3` cross-split instances between train and test).
- **Missing captions (instances)**: 0
- **Image formats**: {'JPEG': 6118}
- **Word length**: min=5, median=795.0, mean=850.0, p90=1409.6, max=3509
- **Category labels**: Only 300 pilot articles have AI-generated labels (Claude; NOT verified ground truth): {'politics': 101, 'technology': 24, 'medicine': 42, 'sport': 73, 'culture': 20, 'finance': 39, 'religion': 1}. The remaining 1989 articles are unlabeled.

## 3. AMINA Audit (Per Newspaper)
| Source | Rows | Dup Articles | Missing Title | Missing Content | Missing Image | Missing Caption | Image Field Type | Median Words |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| BBC | 7,321 | 549 | 0 | 0 | 7,321 | 7,321 | none | 475.0 |
| CNN | 8,907 | 586 | 0 | 0 | 8,907 | 8,907 | none | 248.0 |
| RT | 12,833 | 32 | 0 | 0 | 12,833 | 12,833 | none | 170.0 |
| Youm7 | 365,351 | 24,079 | 0 | 0 | 0 | 3,178 | url:0, rel:0, id:365351 | 334.0 |
| Hespress | 154,071 | 12,110 | 0 | 0 | 154,071 | 154,071 | none | 264.0 |
| Elspahe | 30,152 | 27 | 0 | 0 | 30,152 | 30,152 | none | 128.0 |
| ElRai | 956,466 | 19,164 | 33 | 634 | 507,161 | 956,466 | url:449220, rel:14, id:71 | 237.0 |
| ElSharq | 392,139 | 34,521 | 0 | 0 | 0 | 282,620 | url:0, rel:392139, id:0 | 211.0 |

## 4. Multimodal Pair Quality & Limitations
- **MUNIChus**: Images are genuinely extracted alongside their articles and readable locally, but duplicate images exist (`SHA-256` collisions) and **coherence ground truth is not verified** (requires manual review via `annotation_template.csv`).
- **AMINA**: Cannot be used out-of-the-box for multimodal image-text evaluation because no image binaries are included and most image fields are either absent, numeric IDs (`Youm7`), or relative paths (`ElSharq` / `ElRai`) without base domains or guaranteed external availability. AMINA is well-suited for **external Arabic text classification generalization** across 8 newspapers.

## 5. Generated Deliverables
- `reports/dataset_audit/dataset_statistics.csv`
- `reports/dataset_audit/category_mapping.csv`
- `reports/dataset_audit/unified_munichus.csv`
- `reports/dataset_audit/unified_amina.csv`
- `reports/dataset_audit/evaluation_splits.csv`
- `reports/dataset_audit/image_validation.csv`
- `reports/dataset_audit/annotation_template.csv`
- `scripts/audit_and_prepare_datasets.py`