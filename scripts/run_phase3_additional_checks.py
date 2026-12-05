"""Additional Phase 3 validation checks (automated evaluation only).

Does NOT overwrite existing reports/phase3_calibration/ files or modify server/config/coherence.yaml.
Saves new outputs:
  - reports/phase3_calibration/split_independence_check.json
  - reports/phase3_calibration/error_analysis_comparison.csv
  - reports/phase3_calibration/bootstrap_robustness.csv
  - reports/phase3_calibration/alternative_thresholds_summary.csv
  - reports/phase3_calibration/additional_checks_report.md
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

from scripts.run_phase3_calibration import eval_thresholds, write_csv  # noqa: E402
from tools import tools_coherence  # noqa: E402
from tools.common import load_config  # noqa: E402

AUDIT_DIR = ROOT / "reports" / "dataset_audit"
CAL_DIR = ROOT / "reports" / "phase3_calibration"


def load_pair_scores():
    rows = []
    with open(CAL_DIR / "pair_scores.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            r["text_confidence"] = float(r["text_confidence"])
            r["image_confidence"] = float(r["image_confidence"])
            r["similarity"] = float(r["similarity"])
            r["is_generic"] = r["is_generic"].strip().lower() == "true"
            rows.append(r)
    return rows


def check_split_independence(pair_rows: list[dict]) -> dict:
    splits = {}
    with open(AUDIT_DIR / "evaluation_splits.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "MUNIChus":
                splits[r["article_id"]] = r

    img_sha = {}
    with open(AUDIT_DIR / "image_validation.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            img_sha[r["image_path"]] = r["sha256"]

    dev = [r for r in pair_rows if r["split"] == "dev"]
    test = [r for r in pair_rows if r["split"] == "test"]

    dev_arts = {r["article_id"] for r in dev}
    test_arts = {r["article_id"] for r in test}
    dev_imgs = {r["image_path"] for r in dev}
    test_imgs = {r["image_path"] for r in test}
    dev_shas = {img_sha.get(p, "") for p in dev_imgs} - {""}
    test_shas = {img_sha.get(p, "") for p in test_imgs} - {""}
    dev_ch = {splits[a]["content_hash"] for a in dev_arts if a in splits}
    test_ch = {splits[a]["content_hash"] for a in test_arts if a in splits}

    # Check intra-split reuse (articles or images appearing in both original and mismatch)
    dev_art_reuse = sum(1 for _, c in Counter(r["article_id"] for r in dev).items() if c > 1)
    test_art_reuse = sum(1 for _, c in Counter(r["article_id"] for r in test).items() if c > 1)
    dev_img_reuse = sum(1 for _, c in Counter(r["image_path"] for r in dev).items() if c > 1)
    test_img_reuse = sum(1 for _, c in Counter(r["image_path"] for r in test).items() if c > 1)

    return {
        "dev_pairs": len(dev),
        "test_pairs": len(test),
        "dev_unique_articles": len(dev_arts),
        "test_unique_articles": len(test_arts),
        "dev_unique_images": len(dev_imgs),
        "test_unique_images": len(test_imgs),
        "cross_split_article_overlap": len(dev_arts & test_arts),
        "cross_split_image_path_overlap": len(dev_imgs & test_imgs),
        "cross_split_image_sha256_overlap": len(dev_shas & test_shas),
        "cross_split_content_hash_overlap": len(dev_ch & test_ch),
        "intra_dev_reused_articles": dev_art_reuse,
        "intra_test_reused_articles": test_art_reuse,
        "intra_dev_reused_images": dev_img_reuse,
        "intra_test_reused_images": test_img_reuse,
    }


def analyze_errors(pair_rows: list[dict], base_cfg: dict) -> list[dict]:
    out = []
    for cfg_name, lo, hi in [("provisional_0.18_0.27", 0.18, 0.27), ("candidate_0.22_0.22", 0.22, 0.22)]:
        cfg = json.loads(json.dumps(base_cfg))
        cfg["thresholds"]["low"], cfg["thresholds"]["high"] = lo, hi
        for r in pair_rows:
            d = tools_coherence.decide(
                r["text_category"], r["visual_category"], r["similarity"],
                r["text_confidence"], r["image_confidence"], True, cfg
            )
            err_type = ""
            if r["ref_label"] == "coherent" and d["statut"] == "coherence_faible":
                err_type = "FP_contradiction"
            elif r["ref_label"] == "incoherent" and d["statut"] != "coherence_faible":
                err_type = "FN_contradiction"
            if err_type:
                out.append({
                    "config": cfg_name,
                    "split": r["split"],
                    "error_type": err_type,
                    "pair_id": r["pair_id"],
                    "pair_type": r["pair_type"],
                    "text_category": r["text_category"],
                    "visual_category": r["visual_category"],
                    "image_confidence": r["image_confidence"],
                    "is_generic": r["is_generic"],
                    "compatibility": r["compatibility"],
                    "similarity": r["similarity"],
                    "pred_statut": d["statut"],
                    "regle": d["regle"],
                    "title": r["title"],
                })
    return out


def bootstrap_robustness(pair_rows: list[dict], base_cfg: dict, n_boot: int = 1000) -> list[dict]:
    rng = np.random.default_rng(42)
    configs = [
        ("provisional_0.18_0.27", 0.18, 0.27),
        ("band_0.20_0.24", 0.20, 0.24),
        ("band_0.20_0.25", 0.20, 0.25),
        ("zero_band_0.22_0.22", 0.22, 0.22),
    ]
    out = []
    for sp in ("dev", "test"):
        sub = [r for r in pair_rows if r["split"] == sp]
        orig = [r for r in sub if r["ref_label"] == "coherent"]
        mis = [r for r in sub if r["ref_label"] == "incoherent"]
        for name, lo, hi in configs:
            cf1s, coh_f1s, indets = [], [], []
            for _ in range(n_boot):
                sample = (
                    [orig[i] for i in rng.integers(0, len(orig), len(orig))]
                    + [mis[i] for i in rng.integers(0, len(mis), len(mis))]
                )
                m = eval_thresholds(sample, lo, hi, base_cfg)
                cf1s.append(m["contra_f1"])
                coh_f1s.append(m["coh_f1"])
                indets.append(m["indeterminee_rate"])
            out.append({
                "split": sp,
                "config": name,
                "low": lo,
                "high": hi,
                "contra_f1_mean": round(float(np.mean(cf1s)), 4),
                "contra_f1_ci95_low": round(float(np.percentile(cf1s, 2.5)), 4),
                "contra_f1_ci95_high": round(float(np.percentile(cf1s, 97.5)), 4),
                "coh_f1_mean": round(float(np.mean(coh_f1s)), 4),
                "coh_f1_ci95_low": round(float(np.percentile(coh_f1s, 2.5)), 4),
                "coh_f1_ci95_high": round(float(np.percentile(coh_f1s, 97.5)), 4),
                "indet_mean": round(float(np.mean(indets)), 4),
            })

    # Subset consistency (subset A vs subset B on test)
    test_rows = [r for r in pair_rows if r["split"] == "test"]
    sub_a = [r for r in test_rows if r["text_category"] in ("politics", "finance", "culture")]
    sub_b = [r for r in test_rows if r["text_category"] in ("sports", "medical", "tech", "religion")]
    for sub_name, sub_r in [("test_subset_politics_finance_culture", sub_a), ("test_subset_sports_med_tech_rel", sub_b)]:
        for name, lo, hi in configs:
            m = eval_thresholds(sub_r, lo, hi, base_cfg)
            out.append({
                "split": sub_name,
                "config": name,
                "low": lo,
                "high": hi,
                "contra_f1_mean": m["contra_f1"],
                "contra_f1_ci95_low": "",
                "contra_f1_ci95_high": "",
                "coh_f1_mean": m["coh_f1"],
                "coh_f1_ci95_low": "",
                "coh_f1_ci95_high": "",
                "indet_mean": m["indeterminee_rate"],
            })
    return out


def compare_alternatives(pair_rows: list[dict], base_cfg: dict) -> list[dict]:
    cands = [
        ("provisional_0.18_0.27", 0.18, 0.27),
        ("band_0.18_0.24", 0.18, 0.24),
        ("band_0.19_0.23", 0.19, 0.23),
        ("band_0.20_0.23", 0.20, 0.23),
        ("band_0.20_0.24", 0.20, 0.24),
        ("band_0.20_0.25", 0.20, 0.25),
        ("band_0.21_0.24", 0.21, 0.24),
        ("zero_band_0.20_0.20", 0.20, 0.20),
        ("zero_band_0.22_0.22", 0.22, 0.22),
    ]
    rows = []
    for name, lo, hi in cands:
        for sp in ("dev", "test"):
            sub = [r for r in pair_rows if r["split"] == sp]
            m = eval_thresholds(sub, lo, hi, base_cfg)
            m["config"] = name
            m["split"] = sp
            m["band_width"] = round(hi - lo, 2)
            rows.append(m)
    return rows


def main():
    pair_rows = load_pair_scores()
    base_cfg = load_config("coherence")

    split_chk = check_split_independence(pair_rows)
    (CAL_DIR / "split_independence_check.json").write_text(json.dumps(split_chk, indent=2), encoding="utf-8")

    err_rows = analyze_errors(pair_rows, base_cfg)
    write_csv(CAL_DIR / "error_analysis_comparison.csv", err_rows)

    boot_rows = bootstrap_robustness(pair_rows, base_cfg, n_boot=1000)
    write_csv(CAL_DIR / "bootstrap_robustness.csv", boot_rows)

    alt_rows = compare_alternatives(pair_rows, base_cfg)
    write_csv(CAL_DIR / "alternative_thresholds_summary.csv", alt_rows)

    # Summarize error counts for report
    err_counts = Counter((r["config"], r["split"], r["error_type"], r["regle"]) for r in err_rows)

    md = [
        "# Phase 3 Additional Validation Checks (Automated Evaluation)",
        "",
        "## 1. Label Audit & Ground-Truth Distinction",
        "- **`original_unverified` (35 DEV / 35 TEST)**: Assigned automatically by taking an article and its native MUNIChus image. **Not human-verified ground truth**: some original news photos are generic portraits, archive photos, or weakly related illustrations.",
        "- **`constructed_mismatch` (35 DEV / 35 TEST)**: Assigned automatically by pairing an article whose SANAD-predicted category is $c_1$ (high confidence) with a real image from an article whose SANAD-predicted category is $c_2$ where $(c_1, c_2)$ is `incompatible` in `server/config/coherence.yaml`. These represent **known structural category mismatches**, not human-annotated semantic contradictions.",
        "- **Implication**: Metrics on `original_unverified` measure agreement with *unverified native pairing*, not verified semantic coherence.",
        "",
        "## 2. Split Independence & Leakage Audit",
        f"- Cross-split `article_id` overlap: **{split_chk['cross_split_article_overlap']}**",
        f"- Cross-split `image_path` overlap: **{split_chk['cross_split_image_path_overlap']}**",
        f"- Cross-split `image_sha256` overlap: **{split_chk['cross_split_image_sha256_overlap']}**",
        f"- Cross-split `content_hash` overlap: **{split_chk['cross_split_content_hash_overlap']}**",
        f"- Intra-split reuse (same article/image used in both an original pair and a mismatch pair *within* the same split): DEV articles={split_chk['intra_dev_reused_articles']}, images={split_chk['intra_dev_reused_images']}; TEST articles={split_chk['intra_test_reused_articles']}, images={split_chk['intra_test_reused_images']}.",
        "",
        "## 3. Error Analysis: Provisional (0.18/0.27) vs. 0.22/0.22",
    ]
    for k, v in sorted(err_counts.items()):
        md.append(f"- `{k[0]}` | `{k[1]}` | `{k[2]}` | rule=`{k[3]}`: **{v}**")
    md += [
        "",
        "## 4. Bootstrap Robustness (1,000 resamples) & Disjoint Subset Check",
        "| Split | Config | Contra F1 (95% CI) | Coh F1 (95% CI) | Indet Mean |",
        "|---|---|---:|---:|---:|",
    ]
    for b in boot_rows:
        ci_c = f"{b['contra_f1_mean']} [{b['contra_f1_ci95_low']}, {b['contra_f1_ci95_high']}]" if b["contra_f1_ci95_low"] != "" else str(b["contra_f1_mean"])
        ci_h = f"{b['coh_f1_mean']} [{b['coh_f1_ci95_low']}, {b['coh_f1_ci95_high']}]" if b["coh_f1_ci95_low"] != "" else str(b["coh_f1_mean"])
        md.append(f"| {b['split']} | {b['config']} | {ci_c} | {ci_h} | {b['indet_mean']} |")
    md += [
        "",
        "## 5. Alternative Thresholds (Preserving Uncertainty Band vs. Zero-Band)",
        "| Config | Band | Split | Contra P | Contra R | Contra F1 | Coh P | Coh R | Coh F1 | Indet Rate |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in alt_rows:
        md.append(f"| {a['config']} | {a['band_width']} | {a['split']} | {a['contra_precision']} | {a['contra_recall']} | {a['contra_f1']} | {a['coh_precision']} | {a['coh_recall']} | {a['coh_f1']} | {a['indeterminee_rate']} |")
    (CAL_DIR / "additional_checks_report.md").write_text("\n".join(md), encoding="utf-8")
    print("Additional Phase 3 checks complete!")


if __name__ == "__main__":
    main()
