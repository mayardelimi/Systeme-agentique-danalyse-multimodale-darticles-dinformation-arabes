"""PHASE 3: Calibration and Validation of Text-Image Coherence Thresholds.

Uses real SANAD classifier, TextRank summary, CLIP visual classification, and
multilingual CLIP similarity on disjoint MUNIChus dev (n=70) and test (n=70) pairs.
Does NOT modify server/config/coherence.yaml (production thresholds stay untouched).

Usage:
    python scripts/run_phase3_calibration.py
"""
import csv
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

from eval.calibrate_thresholds import calibrate  # noqa: E402
from tools import tools_analysis, tools_coherence, tools_similarity, tools_text, vision  # noqa: E402
from tools.common import load_config  # noqa: E402

AUDIT_DIR = ROOT / "reports" / "dataset_audit"
OUT_DIR = ROOT / "reports" / "phase3_calibration"
MUNI_ZIP = ROOT.parent / "MUNIChus_Complete_Package.zip"
IMG_CACHE_DIR = ROOT.parent / "datasets" / "munichus_test_cache"

SEED = 42


def load_splits():
    with open(AUDIT_DIR / "evaluation_splits.csv", encoding="utf-8-sig", newline="") as f:
        return {(r["dataset"], r["article_id"]): r["eval_split"] for r in csv.DictReader(f)}


def ensure_images(rel_paths: set[str]) -> dict[str, str]:
    IMG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    resolved, missing = {}, set()
    for rel in rel_paths:
        if not rel:
            continue
        p = IMG_CACHE_DIR / rel
        if p.is_file():
            resolved[rel] = str(p.resolve())
        else:
            missing.add(rel)
    if missing:
        with zipfile.ZipFile(MUNI_ZIP) as outer:
            with outer.open("MUNIChus_Complete_Package/MUNIChus_Arabic_Cleaned_Full_Dataset.zip") as inner_f:
                with zipfile.ZipFile(inner_f) as iz:
                    names = set(iz.namelist())
                    for rel in missing:
                        zn = f"MUNIChus_Arabic_Cleaned/{rel}"
                        if zn in names:
                            dest = IMG_CACHE_DIR / rel
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(iz.read(zn))
                            resolved[rel] = str(dest.resolve())
    return resolved


def build_split_pairs(rows: list[dict], split_name: str, n_per_type: int = 35):
    """Build original (unverified) + constructed cross-category mismatch pairs within one split."""
    rng = random.Random(SEED + (1 if split_name == "test" else 0))
    pool = [r for r in rows if r["image_valid"] == "True"]
    # Classify text first so mismatches are genuinely cross-category (avoiding label leakage)
    by_pred_cat = defaultdict(list)
    for r in pool:
        res = tools_text.classify(r["content"])
        if "error" not in res and not res.get("low_confidence"):
            r["_pred_cat"] = res["category"]
            r["_pred_conf"] = res["confidence"]
            by_pred_cat[res["category"]].append(r)

    # Select balanced original pairs across available predicted categories
    cats = sorted(by_pred_cat.keys())
    for c in cats:
        rng.shuffle(by_pred_cat[c])

    originals = []
    idx = 0
    while len(originals) < n_per_type and any(idx < len(by_pred_cat[c]) for c in cats):
        for c in cats:
            if idx < len(by_pred_cat[c]) and len(originals) < n_per_type:
                r = by_pred_cat[c][idx]
                originals.append((r, r["image_path"], "original_unverified", "coherent"))
        idx += 1

    # Construct deliberate incompatible mismatches using coherence.yaml compatibility table
    coh_cfg = load_config("coherence")
    compat_tbl = coh_cfg.get("compatibility", {})
    mismatches = []
    used_pairs = set()
    attempt = 0
    while len(mismatches) < n_per_type and attempt < 500:
        attempt += 1
        c1 = cats[attempt % len(cats)]
        allowed_c2 = [
            c for c in cats
            if c not in compat_tbl.get(c1, {}).get("compatible", [])
            and c not in compat_tbl.get(c1, {}).get("partial", [])
        ]
        if not allowed_c2 or not by_pred_cat[c1]:
            continue
        c2 = rng.choice(allowed_c2)
        if not by_pred_cat[c2]:
            continue
        a = rng.choice(by_pred_cat[c1])
        b = rng.choice(by_pred_cat[c2])
        key = (a["article_id"], b["image_path"])
        if key in used_pairs:
            continue
        used_pairs.add(key)
        mismatches.append((a, b["image_path"], "constructed_mismatch", "incoherent"))

    return originals + mismatches


def score_pairs(pairs: list[tuple], split_name: str, sim_max_chars: int = 300) -> list[dict]:
    needed = {img for _, img, _, _ in pairs}
    img_map = ensure_images(needed)
    reg = {}
    class _M:
        def tool(self):
            return lambda fn: reg.setdefault(fn.__name__, fn)
    tools_analysis.register(_M())

    scored = []
    for i, (art, rel_img, pair_type, ref_label) in enumerate(pairs):
        local_img = img_map.get(rel_img)
        if not local_img:
            continue
        txt_cls = tools_text.classify(art["content"])
        if "error" in txt_cls:
            continue
        ana = reg["analyze_text"](text=art["content"])
        summ = ana.get("summary") if "error" not in ana else None
        sim_txt = ". ".join(p for p in (art.get("title"), summ) if p)[:sim_max_chars]
        sim_res = tools_similarity.calculate_similarity_impl(sim_txt, local_img)
        vis_res = vision.classify_visual(vision.load_image(local_img))
        compat = tools_coherence.compatibility(txt_cls["category"], vis_res["categorie_visuelle"], load_config("coherence"))
        scored.append({
            "pair_id": f"{split_name.upper()}_{i:03d}_{art['article_id']}",
            "split": split_name,
            "article_id": art["article_id"],
            "pair_type": pair_type,
            "ref_label": ref_label,  # 'incoherent' (known) or 'coherent' (original_unverified)
            "text_category": txt_cls["category"],
            "text_confidence": txt_cls["confidence"],
            "visual_category": vis_res["categorie_visuelle"],
            "image_confidence": vis_res["confiance"],
            "is_generic": vis_res["generique"],
            "compatibility": compat,
            "similarity": sim_res["similarite"],
            "image_path": rel_img,
            "title": (art.get("title") or "")[:150],
        })
    return scored


def eval_thresholds(rows: list[dict], low: float, high: float, base_cfg: dict) -> dict:
    cfg = json.loads(json.dumps(base_cfg))
    cfg["thresholds"]["low"] = low
    cfg["thresholds"]["high"] = high

    preds = []
    for r in rows:
        d = tools_coherence.decide(
            r["text_category"], r["visual_category"], r["similarity"],
            r["text_confidence"], r["image_confidence"], has_image=True, cfg=cfg
        )
        preds.append((r["ref_label"], d["statut"], r["is_generic"], r["pair_type"]))

    # Contradiction detection metrics (positive = incoherent -> coherence_faible)
    tp = sum(1 for ref, p, _, _ in preds if ref == "incoherent" and p == "coherence_faible")
    fp = sum(1 for ref, p, _, _ in preds if ref != "incoherent" and p == "coherence_faible")
    fn = sum(1 for ref, p, _, _ in preds if ref == "incoherent" and p != "coherence_faible")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    # Coherent detection metrics (original_unverified -> coherence_elevee)
    tp_c = sum(1 for ref, p, _, _ in preds if ref == "coherent" and p == "coherence_elevee")
    fp_c = sum(1 for ref, p, _, _ in preds if ref != "coherent" and p == "coherence_elevee")
    fn_c = sum(1 for ref, p, _, _ in preds if ref == "coherent" and p != "coherence_elevee")
    prec_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) else 0.0
    rec_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) else 0.0
    f1_c = 2 * prec_c * rec_c / (prec_c + rec_c) if (prec_c + rec_c) else 0.0

    indet_rate = sum(1 for _, p, _, _ in preds if p == "indeterminee") / max(len(preds), 1)
    return {
        "low": low, "high": high, "n": len(preds),
        "contra_precision": round(prec, 4), "contra_recall": round(rec, 4), "contra_f1": round(f1, 4),
        "tp_contra": tp, "fp_contra": fp, "fn_contra": fn,
        "coh_precision": round(prec_c, 4), "coh_recall": round(rec_c, 4), "coh_f1": round(f1_c, 4),
        "tp_coh": tp_c, "fp_coh": fp_c, "fn_coh": fn_c,
        "indeterminee_rate": round(indet_rate, 4),
    }


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    with open(AUDIT_DIR / "unified_munichus.csv", encoding="utf-8-sig", newline="") as f:
        muni = list(csv.DictReader(f))

    dev_articles = [r for r in muni if splits.get(("MUNIChus", r["article_id"])) == "dev"]
    test_articles = [r for r in muni if splits.get(("MUNIChus", r["article_id"])) == "test"]
    cfg_agent = yaml.safe_load((ROOT / "agent" / "config.yaml").read_text(encoding="utf-8"))
    sim_max = int(cfg_agent.get("similarity_text_max_chars", 300))

    print("Building & scoring DEV pairs...")
    dev_pairs = build_split_pairs(dev_articles, "dev", n_per_type=35)
    dev_rows = score_pairs(dev_pairs, "dev", sim_max_chars=sim_max)
    print(f"DEV scored: {len(dev_rows)}")

    print("Building & scoring TEST pairs...")
    test_pairs = build_split_pairs(test_articles, "test", n_per_type=35)
    test_rows = score_pairs(test_pairs, "test", sim_max_chars=sim_max)
    print(f"TEST scored: {len(test_rows)}")

    write_csv(OUT_DIR / "pair_scores.csv", dev_rows + test_rows)

    # Calibrate on DEV using eval/calibrate_thresholds.py (excluding generic images from raw similarity curve)
    non_gen_dev = [r for r in dev_rows if not r["is_generic"]]
    cal = calibrate([r["similarity"] for r in non_gen_dev], [r["ref_label"] for r in non_gen_dev], target_recall=0.90, target_precision=0.90)

    # Grid search over (low, high) on DEV
    base_cfg = load_config("coherence")
    exp_rows = []
    for lo in np.round(np.arange(0.14, 0.25, 0.02), 2):
        for hi in np.round(np.arange(0.20, 0.31, 0.02), 2):
            if hi < lo:
                continue
            m = eval_thresholds(dev_rows, float(lo), float(hi), base_cfg)
            m["split"] = "dev"
            exp_rows.append(m)
    write_csv(OUT_DIR / "threshold_experiments.csv", exp_rows)

    # Pick recommended (low, high) maximizing balanced F1 (contra_f1 + coh_f1) on DEV
    best_dev = max(exp_rows, key=lambda m: (m["contra_f1"] + m["coh_f1"], -m["indeterminee_rate"]))
    rec_lo, rec_hi = best_dev["low"], best_dev["high"]

    # Compare provisional (0.18, 0.27) vs recommended (rec_lo, rec_hi) on DEV and reserved TEST
    comp_rows = []
    for label, lo, hi in [("provisional", 0.18, 0.27), ("recommended_calibrated", rec_lo, rec_hi)]:
        for sp_name, sp_rows in [("dev", dev_rows), ("test", test_rows)]:
            m = eval_thresholds(sp_rows, lo, hi, base_cfg)
            m["config_name"] = label
            m["split"] = sp_name
            comp_rows.append(m)
    write_csv(OUT_DIR / "threshold_comparison.csv", comp_rows)

    # Plot 1: Similarity distributions on DEV
    fig, ax = plt.subplots(figsize=(8, 4.5))
    orig_sims = [r["similarity"] for r in dev_rows if r["pair_type"] == "original_unverified" and not r["is_generic"]]
    mis_sims = [r["similarity"] for r in dev_rows if r["pair_type"] == "constructed_mismatch" and not r["is_generic"]]
    gen_sims = [r["similarity"] for r in dev_rows if r["is_generic"]]
    ax.hist(orig_sims, bins=15, alpha=0.6, label=f"Original unverified (n={len(orig_sims)})", color="#2b7bba")
    ax.hist(mis_sims, bins=15, alpha=0.6, label=f"Constructed mismatch (n={len(mis_sims)})", color="#d95f02")
    if gen_sims:
        ax.hist(gen_sims, bins=10, alpha=0.7, label=f"Generic images (n={len(gen_sims)})", color="#7570b3")
    ax.axvline(0.18, color="gray", linestyle="--", label="Provisional low (0.18)")
    ax.axvline(0.27, color="black", linestyle="--", label="Provisional high (0.27)")
    ax.axvline(rec_lo, color="red", linestyle="-", linewidth=1.8, label=f"Proposed low ({rec_lo})")
    ax.axvline(rec_hi, color="green", linestyle="-", linewidth=1.8, label=f"Proposed high ({rec_hi})")
    ax.set_xlabel("Multilingual CLIP Cosine Similarity")
    ax.set_ylabel("Count")
    ax.set_title("DEV Similarity Distributions by Pair Type")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "similarity_distributions.png", dpi=150)
    plt.close(fig)

    # Plot 2: Precision-Recall curve from calibrate()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([c["recall"] for c in cal["curve_low"]], [c["precision"] for c in cal["curve_low"]], "o-", markersize=3, label="Contradiction (sim < low)")
    ax.plot([c["recall"] for c in cal["curve_high"]], [c["precision"] for c in cal["curve_high"]], "s-", markersize=3, label="Coherent (sim >= high)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("DEV Precision-Recall Curves (Raw CLIP Score)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # Plot 3: Confusion Matrices on reserved TEST (provisional vs proposed)
    def cm_mat(rows_in, lo, hi):
        cfg = json.loads(json.dumps(base_cfg))
        cfg["thresholds"]["low"] = lo
        cfg["thresholds"]["high"] = hi
        cats_ref = ["coherent", "incoherent"]
        cats_pred = ["coherence_elevee", "coherence_faible", "indeterminee"]
        mat = np.zeros((2, 3), dtype=int)
        for r in rows_in:
            d = tools_coherence.decide(r["text_category"], r["visual_category"], r["similarity"], r["text_confidence"], r["image_confidence"], True, cfg)
            mat[cats_ref.index(r["ref_label"]), cats_pred.index(d["statut"])] += 1
        return mat, cats_ref, cats_pred

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (title, lo, hi) in zip(axes, [(f"TEST Provisional (0.18 / 0.27)", 0.18, 0.27), (f"TEST Proposed ({rec_lo} / {rec_hi})", rec_lo, rec_hi)]):
        mat, yr, xp = cm_mat(test_rows, lo, hi)
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_xticklabels(xp, rotation=20, ha="right")
        ax.set_yticks(range(2)); ax.set_yticklabels(["original_unverified", "constructed_mismatch"])
        for i in range(2):
            for j in range(3):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="white" if mat[i, j] > mat.max() / 2 else "black")
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # False positives / false negatives on TEST under proposed thresholds
    cfg_prop = json.loads(json.dumps(base_cfg))
    cfg_prop["thresholds"]["low"], cfg_prop["thresholds"]["high"] = rec_lo, rec_hi
    fp_ex, fn_ex = [], []
    for r in test_rows:
        d = tools_coherence.decide(r["text_category"], r["visual_category"], r["similarity"], r["text_confidence"], r["image_confidence"], True, cfg_prop)
        if r["ref_label"] == "coherent" and d["statut"] == "coherence_faible":
            fp_ex.append({**r, "pred_statut": d["statut"], "regle": d["regle"]})
        elif r["ref_label"] == "incoherent" and d["statut"] != "coherence_faible":
            fn_ex.append({**r, "pred_statut": d["statut"], "regle": d["regle"]})

    # Per-category breakdown on TEST under proposed thresholds
    cat_breakdown = []
    for cat in sorted({r["text_category"] for r in test_rows}):
        sub = [r for r in test_rows if r["text_category"] == cat]
        m_cat = eval_thresholds(sub, rec_lo, rec_hi, base_cfg)
        cat_breakdown.append((cat, m_cat))

    # Write calibration_report.md
    md = [
        "# Phase 3 Calibration & Validation Report",
        "",
        "## 1. Ground-Truth & Data Integrity Disclosure",
        "- `data/image_pairs.csv`, `reports/dataset_audit/annotation_template.csv`, and `reports/phase2_evaluation/manual_review_sample.csv` currently contain **0 human-verified coherence labels**.",
        f"- Therefore, calibration used **{len(dev_rows)} disjoint MUNIChus `dev` pairs** (`{sum(1 for r in dev_rows if r['pair_type']=='original_unverified')}` `original_unverified` + `{sum(1 for r in dev_rows if r['pair_type']=='constructed_mismatch')}` `constructed_mismatch`) and validated on **{len(test_rows)} disjoint MUNIChus `test` pairs** (`0` article or image SHA-256 overlap).",
        "- Production `server/config/coherence.yaml` was **NOT modified**.",
        "",
        "## 2. Similarity Distributions & Generic/Uncertain Cases (DEV)",
        f"- **Original unverified** (non-generic, `n={len(orig_sims)}`): mean={np.mean(orig_sims):.4f}, median={np.median(orig_sims):.4f}, min={np.min(orig_sims):.4f}, max={np.max(orig_sims):.4f}",
        f"- **Constructed mismatch** (non-generic, `n={len(mis_sims)}`): mean={np.mean(mis_sims):.4f}, median={np.median(mis_sims):.4f}, min={np.min(mis_sims):.4f}, max={np.max(mis_sims):.4f}",
        f"- **Generic images** (`n={len(gen_sims)}` in DEV, `n={sum(1 for r in test_rows if r['is_generic'])}` in TEST): always routed to `indeterminee` (`image_generique`).",
        "",
        "## 3. Threshold Comparison (Provisional vs. Proposed)",
        "| Config | Split | Low | High | Contra P | Contra R | Contra F1 | Coh P | Coh R | Coh F1 | Indet Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in comp_rows:
        md.append(f"| {c['config_name']} | {c['split']} | {c['low']} | {c['high']} | {c['contra_precision']} | {c['contra_recall']} | {c['contra_f1']} | {c['coh_precision']} | {c['coh_recall']} | {c['coh_f1']} | {c['indeterminee_rate']} |")
    md += [
        "",
        "## 4. Per-Category Performance on Reserved TEST (Proposed Thresholds)",
        "| Text Category | n | Contra P | Contra R | Contra F1 | Coh P | Coh R | Indet Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, mc in cat_breakdown:
        md.append(f"| {cat} | {mc['n']} | {mc['contra_precision']} | {mc['contra_recall']} | {mc['contra_f1']} | {mc['coh_precision']} | {mc['coh_recall']} | {mc['indeterminee_rate']} |")
    md += [
        "",
        "## 5. False Positives & False Negatives (TEST, Proposed Thresholds)",
        f"- **False Positives (original_unverified -> coherence_faible)**: {len(fp_ex)} examples",
    ]
    for ex in fp_ex[:5]:
        md.append(f"  - `{ex['pair_id']}`: txt=`{ex['text_category']}`, vis=`{ex['visual_category']}` ({ex['image_confidence']}), sim=`{ex['similarity']}`, rule=`{ex['regle']}`")
    md.append(f"- **False Negatives (constructed_mismatch -> not coherence_faible)**: {len(fn_ex)} examples")
    for ex in fn_ex[:5]:
        md.append(f"  - `{ex['pair_id']}`: txt=`{ex['text_category']}`, vis=`{ex['visual_category']}` ({ex['image_confidence']}), sim=`{ex['similarity']}`, pred=`{ex['pred_statut']}`, rule=`{ex['regle']}`")
    md += [
        "",
        "## 6. Proposed `server/config/coherence.yaml` Update (Awaiting Approval)",
        "```yaml",
        "provisional: true   # keep true until human-verified labels replace original_unverified",
        "thresholds:",
        f"  high: {rec_hi}",
        f"  low: {rec_lo}",
        "```",
    ]
    (OUT_DIR / "calibration_report.md").write_text("\n".join(md), encoding="utf-8")
    print("Phase 3 calibration complete ->", OUT_DIR)


if __name__ == "__main__":
    main()
