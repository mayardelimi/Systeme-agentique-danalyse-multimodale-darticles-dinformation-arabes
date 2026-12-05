"""PHASE 2: Systematic evaluation of the MCP Arabic Multimodal News Agent.

Evaluates:
  1. MUNIChus (primary multimodal dataset):
     - Stratified test sample (original pairs + constructed cross-category mismatch pairs)
       run end-to-end through the real MCP server + Groq (openai/gpt-oss-20b, mode=multi).
  2. AMINA (external generalization dataset):
     - Full agentic E2E evaluation (mode=multi) on a stratified sample across all 8 newspapers.
     - External text-classification generalization (classify_text via MCP) on all mapped
       test articles in reports/dataset_audit/unified_amina.csv.

Resumable via reports/phase2_evaluation/raw_runs.jsonl.
Does NOT modify existing models, thresholds, or agent/server architecture.

Usage:
    python scripts/run_phase2_evaluation.py --pilot
    python scripts/run_phase2_evaluation.py --run-all
"""
import argparse
import asyncio
import csv
import io
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import analyze_article  # noqa: E402
from agent.client import Session, load_cfg, make_llm  # noqa: E402
from agent.tracing import Tracer  # noqa: E402

AUDIT_DIR = ROOT / "reports" / "dataset_audit"
OUT_DIR = ROOT / "reports" / "phase2_evaluation"
MUNI_ZIP = ROOT.parent / "MUNIChus_Complete_Package.zip"
IMG_CACHE_DIR = ROOT.parent / "datasets" / "munichus_test_cache"

SEED = 42

# Map common 7-category names to SANAD/server label names
COMMON_TO_SERVER = {
    "culture": "culture",
    "finance": "finance",
    "medicine": "medical",
    "politics": "politics",
    "religion": "religion",
    "sport": "sports",
    "technology": "tech",
}
SERVER_TO_COMMON = {v: k for k, v in COMMON_TO_SERVER.items()}


def load_splits():
    splits = {}
    with open(AUDIT_DIR / "evaluation_splits.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            splits[(r["dataset"], r["article_id"])] = r["eval_split"]
    return splits


def ensure_munichus_images(needed_rel_paths: set[str]) -> dict[str, str]:
    """Lazily extract only the needed test images from MUNIChus_Arabic_Cleaned_Full_Dataset.zip."""
    IMG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    resolved = {}
    missing = set()
    for rel in needed_rel_paths:
        if not rel:
            continue
        local = IMG_CACHE_DIR / rel
        if local.is_file():
            resolved[rel] = str(local.resolve())
        else:
            missing.add(rel)
    if missing:
        with zipfile.ZipFile(MUNI_ZIP) as outer:
            with outer.open("MUNIChus_Complete_Package/MUNIChus_Arabic_Cleaned_Full_Dataset.zip") as inner_f:
                with zipfile.ZipFile(inner_f) as iz:
                    for rel in missing:
                        zname = f"MUNIChus_Arabic_Cleaned/{rel}"
                        if zname in iz.namelist():
                            dest = IMG_CACHE_DIR / rel
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(iz.read(zname))
                            resolved[rel] = str(dest.resolve())
    return resolved


def build_munichus_sample(splits: dict, pilot: bool = False):
    """Build stratified MUNIChus test sample: original pairs + constructed mismatch pairs."""
    with open(AUDIT_DIR / "unified_munichus.csv", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if splits.get(("MUNIChus", r["article_id"])) == "test" and r["image_valid"] == "True"]

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category_common"]].append(r)

    rng = random.Random(SEED)
    quotas = {"politics": 2, "sport": 2, "finance": 2, "culture": 2, "technology": 2, "medicine": 2}
    if pilot:
        quotas = {"politics": 1, "sport": 1, "finance": 1, "medicine": 1}

    selected = []
    for cat, q in quotas.items():
        pool = list(by_cat.get(cat, []))
        rng.shuffle(pool)
        for r in pool[:q]:
            selected.append((r, r["image_path"], "original_unverified", "needs_manual_review"))

    # Add constructed deliberate cross-category mismatch pairs (known incoherent ground truth)
    mismatch_pairs = [
        ("sport", "finance"), ("sport", "politics"),
        ("finance", "sport"), ("finance", "medicine"),
        ("politics", "sport"), ("politics", "culture"),
        ("medicine", "sport"), ("technology", "culture"),
    ]
    if pilot:
        mismatch_pairs = [("sport", "finance"), ("politics", "sport")]

    used_mismatches = []
    for idx, (art_cat, img_cat) in enumerate(mismatch_pairs):
        arts = by_cat.get(art_cat, [])
        imgs = by_cat.get(img_cat, [])
        if arts and imgs:
            a = arts[idx % len(arts)]
            im_src = imgs[(idx + 1) % len(imgs)]
            used_mismatches.append((a, im_src["image_path"], "constructed_mismatch", "incoherent"))

    all_items = selected + used_mismatches
    needed_imgs = {img for _, img, _, _ in all_items}
    img_map = ensure_munichus_images(needed_imgs)

    tasks = []
    for i, (r, rel_img, pair_type, expected_coh) in enumerate(all_items):
        tasks.append({
            "eval_id": f"MUNI_{pair_type[:4].upper()}_{i:03d}_{r['article_id']}",
            "dataset": "MUNIChus",
            "source": "MUNIChus",
            "article_id": r["article_id"],
            "title": r["title"],
            "text": r["content"],
            "category_common": r["category_common"],
            "category_label_origin": r["category_label_origin"],
            "image_path": img_map.get(rel_img, ""),
            "image_rel": rel_img,
            "pair_type": pair_type,
            "expected_coherence": expected_coh,
        })
    return tasks


def build_amina_samples(splits: dict, pilot: bool = False):
    """Return (agentic_sample, all_mapped_test_rows)."""
    with open(AUDIT_DIR / "unified_amina.csv", encoding="utf-8-sig", newline="") as f:
        test_rows = [r for r in csv.DictReader(f) if splits.get(("AMINA", r["article_id"])) == "test"]

    mapped_test = [r for r in test_rows if r["category_common"] in COMMON_TO_SERVER]
    by_src = defaultdict(list)
    for r in mapped_test:
        by_src[r["source"]].append(r)

    rng = random.Random(SEED)
    per_src = 1 if pilot else 2
    agentic = []
    for src in sorted(by_src.keys()):
        pool = list(by_src[src])
        rng.shuffle(pool)
        # Prefer diverse categories per source
        seen_c = set()
        chosen = []
        for r in pool:
            if r["category_common"] not in seen_c:
                chosen.append(r)
                seen_c.add(r["category_common"])
            if len(chosen) >= per_src:
                break
        if len(chosen) < per_src:
            for r in pool:
                if r not in chosen:
                    chosen.append(r)
                if len(chosen) >= per_src:
                    break
        for r in chosen:
            agentic.append({
                "eval_id": r["article_id"],
                "dataset": "AMINA",
                "source": r["source"],
                "article_id": r["article_id"],
                "title": r["title"],
                "text": r["content"],
                "category_common": r["category_common"],
                "category_label_origin": r["category_label_origin"],
                "image_path": None,
                "image_rel": "",
                "pair_type": "text_only_external",
                "expected_coherence": "indeterminee",
            })
    return agentic, mapped_test


def load_checkpoint(path: Path) -> dict[str, dict]:
    done = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done[rec["eval_id"]] = rec
            except Exception:
                pass
    return done


def append_checkpoint(path: Path, rec: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def run_agentic_eval(tasks: list[dict], cfg: dict, ckpt_path: Path, sleep_s: float = 1.5):
    done = load_checkpoint(ckpt_path)
    pending = [t for t in tasks if t["eval_id"] not in done]
    print(f"Agentic E2E: total={len(tasks)}, cached={len(done)}, pending={len(pending)}")
    if not pending:
        return [done[t["eval_id"]] for t in tasks]

    tracer_path = OUT_DIR / "trace_phase2.jsonl"
    async with Session(cfg, Tracer(tracer_path)) as tb:
        for idx, t in enumerate(pending, 1):
            tracer = Tracer(tracer_path)
            llm = make_llm(cfg, tracer)
            art = {
                "id": t["article_id"],
                "title": t["title"],
                "text": t["text"],
                "image_path": t["image_path"] or None,
                "source": t["source"],
                "date": None,
            }
            t0 = time.perf_counter()
            err_msg = ""
            res = None
            for attempt in range(3):
                try:
                    res = await analyze_article(tb, llm, cfg, tracer, article=art, mode="multi")
                    break
                except Exception as e:
                    err_msg = f"{type(e).__name__}: {e}"
                    res = {"error": type(e).__name__, "message": str(e)}
                    if "RateLimit" in type(e).__name__ and attempt < 2:
                        wait_s = 35 * (attempt + 1)
                        print(f"    RateLimitError on {t['eval_id']}, waiting {wait_s}s before retry {attempt+1}/2...")
                        await asyncio.sleep(wait_s)
                        continue
                    break
            lat_ms = round((time.perf_counter() - t0) * 1000, 1)

            meta = res.get("meta", {}) if isinstance(res, dict) else {}
            trace = meta.get("trace", {})
            rec = {
                "eval_id": t["eval_id"],
                "dataset": t["dataset"],
                "source": t["source"],
                "article_id": t["article_id"],
                "pair_type": t["pair_type"],
                "category_ref": t["category_common"],
                "category_label_origin": t["category_label_origin"],
                "expected_coherence": t["expected_coherence"],
                "image_rel": t["image_rel"],
                "latency_ms": lat_ms,
                "error": res.get("error") or err_msg,
                "schema_valide": bool(meta.get("schema_valide")) if "error" not in res else False,
                "mode_executed": meta.get("mode", ""),
                "pred_text_cat": SERVER_TO_COMMON.get((res.get("categorie_texte") or {}).get("categorie", ""), ""),
                "pred_text_conf": (res.get("categorie_texte") or {}).get("confiance"),
                "pred_vis_cat": SERVER_TO_COMMON.get((res.get("analyse_image") or {}).get("categorie_visuelle", ""), (res.get("analyse_image") or {}).get("categorie_visuelle", "")),
                "pred_vis_conf": (res.get("analyse_image") or {}).get("confiance"),
                "image_description": (res.get("analyse_image") or {}).get("description"),
                "image_generic": (res.get("analyse_image") or {}).get("generique"),
                "clip_similarity": (res.get("coherence") or {}).get("similarite_clip"),
                "compat_categories": (res.get("coherence") or {}).get("compatibilite_categories"),
                "pred_coherence": (res.get("coherence") or {}).get("statut"),
                "coherence_rule": (res.get("coherence") or {}).get("regle"),
                "synthese_source": meta.get("synthese_source"),
                "synthese": res.get("synthese"),
                "alertes": res.get("alertes", []),
                "llm_calls": trace.get("appels_llm", 0),
                "tool_calls": trace.get("appels_outils", 0),
                "tools_called_by_llm": meta.get("outils_appeles_par_llm", []),
                "tools_completed_by_orch": meta.get("outils_completes_par_orchestrateur", []),
            }
            append_checkpoint(ckpt_path, rec)
            done[t["eval_id"]] = rec
            print(f"  [{idx}/{len(pending)}] {t['eval_id']} -> err={rec['error'] or 'OK'} valid={rec['schema_valide']} coh={rec['pred_coherence']} lat={lat_ms}ms")
            if idx < len(pending):
                await asyncio.sleep(sleep_s)

    return [done[t["eval_id"]] for t in tasks]


async def run_amina_classifier_eval(mapped_test: list[dict], cfg: dict):
    """Run MCP classify_text on all mapped AMINA test rows (0 LLM calls)."""
    print(f"Running MCP classify_text on {len(mapped_test)} AMINA mapped test articles...")
    y_true, y_pred, sources, errors = [], [], [], 0
    async with Session(cfg, Tracer(None)) as tb:
        for r in mapped_test:
            res = await tb.call("classify_text", {"text": r["content"]}, "eval_amina_cls")
            if "error" in res:
                errors += 1
                continue
            y_true.append(r["category_common"])
            y_pred.append(SERVER_TO_COMMON.get(res.get("category", ""), res.get("category", "")))
            sources.append(r["source"])
    return y_true, y_pred, sources, errors


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def compute_and_save_reports(records: list[dict], amina_cls_data: tuple, cfg: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. evaluation_results.csv
    flat_rows = []
    for r in records:
        row = dict(r)
        row["alertes"] = " | ".join(r.get("alertes") or [])
        row["tools_called_by_llm"] = ";".join(r.get("tools_called_by_llm") or [])
        row["tools_completed_by_orch"] = ";".join(r.get("tools_completed_by_orch") or [])
        flat_rows.append(row)
    write_csv(OUT_DIR / "evaluation_results.csv", flat_rows)

    # 2. classification_metrics.csv
    cls_rows = []
    y_true_a, y_pred_a, srcs_a, err_a = amina_cls_data
    labels_a = sorted(set(y_true_a) | set(y_pred_a))
    if y_true_a:
        p, r_sc, f1, sup = precision_recall_fscore_support(y_true_a, y_pred_a, labels=labels_a, zero_division=0)
        acc = float(np.mean(np.array(y_true_a) == np.array(y_pred_a)))
        mp, mr, mf1, _ = precision_recall_fscore_support(y_true_a, y_pred_a, average="macro", zero_division=0)
        cls_rows.append({"dataset": "AMINA_test_all_mapped", "label": "OVERALL_MACRO", "precision": round(mp, 4), "recall": round(mr, 4), "f1": round(mf1, 4), "accuracy": round(acc, 4), "support": len(y_true_a), "note": f"errors={err_a}"})
        for lab, pv, rv, fv, sv in zip(labels_a, p, r_sc, f1, sup):
            cls_rows.append({"dataset": "AMINA_test_all_mapped", "label": lab, "precision": round(float(pv), 4), "recall": round(float(rv), 4), "f1": round(float(fv), 4), "accuracy": "", "support": int(sv), "note": ""})

        # Per-newspaper breakdown
        for src_name in sorted(set(srcs_a)):
            idx_s = [i for i, s in enumerate(srcs_a) if s == src_name]
            yt_s = [y_true_a[i] for i in idx_s]
            yp_s = [y_pred_a[i] for i in idx_s]
            acc_s = float(np.mean(np.array(yt_s) == np.array(yp_s)))
            mp_s, mr_s, mf1_s, _ = precision_recall_fscore_support(yt_s, yp_s, average="macro", zero_division=0)
            cls_rows.append({"dataset": f"AMINA_source_{src_name}", "label": "OVERALL_MACRO", "precision": round(mp_s, 4), "recall": round(mr_s, 4), "f1": round(mf1_s, 4), "accuracy": round(acc_s, 4), "support": len(yt_s), "note": ""})

        # Confusion matrix plot for AMINA
        cm = confusion_matrix(y_true_a, y_pred_a, labels=labels_a)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels_a))); ax.set_xticklabels(labels_a, rotation=45, ha="right")
        ax.set_yticks(range(len(labels_a))); ax.set_yticklabels(labels_a)
        for i in range(len(labels_a)):
            for j in range(len(labels_a)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        ax.set_xlabel("Predicted (SANAD classifier)")
        ax.set_ylabel("True (AMINA newspaper section)")
        ax.set_title(f"AMINA External Text Classification (n={len(y_true_a)}, macro-F1={mf1:.3f})")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
        plt.close(fig)

    # MUNIChus AI-pilot comparison (clearly marked unverified)
    muni_orig = [r for r in records if r["dataset"] == "MUNIChus" and r["pair_type"] == "original_unverified" and r["category_ref"] in COMMON_TO_SERVER and r["pred_text_cat"]]
    if muni_orig:
        yt_m = [r["category_ref"] for r in muni_orig]
        yp_m = [r["pred_text_cat"] for r in muni_orig]
        acc_m = float(np.mean(np.array(yt_m) == np.array(yp_m)))
        mp_m, mr_m, mf1_m, _ = precision_recall_fscore_support(yt_m, yp_m, average="macro", zero_division=0)
        cls_rows.append({"dataset": "MUNIChus_pilot_AI_unverified", "label": "OVERALL_MACRO", "precision": round(mp_m, 4), "recall": round(mr_m, 4), "f1": round(mf1_m, 4), "accuracy": round(acc_m, 4), "support": len(yt_m), "note": "reference labels are Claude AI-generated, NOT verified ground truth"})
    write_csv(OUT_DIR / "classification_metrics.csv", cls_rows)

    # 3. coherence_metrics.csv
    muni_mis = [r for r in records if r["dataset"] == "MUNIChus" and r["pair_type"] == "constructed_mismatch" and not r["error"]]
    muni_ori = [r for r in records if r["dataset"] == "MUNIChus" and r["pair_type"] == "original_unverified" and not r["error"]]
    amina_ok = [r for r in records if r["dataset"] == "AMINA" and not r["error"]]

    coh_rows = []
    if muni_mis:
        tp = sum(1 for r in muni_mis if r["pred_coherence"] == "coherence_faible")
        fn = len(muni_mis) - tp
        rec_c = round(tp / len(muni_mis), 4)
        coh_rows.append({"subset": "MUNIChus_constructed_mismatch", "n": len(muni_mis), "coherence_elevee": sum(1 for r in muni_mis if r["pred_coherence"] == "coherence_elevee"), "coherence_faible": tp, "indeterminee": sum(1 for r in muni_mis if r["pred_coherence"] == "indeterminee"), "contradiction_recall": rec_c, "note": f"FN={fn} (true incoherent pairs not flagged coherence_faible)"})
    if muni_ori:
        coh_rows.append({"subset": "MUNIChus_original_unverified", "n": len(muni_ori), "coherence_elevee": sum(1 for r in muni_ori if r["pred_coherence"] == "coherence_elevee"), "coherence_faible": sum(1 for r in muni_ori if r["pred_coherence"] == "coherence_faible"), "indeterminee": sum(1 for r in muni_ori if r["pred_coherence"] == "indeterminee"), "contradiction_recall": "", "note": "Original pairs lack verified coherence ground truth (needs manual review)"})
    if amina_ok:
        coh_rows.append({"subset": "AMINA_text_only", "n": len(amina_ok), "coherence_elevee": sum(1 for r in amina_ok if r["pred_coherence"] == "coherence_elevee"), "coherence_faible": sum(1 for r in amina_ok if r["pred_coherence"] == "coherence_faible"), "indeterminee": sum(1 for r in amina_ok if r["pred_coherence"] == "indeterminee"), "contradiction_recall": "", "note": "Expected 100% indeterminee (no images)"})
    write_csv(OUT_DIR / "coherence_metrics.csv", coh_rows)

    # 4. agent_metrics.csv & 5. latency_metrics.csv
    agent_rows, lat_rows = [], []
    for ds_name in ("MUNIChus", "AMINA"):
        sub = [r for r in records if r["dataset"] == ds_name]
        if not sub:
            continue
        n = len(sub)
        n_err = sum(1 for r in sub if r["error"])
        n_valid = sum(1 for r in sub if r["schema_valide"])
        n_orch_fallback = sum(1 for r in sub if r["tools_completed_by_orch"])
        n_llm_synth = sum(1 for r in sub if r["synthese_source"] == "llm")
        lats = [r["latency_ms"] for r in sub]
        llms = [r["llm_calls"] for r in sub]
        agent_rows.append({
            "dataset": ds_name,
            "n": n,
            "json_valid_rate": round(n_valid / n, 4),
            "failure_rate": round(n_err / n, 4),
            "orchestrator_completion_rate": round(n_orch_fallback / n, 4),
            "llm_synthesis_rate": round(n_llm_synth / n, 4),
            "mean_llm_calls": round(float(np.mean(llms)), 2),
        })
        lat_rows.append({
            "dataset": ds_name,
            "n": n,
            "mean_ms": round(float(np.mean(lats)), 1),
            "median_ms": round(float(np.median(lats)), 1),
            "min_ms": round(float(np.min(lats)), 1),
            "max_ms": round(float(np.max(lats)), 1),
        })
    write_csv(OUT_DIR / "agent_metrics.csv", agent_rows)
    write_csv(OUT_DIR / "latency_metrics.csv", lat_rows)

    # Manual review sample for human verification
    rev_rows = [
        {
            "eval_id": r["eval_id"], "dataset": r["dataset"], "article_id": r["article_id"],
            "pair_type": r["pair_type"], "category_ref": r["category_ref"],
            "pred_text_cat": r["pred_text_cat"], "pred_vis_cat": r["pred_vis_cat"],
            "image_description": r["image_description"], "clip_similarity": r["clip_similarity"],
            "pred_coherence": r["pred_coherence"], "synthese": r["synthese"],
            "human_caption_quality_1to5": "", "human_coherence_label": "", "human_synthesis_faithful_yn": "",
        }
        for r in records if r["dataset"] == "MUNIChus"
    ]
    write_csv(OUT_DIR / "manual_review_sample.csv", rev_rows)

    # Failure examples
    fails = [r for r in records if r["error"] or (r["pair_type"] == "constructed_mismatch" and r["pred_coherence"] != "coherence_faible") or r["tools_completed_by_orch"]]
    (OUT_DIR / "failure_examples.json").write_text(json.dumps(fails[:25], ensure_ascii=False, indent=2), encoding="utf-8")

    # Evaluation report MD
    md = [
        "# Phase 2 Evaluation Report: Arabic Multimodal News Agent",
        "",
        f"- **Model**: `{cfg['model']}` | **Mode**: `multi` | **Thresholds**: provisional (`0.27 / 0.18`, unchanged)",
        "",
        "## 1. Text Classification",
        "### AMINA External Generalization (`classify_text` via MCP on all mapped test rows)",
    ]
    for c in cls_rows:
        md.append(f"- `{c['dataset']}` | `{c['label']}`: P={c['precision']}, R={c['recall']}, F1={c['f1']}, acc={c['accuracy']}, n={c['support']} {c['note']}")
    md += ["", "## 2. Coherence & Contradiction Detection"]
    for c in coh_rows:
        md.append(f"- `{c['subset']}` (n={c['n']}): elevee={c['coherence_elevee']}, faible={c['coherence_faible']}, indeterminee={c['indeterminee']}, recall={c['contradiction_recall']} — {c['note']}")
    md += ["", "## 3. Agentic Metrics"]
    for a in agent_rows:
        md.append(f"- `{a['dataset']}` (n={a['n']}): JSON valid={a['json_valid_rate']}, fail={a['failure_rate']}, orch_fallback={a['orchestrator_completion_rate']}, llm_synth={a['llm_synthesis_rate']}, mean_llm_calls={a['mean_llm_calls']}")
    md += ["", "## 4. Latency Metrics"]
    for l in lat_rows:
        md.append(f"- `{l['dataset']}` (n={l['n']}): mean={l['mean_ms']}ms, median={l['median_ms']}ms, min={l['min_ms']}ms, max={l['max_ms']}ms")
    (OUT_DIR / "evaluation_report.md").write_text("\n".join(md), encoding="utf-8")


async def main_async(args):
    load_dotenv(ROOT / ".env")
    cfg = load_cfg()
    splits = load_splits()
    muni_tasks = build_munichus_sample(splits, pilot=args.pilot)
    amina_tasks, amina_mapped_test = build_amina_samples(splits, pilot=args.pilot)

    ckpt = OUT_DIR / ("pilot_runs.jsonl" if args.pilot else "raw_runs.jsonl")
    records = await run_agentic_eval(muni_tasks + amina_tasks, cfg, ckpt, sleep_s=args.sleep)
    amina_cls = await run_amina_classifier_eval(amina_mapped_test[:200] if args.pilot else amina_mapped_test, cfg)
    compute_and_save_reports(records, amina_cls, cfg)
    print("Phase 2 evaluation complete ->", OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true", help="Run small pilot first")
    ap.add_argument("--run-all", action="store_true", help="Run full Phase 2 evaluation sample")
    ap.add_argument("--sleep", type=float, default=15.0, help="Seconds to sleep between Groq runs")
    a = ap.parse_args()
    if not (a.pilot or a.run_all):
        ap.error("Specify --pilot or --run-all")
    asyncio.run(main_async(a))
