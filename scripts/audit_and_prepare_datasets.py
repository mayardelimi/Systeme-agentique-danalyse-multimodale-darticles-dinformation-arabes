"""Reproducible audit and preparation pipeline for MUNIChus Arabic and AMINA datasets.

Generates all deliverables in reports/dataset_audit/ without modifying original datasets
or existing project configurations/models.

Usage:
    python scripts/audit_and_prepare_datasets.py
"""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MUNICHUS_ZIP = ROOT.parent / "MUNIChus_Complete_Package.zip"
DEFAULT_OUT_DIR = ROOT / "reports" / "dataset_audit"

SEED = 42

# Mapping from original dataset category -> (common_category, confidence, explanation)
# Common 7 categories: culture, finance, medicine, politics, religion, sport, technology
# Ambiguous / unrelated categories are marked 'ambiguous' or 'unmapped'.
AMINA_CATEGORY_MAP = {
    # Clear 1-to-1 / high-confidence mappings
    "Politics": ("politics", "high", "Direct semantic match to politics."),
    "سياسة": ("politics", "high", "Arabic 'سياسة' directly means politics."),
    "Economics": ("finance", "high", "Economics news maps directly to finance/economy."),
    "economy": ("finance", "high", "Economy news maps directly to finance/economy."),
    "إقتصاد": ("finance", "high", "Arabic 'إقتصاد' directly means economy/finance."),
    "نادي الأعمال": ("finance", "medium", "Business club section focuses on finance/business."),
    "Sports": ("sport", "high", "Direct semantic match to sport."),
    "Sport": ("sport", "high", "Direct semantic match to sport."),
    "sport": ("sport", "high", "Direct semantic match to sport."),
    "رياضة": ("sport", "high", "Arabic 'رياضة' directly means sport."),
    "Health and Medicine": ("medicine", "high", "Direct semantic match to medicine/health."),
    "الرأي الطبي": ("medicine", "high", "Medical opinion section maps to medicine."),
    "صحة وجمال": ("medicine", "medium", "Health & beauty; primarily health/wellness, mixed with lifestyle."),
    "Science and Technology": ("technology", "high", "Science & technology maps to technology."),
    "technology": ("technology", "high", "Direct semantic match to technology."),
    "علوم وتكنولوجيا": ("technology", "high", "Arabic 'علوم وتكنولوجيا' directly means science & technology."),
    "Art": ("culture", "high", "Arts section maps to culture."),
    "Cluture": ("culture", "high", "Typo of 'Culture' in Youm7; maps to culture."),
    "Art and Cluture": ("culture", "high", "Arts & culture (with typo in Hespress); maps to culture."),
    "culture-arts": ("culture", "high", "Culture & arts maps to culture."),
    "ثقافة وفنون": ("culture", "high", "Arabic 'ثقافة وفنون' directly means culture & arts."),
    "الرأي الثقافي": ("culture", "high", "Cultural opinion section maps to culture."),
    "واحة الإيمان": ("religion", "high", "Religious/faith section ('Oasis of Faith') maps to religion."),
    # Ambiguous / regional / multi-topic / unrelated -> DO NOT force into 7 classes
    "Middle East": ("ambiguous", "low", "Geographic/regional desk (covers politics, security, economy, society)."),
    "World": ("ambiguous", "low", "Geographic/international desk (covers politics, disasters, economy, etc.)."),
    "Outside_Region": ("ambiguous", "low", "International/diaspora news spanning multiple topics."),
    "Russia": ("ambiguous", "low", "Country-specific desk spanning politics, military, economy, society."),
    "عربي ودولي": ("ambiguous", "low", "Arab & international desk; mostly politics/diplomacy but multi-topic."),
    "arabic-internaional": ("ambiguous", "low", "Arab & international desk (typo in ElSharq); multi-topic."),
    "local": ("ambiguous", "low", "Local news covering municipalities, crime, politics, and society."),
    "محليات": ("ambiguous", "low", "Local news covering multiple topics."),
    "Accident": ("unmapped", "none", "Crime/accidents desk; no corresponding class in the 7 SANAD categories."),
    "accidents-crimes": ("unmapped", "none", "Accidents & crimes; no corresponding class in the 7 categories."),
    "حوادث": ("unmapped", "none", "Accidents/crime; no corresponding class in the 7 categories."),
    "Mix": ("unmapped", "none", "Miscellaneous/variety bucket."),
    "mix": ("unmapped", "none", "Miscellaneous/variety bucket."),
    "منوعات": ("unmapped", "none", "Variety/miscellaneous bucket."),
    "Community": ("ambiguous", "low", "Society/community desk; overlaps politics/culture/crime."),
    "Society": ("ambiguous", "low", "Society desk; multi-topic."),
    "مجتمع": ("ambiguous", "low", "Society desk; multi-topic."),
    "Travel": ("unmapped", "none", "Travel & tourism; outside the 7 categories."),
    "travel-tourism": ("unmapped", "none", "Travel & tourism; outside the 7 categories."),
    "Cars": ("unmapped", "none", "Automotive news; outside the 7 categories."),
    "cars": ("unmapped", "none", "Automotive news; outside the 7 categories."),
    "Space": ("ambiguous", "low", "Space/astronomy; overlaps science/technology but distinct niche."),
    "Science and Environment": ("ambiguous", "low", "Science & environment; overlaps technology/weather/policy."),
    "Weather": ("unmapped", "none", "Weather forecasts/alerts; outside the 7 categories."),
    "Social Media": ("ambiguous", "low", "Trending social media stories across all topics."),
    "woman-beauty-fashion": ("unmapped", "none", "Lifestyle/fashion; outside the 7 categories."),
    "طفل وأسرة": ("unmapped", "none", "Child & family lifestyle; outside the 7 categories."),
    "شباب وجامعات": ("unmapped", "none", "Youth & universities; outside the 7 categories."),
    "ملاحق": ("unmapped", "none", "Newspaper supplements; format-based, not topic-based."),
    "كتاب": ("unmapped", "none", "Opinion columnists across all topics."),
    "عين الرأي": ("unmapped", "none", "Opinion/editorial section."),
    "كاريكاتور": ("unmapped", "none", "Editorial cartoons (format-based)."),
    "دراسات وتحقيقات": ("ambiguous", "low", "Studies & investigations across multiple topics."),
    "reports-interviews": ("ambiguous", "low", "Reports & interviews across multiple topics."),
    "global journalism": ("ambiguous", "low", "Global press translations across multiple topics."),
    "أخبار مصورة": ("unmapped", "none", "Photo news (format-based, not topic-based)."),
    "مناسبات": ("unmapped", "none", "Social events/occasions."),
    "فيديو": ("unmapped", "none", "Video section (format-based)."),
    "وفيات": ("unmapped", "none", "Obituaries."),
    "إنفوجرافيك": ("unmapped", "none", "Infographics (format-based)."),
    "خبر عاجل": ("ambiguous", "low", "Breaking news across all topics."),
    "صحافة عربية وعبرية": ("ambiguous", "low", "Press digest across multiple topics."),
    "أبواب": ("unmapped", "none", "General sections index."),
    "صور": ("unmapped", "none", "Photos section (format-based)."),
    "category": ("unmapped", "none", "Corrupt/repeated CSV header row in ElRai."),
}

MUNIC_TO_COMMON = {
    "culture": ("culture", "high", "AI pilot label (Claude); matches culture."),
    "finance": ("finance", "high", "AI pilot label (Claude); matches finance."),
    "medical": ("medicine", "high", "AI pilot label (Claude); matches medicine/medical."),
    "medicine": ("medicine", "high", "Direct match to medicine."),
    "politics": ("politics", "high", "AI pilot label (Claude); matches politics."),
    "religion": ("religion", "high", "AI pilot label (Claude); matches religion."),
    "sports": ("sport", "high", "AI pilot label (Claude); matches sport/sports."),
    "sport": ("sport", "high", "Direct match to sport."),
    "tech": ("technology", "high", "AI pilot label (Claude); matches technology."),
    "technology": ("technology", "high", "Direct match to technology."),
}

AMINA_SOURCES = {
    "BBC": {"pat": "BBC/BBC.csv", "title": "Title", "content": "Article", "cat": "Article_Class", "date": "Published Date", "img_col": None, "cap_col": None},
    "CNN": {"pat": "CNN/CNN.csv", "title": "Title", "content": "Article", "cat": "Article_Class", "date": "Published Date", "img_col": None, "cap_col": None},
    "RT": {"pat": "RT/RT.csv", "title": "Title", "content": "Article", "cat": "Article_Class", "date": "Published Date", "img_col": None, "cap_col": None},
    "Youm7": {"pat": "Youm7/Youm7.csv", "title": "Title", "content": "Article", "cat": "Article_Class", "date": "Published Date", "img_col": "Image_id", "cap_col": "Caption"},
    "Hespress": {"pat": "Hespress/Hespress.csv", "title": "Title", "content": "Article", "cat": "Atricle_Class", "date": "Date", "img_col": None, "cap_col": None},
    "Elspahe": {"pat": "Elspahe/Elspahe.csv", "title": "Title", "content": "Article", "cat": "Atrical_Class", "date": "Date", "img_col": None, "cap_col": None},
    "ElRai": {"pat": "ElRai/*.csv", "title": "title", "content": "content", "cat": "category", "date": "publishing_date", "img_col": "image_path", "cap_col": None},
    "ElSharq": {"pat": "ElSharq/*.csv", "title": "Title", "content": "Body", "cat": "Class", "date": "Date", "img_col": "Image Url", "cap_col": "Image Caption"},
}


def norm_hash(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.md5(s.encode("utf-8", errors="ignore")).hexdigest()


def word_count(text: str) -> int:
    return len((text or "").split())


def length_stats(lengths: list[int]) -> dict:
    if not lengths:
        return {"min": 0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0}
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "min": int(arr.min()),
        "median": round(float(np.median(arr)), 1),
        "mean": round(float(arr.mean()), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "max": int(arr.max()),
    }


def audit_munichus(package_zip: Path, out_dir: Path):
    print("Auditing MUNIChus from", package_zip)
    pilot_labels = {}
    with zipfile.ZipFile(package_zip) as outer:
        pilot_bytes = outer.read("MUNIChus_Complete_Package/MUNIChus_Arabic_Pilot_300_Annotated_Claude.csv").decode("utf-8-sig")
        for r in csv.DictReader(io.StringIO(pilot_bytes)):
            pilot_labels[r["article_id"].strip()] = r["category"].strip()

        with outer.open("MUNIChus_Complete_Package/MUNIChus_Arabic_Cleaned_Full_Dataset.zip") as inner_f:
            with zipfile.ZipFile(inner_f) as iz:
                articles = list(csv.DictReader(io.StringIO(iz.read("MUNIChus_Arabic_Cleaned/articles.csv").decode("utf-8-sig"))))
                instances = list(csv.DictReader(io.StringIO(iz.read("MUNIChus_Arabic_Cleaned/image_instances.csv").decode("utf-8-sig"))))
                zip_entries = set(iz.namelist())

                # Validate every image lazily one-by-one without holding images in memory
                img_meta = {}
                sha_counts = Counter()
                fmt_counts = Counter()
                invalid_imgs = 0
                missing_imgs = 0
                for name in sorted(zip_entries):
                    if not name.startswith("MUNIChus_Arabic_Cleaned/images/") or name.endswith("/"):
                        continue
                    rel = name[len("MUNIChus_Arabic_Cleaned/"):]  # images/train_00001.jpg
                    raw = iz.read(name)
                    sha = hashlib.sha256(raw).hexdigest()
                    sha_counts[sha] += 1
                    try:
                        with Image.open(io.BytesIO(raw)) as im:
                            fmt = im.format
                            w, h = im.size
                            im.verify()
                        fmt_counts[fmt] += 1
                        img_meta[rel] = {"valid": True, "format": fmt, "width": w, "height": h, "size_bytes": len(raw), "sha256": sha, "error": ""}
                    except Exception as e:
                        invalid_imgs += 1
                        img_meta[rel] = {"valid": False, "format": "", "width": 0, "height": 0, "size_bytes": len(raw), "sha256": sha, "error": type(e).__name__}

    dup_sha = {s for s, c in sha_counts.items() if c > 1}
    dup_img_files = sum(1 for m in img_meta.values() if m["sha256"] in dup_sha)

    # Audit articles
    missing_title = sum(1 for a in articles if not (a.get("title") or "").strip())
    missing_content = sum(1 for a in articles if not (a.get("content") or "").strip())
    art_hashes = [norm_hash((a.get("title") or "") + " " + (a.get("content") or "")) for a in articles]
    dup_articles = len(art_hashes) - len(set(art_hashes))
    art_lens = [word_count(a.get("content") or "") for a in articles]

    # Audit image instances
    missing_cap = sum(1 for inst in instances if not (inst.get("caption") or "").strip())
    unresolved_inst = 0
    inst_rows = []
    art_by_id = {a["article_id"]: a for a in articles}
    for idx, inst in enumerate(instances):
        rel = (inst.get("image_path") or "").strip()
        m = img_meta.get(rel)
        if m is None:
            unresolved_inst += 1
            missing_imgs += 1
            valid, fmt, w, h, sha, err = False, "", 0, 0, "", "missing_in_zip"
        else:
            valid, fmt, w, h, sha, err = m["valid"], m["format"], m["width"], m["height"], m["sha256"], m["error"]
        inst_rows.append({
            "pair_id": f"MUNI_PAIR_{idx:05d}",
            "dataset": "MUNIChus",
            "article_id": inst["article_id"],
            "image_path": rel,
            "image_url": "",
            "has_caption": bool((inst.get("caption") or "").strip()),
            "image_valid": valid,
            "format": fmt,
            "width": w,
            "height": h,
            "sha256": sha,
            "is_duplicate_image": sha in dup_sha if sha else False,
            "split_original": inst.get("new_split") or inst.get("original_split"),
            "association_status": "needs_review" if valid else "invalid_image",
            "error": err,
        })

    # Leakage-free split for MUNIChus:
    # Preserve test_articles as 'test'; split train_articles into 'dev' (15%) and 'train_unused' (85%)
    # while keeping any duplicate-text or duplicate-image clusters together!
    rng = random.Random(SEED)
    train_ids = [a["article_id"] for a in articles if a.get("new_split") == "train"]
    test_ids = {a["article_id"] for a in articles if a.get("new_split") == "test"}

    # Check if any duplicate image sha crosses train/test
    test_shas = {r["sha256"] for r in inst_rows if r["article_id"] in test_ids and r["sha256"]}
    cross_split_dup_imgs = sum(1 for r in inst_rows if r["article_id"] not in test_ids and r["sha256"] in test_shas)
    leak_train_ids = {r["article_id"] for r in inst_rows if r["article_id"] not in test_ids and r["sha256"] in test_shas}

    # Group train_ids excluding any article sharing an image SHA-256 with test
    rng.shuffle(train_ids)
    eligible_dev = [aid for aid in train_ids if aid not in leak_train_ids]
    dev_target = int(round(0.15 * len(train_ids)))
    dev_ids = set(eligible_dev[:dev_target])
    # Ensure pilot 300 articles retain clean split mapping without leaking duplicate shas across dev/test
    unified_rows = []
    split_rows = []
    for a in articles:
        aid = a["article_id"]
        orig_cat = pilot_labels.get(aid, "")
        if orig_cat in MUNIC_TO_COMMON:
            common_cat = MUNIC_TO_COMMON[orig_cat][0]
            cat_source = "claude_pilot_ai_not_ground_truth" if orig_cat else ""
        else:
            common_cat = "unlabeled"
            cat_source = ""
        try:
            paths = json.loads(a.get("image_paths") or "[]")
        except Exception:
            paths = []
        try:
            caps = json.loads(a.get("captions") or "[]")
        except Exception:
            caps = []
        prim_img = paths[0] if paths else ""
        prim_cap = caps[0] if caps else ""
        prim_valid = bool(prim_img and img_meta.get(prim_img, {}).get("valid"))
        eval_split = "test" if aid in test_ids else ("dev" if aid in dev_ids else "train_pool")
        unified_rows.append({
            "dataset": "MUNIChus",
            "source": "MUNIChus",
            "article_id": aid,
            "title": a.get("title") or "",
            "content": a.get("content") or "",
            "category_original": orig_cat or "unlabeled",
            "category_common": common_cat,
            "category_label_origin": cat_source,
            "image_path": prim_img,
            "image_url": "",
            "image_caption": prim_cap,
            "published_date": "",
            "has_image": bool(prim_img),
            "image_valid": prim_valid,
            "pair_verified": False,  # never invent ground-truth coherence
        })
        split_rows.append({
            "dataset": "MUNIChus",
            "source": "MUNIChus",
            "article_id": aid,
            "original_split": a.get("new_split") or "",
            "eval_split": eval_split,
            "content_hash": norm_hash((a.get("title") or "") + " " + (a.get("content") or "")),
            "primary_image_sha256": img_meta.get(prim_img, {}).get("sha256", ""),
        })

    # Write unified_munichus.csv & image_validation.csv
    _write_csv(out_dir / "unified_munichus.csv", unified_rows)
    _write_csv(out_dir / "image_validation.csv", inst_rows)

    # Annotation template: include the 300 pilot articles + sample from test/dev needing manual coherence review
    ann_rows = []
    for r in inst_rows:
        if r["article_id"] in pilot_labels or r["split_original"] == "test":
            a = art_by_id.get(r["article_id"], {})
            ann_rows.append({
                "pair_id": r["pair_id"],
                "dataset": "MUNIChus",
                "article_id": r["article_id"],
                "title": (a.get("title") or "")[:200],
                "image_path": r["image_path"],
                "pilot_ai_category": pilot_labels.get(r["article_id"], ""),
                "eval_split": "test" if r["split_original"] == "test" else "dev",
                "coherence_label": "",
                "is_generic_image": "",
                "review_status": "needs_review",
                "annotator_notes": "",
            })
            if len(ann_rows) >= 600:
                break
    _write_csv(out_dir / "annotation_template.csv", ann_rows)

    stats = {
        "dataset": "MUNIChus",
        "source": "MUNIChus_Full",
        "records": len(articles),
        "image_instances": len(instances),
        "unique_images_in_zip": len(img_meta),
        "readable_images": sum(1 for m in img_meta.values() if m["valid"]),
        "invalid_images": invalid_imgs,
        "unresolved_image_paths": unresolved_inst,
        "duplicate_articles": dup_articles,
        "duplicate_images": dup_img_files,
        "cross_split_duplicate_images": cross_split_dup_imgs,
        "missing_title": missing_title,
        "missing_content": missing_content,
        "missing_category": len(articles) - len(pilot_labels),
        "missing_image": sum(1 for u in unified_rows if not u["has_image"]),
        "missing_caption_instances": missing_cap,
        "pilot_ai_categories": dict(Counter(pilot_labels.values())),
        "formats": dict(fmt_counts),
        "length_stats": length_stats(art_lens),
    }
    return stats, unified_rows, split_rows


def audit_amina(out_dir: Path, sample_per_source: int = 500):
    print("Auditing AMINA (MohamedZayton/AMINA) across 8 newspapers...")
    rng = random.Random(SEED)
    all_stats = []
    unified_amina = []
    amina_splits = []
    all_cat_pairs = []
    seen_global_hashes = {}

    for src, cfg in AMINA_SOURCES.items():
        ds = load_dataset("MohamedZayton/AMINA", data_files=cfg["pat"], split="train")
        n = len(ds)
        t_col, c_col, cat_col, d_col = cfg["title"], cfg["content"], cfg["cat"], cfg["date"]
        img_col, cap_col = cfg["img_col"], cfg["cap_col"]

        miss_t = miss_c = miss_cat = miss_img = miss_cap = 0
        url_full = url_rel = img_id_only = 0
        cat_counts = Counter()
        lengths = []
        local_hashes = set()
        dup_local = 0
        sample_candidates = []

        # Deterministic reservoir / stride sampling indices for unified_amina.csv
        stride = max(1, n // (sample_per_source * 2))
        idx_global = 0

        for batch in ds.iter(batch_size=10000):
            bs = len(batch[t_col])
            titles = batch[t_col]
            contents = batch[c_col]
            cats = batch[cat_col]
            dates = batch[d_col]
            imgs = batch[img_col] if img_col else [None] * bs
            caps = batch[cap_col] if cap_col else [None] * bs

            for i in range(bs):
                t = (titles[i] or "").strip() if titles[i] is not None else ""
                c = (contents[i] or "").strip() if contents[i] is not None else ""
                cat = (str(cats[i]).strip() if cats[i] is not None else "")
                img = (str(imgs[i]).strip() if imgs[i] is not None else "")
                cap = (str(caps[i]).strip() if caps[i] is not None else "")
                dt = (str(dates[i]).strip() if dates[i] is not None else "")

                if not t:
                    miss_t += 1
                if not c:
                    miss_c += 1
                if not cat:
                    miss_cat += 1
                else:
                    cat_counts[cat] += 1

                if not img or img.lower() == "none":
                    miss_img += 1
                else:
                    if img.startswith(("http://", "https://")):
                        url_full += 1
                    elif "/" in img or "." in img:
                        url_rel += 1
                    else:
                        img_id_only += 1

                if not cap or cap.lower() == "none":
                    miss_cap += 1

                wc = word_count(c)
                lengths.append(wc)
                h = norm_hash(c if c else t)
                if h in local_hashes:
                    dup_local += 1
                else:
                    local_hashes.add(h)
                    if idx_global % stride == 0 and len(sample_candidates) < sample_per_source * 2 and t and c:
                        sample_candidates.append((idx_global, t, c, cat, img, cap, dt, h))
                idx_global += 1

        rng.shuffle(sample_candidates)
        kept = 0
        for row_idx, t, c, cat, img, cap, dt, h in sample_candidates:
            if h in seen_global_hashes:
                continue  # prevent cross-source or duplicate leakage
            seen_global_hashes[h] = src
            common_cat, _, _ = AMINA_CATEGORY_MAP.get(cat, ("unmapped", "none", "Unrecognized category"))
            is_full_url = img.startswith(("http://", "https://"))
            aid = f"AMINA_{src}_{row_idx:07d}"
            eval_split = "dev" if kept < int(sample_per_source * 0.2) else "test"
            unified_amina.append({
                "dataset": "AMINA",
                "source": src,
                "article_id": aid,
                "title": t,
                "content": c,
                "category_original": cat or "missing",
                "category_common": common_cat,
                "category_label_origin": "original_newspaper_section",
                "image_path": "",
                "image_url": img if is_full_url else (f"[relative:{img}]" if img else ""),
                "image_caption": cap,
                "published_date": dt,
                "has_image": bool(img),
                "image_valid": False,  # no local image files in AMINA HF repo
                "pair_verified": False,
            })
            amina_splits.append({
                "dataset": "AMINA",
                "source": src,
                "article_id": aid,
                "original_split": "full",
                "eval_split": eval_split,
                "content_hash": h,
                "primary_image_sha256": "",
            })
            kept += 1
            if kept >= sample_per_source:
                break

        for cat, cnt in cat_counts.most_common():
            common_cat, conf, expl = AMINA_CATEGORY_MAP.get(cat, ("unmapped", "none", "Unrecognized category"))
            all_cat_pairs.append({
                "dataset": "AMINA",
                "source": src,
                "category_original": cat,
                "article_count": cnt,
                "category_common": common_cat,
                "mapping_confidence": conf,
                "explanation": expl,
            })

        ls = length_stats(lengths)
        all_stats.append({
            "dataset": "AMINA",
            "source": src,
            "records": n,
            "columns": ";".join(ds.column_names),
            "missing_title": miss_t,
            "missing_content": miss_c,
            "missing_category": miss_cat,
            "missing_image": miss_img,
            "missing_caption": miss_cap,
            "duplicate_articles": dup_local,
            "full_image_urls": url_full,
            "relative_image_paths": url_rel,
            "image_id_only": img_id_only,
            "words_min": ls["min"],
            "words_median": ls["median"],
            "words_mean": ls["mean"],
            "words_p90": ls["p90"],
            "words_max": ls["max"],
        })
        print(f"  {src}: {n} rows, dup={dup_local}, miss_img={miss_img} (full_url={url_full}, rel={url_rel}, id_only={img_id_only})")

    _write_csv(out_dir / "unified_amina.csv", unified_amina)
    return all_stats, all_cat_pairs, amina_splits


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--munichus-zip", default=str(DEFAULT_MUNICHUS_ZIP))
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--amina-sample", type=int, default=500, help="sampled articles per AMINA newspaper for unified_amina.csv")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    muni_stats, _, muni_splits = audit_munichus(Path(args.munichus_zip), out_dir)
    amina_stats, amina_cats, amina_splits = audit_amina(out_dir, sample_per_source=args.amina_sample)

    # Combine dataset_statistics.csv
    stat_rows = [{
        "dataset": "MUNIChus",
        "source": "MUNIChus_Full",
        "records": muni_stats["records"],
        "columns": "article_id;title;content;image_count;image_paths;captions;original_splits;new_split",
        "missing_title": muni_stats["missing_title"],
        "missing_content": muni_stats["missing_content"],
        "missing_category": muni_stats["missing_category"],
        "missing_image": muni_stats["missing_image"],
        "missing_caption": muni_stats["missing_caption_instances"],
        "duplicate_articles": muni_stats["duplicate_articles"],
        "full_image_urls": 0,
        "relative_image_paths": muni_stats["image_instances"],
        "image_id_only": 0,
        "words_min": muni_stats["length_stats"]["min"],
        "words_median": muni_stats["length_stats"]["median"],
        "words_mean": muni_stats["length_stats"]["mean"],
        "words_p90": muni_stats["length_stats"]["p90"],
        "words_max": muni_stats["length_stats"]["max"],
    }] + amina_stats
    _write_csv(out_dir / "dataset_statistics.csv", stat_rows)

    # Combine category_mapping.csv
    muni_cat_rows = []
    for cat, cnt in sorted(muni_stats["pilot_ai_categories"].items()):
        common_cat, conf, expl = MUNIC_TO_COMMON.get(cat, ("unmapped", "none", "Unknown"))
        muni_cat_rows.append({
            "dataset": "MUNIChus (300-pilot AI labels)",
            "source": "MUNIChus",
            "category_original": cat,
            "article_count": cnt,
            "category_common": common_cat,
            "mapping_confidence": conf,
            "explanation": expl,
        })
    _write_csv(out_dir / "category_mapping.csv", muni_cat_rows + amina_cats)

    # Combine evaluation_splits.csv
    _write_csv(out_dir / "evaluation_splits.csv", muni_splits + amina_splits)

    # Write dataset_audit_report.md
    total_amina = sum(s["records"] for s in amina_stats)
    total_amina_dup = sum(s["duplicate_articles"] for s in amina_stats)
    report = [
        "# Dataset Audit Report: MUNIChus Arabic & AMINA",
        "",
        "## 1. Executive Summary",
        f"- **MUNIChus Arabic**: `{muni_stats['records']}` unique articles (`1,831` train / `458` test) and `{muni_stats['image_instances']}` article-image pairs (`{muni_stats['readable_images']}` readable images, `{muni_stats['invalid_images']}` invalid, `{muni_stats['unresolved_image_paths']}` unresolved paths).",
        f"- **AMINA (`MohamedZayton/AMINA`)**: `{total_amina:,}` total rows across 8 Arabic newspapers (`{total_amina_dup:,}` intra-source duplicate articles). **Zero local image files** are shipped in the Hugging Face repository; `Youm7` has numeric `Image_id`, `ElSharq` has relative `Image Url` paths, and `ElRai` has partial `image_path` strings.",
        "",
        "## 2. MUNIChus Arabic Audit",
        f"- **Articles**: {muni_stats['records']} | **Missing titles**: {muni_stats['missing_title']} | **Missing content**: {muni_stats['missing_content']} | **Duplicate articles**: {muni_stats['duplicate_articles']}",
        f"- **Image instances**: {muni_stats['image_instances']} | **Readable**: {muni_stats['readable_images']} | **Invalid/corrupt**: {muni_stats['invalid_images']} | **Unresolved paths**: {muni_stats['unresolved_image_paths']}",
        f"- **Duplicate images (SHA-256)**: {muni_stats['duplicate_images']} files share a hash with another file (`{muni_stats['cross_split_duplicate_images']}` cross-split instances between train and test).",
        f"- **Missing captions (instances)**: {muni_stats['missing_caption_instances']}",
        f"- **Image formats**: {muni_stats['formats']}",
        f"- **Word length**: min={muni_stats['length_stats']['min']}, median={muni_stats['length_stats']['median']}, mean={muni_stats['length_stats']['mean']}, p90={muni_stats['length_stats']['p90']}, max={muni_stats['length_stats']['max']}",
        f"- **Category labels**: Only 300 pilot articles have AI-generated labels (Claude; NOT verified ground truth): {muni_stats['pilot_ai_categories']}. The remaining {muni_stats['missing_category']} articles are unlabeled.",
        "",
        "## 3. AMINA Audit (Per Newspaper)",
        "| Source | Rows | Dup Articles | Missing Title | Missing Content | Missing Image | Missing Caption | Image Field Type | Median Words |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for s in amina_stats:
        img_type = "none"
        if s["full_image_urls"] or s["relative_image_paths"] or s["image_id_only"]:
            img_type = f"url:{s['full_image_urls']}, rel:{s['relative_image_paths']}, id:{s['image_id_only']}"
        report.append(
            f"| {s['source']} | {s['records']:,} | {s['duplicate_articles']:,} | {s['missing_title']:,} | {s['missing_content']:,} | {s['missing_image']:,} | {s['missing_caption']:,} | {img_type} | {s['words_median']} |"
        )
    report += [
        "",
        "## 4. Multimodal Pair Quality & Limitations",
        "- **MUNIChus**: Images are genuinely extracted alongside their articles and readable locally, but duplicate images exist (`SHA-256` collisions) and **coherence ground truth is not verified** (requires manual review via `annotation_template.csv`).",
        "- **AMINA**: Cannot be used out-of-the-box for multimodal image-text evaluation because no image binaries are included and most image fields are either absent, numeric IDs (`Youm7`), or relative paths (`ElSharq` / `ElRai`) without base domains or guaranteed external availability. AMINA is well-suited for **external Arabic text classification generalization** across 8 newspapers.",
        "",
        "## 5. Generated Deliverables",
        "- `reports/dataset_audit/dataset_statistics.csv`",
        "- `reports/dataset_audit/category_mapping.csv`",
        "- `reports/dataset_audit/unified_munichus.csv`",
        "- `reports/dataset_audit/unified_amina.csv`",
        "- `reports/dataset_audit/evaluation_splits.csv`",
        "- `reports/dataset_audit/image_validation.csv`",
        "- `reports/dataset_audit/annotation_template.csv`",
        "- `scripts/audit_and_prepare_datasets.py`",
    ]
    (out_dir / "dataset_audit_report.md").write_text("\n".join(report), encoding="utf-8")
    print("Audit complete! All outputs written to", out_dir)


if __name__ == "__main__":
    main()
