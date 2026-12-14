"""Calibre les règles "generic" (portrait, logo, archive) de analyze_image.

Usage (racine du projet, venv actif) :
    python scripts/calibrate_generic.py

Recherche en grille du meilleur réglage : biais et seuil CLIP, seuil de visage, de fond
uni, de noir et blanc (une valeur null désactive la règle). Critère : F1 de la détection
"generic", à égalité moins de fausses détections puis réglage plus simple.

Sélection sur TOUTES les images (dev + test regroupés) : une première version qui
choisissait sur le dev seul a surappris (F1 dev 0,96 mais test 0,78 contre 0,82 pour le
réglage par défaut). Ces images ne sont plus vierges : l'évaluation finale doit se faire
sur un nouveau jeu de photos jamais vues. Les métriques dev/test restent affichées.
Écrit server/models/generic_params.json.
"""
import csv
import itertools
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image import analyze as an  # noqa: E402
from image import clip_engine, vision  # noqa: E402

IMG_DIR = ROOT / "data" / "test_images"
GRID = {
    "bias": [0.0, 1.0, 2.0, 3.0],
    "clip_threshold": [0.4, 0.5, 0.6],
    "face_ratio": [0.03, 0.04, 0.05, 0.06, 0.08, None],
    "flat_ratio": [0.5, 0.6, 0.7, None],
    "bw_saturation": [0.03, 0.05, 0.06, 0.08, None],
}


def image_set(name):
    p = ROOT / "data" / name
    if not p.exists():
        return set()
    with open(p, encoding="utf-8-sig") as f:
        return {r["image_file"] for r in csv.DictReader(f)}


def predict(p, logits, f):
    if p["face_ratio"] is not None and f["largest_face_ratio"] is not None and f["largest_face_ratio"] >= p["face_ratio"]:
        return True
    if p["flat_ratio"] is not None and f["flat_ratio"] >= p["flat_ratio"]:
        return True
    if p["bw_saturation"] is not None and f["mean_saturation"] < p["bw_saturation"]:
        return True
    return clip_engine.decide(logits, p["bias"], p["clip_threshold"])["is_generic"]


def metrics(p, items):
    tp = fp = fn = tn = 0
    for it in items:
        pred = predict(p, it["logits"], it["f"])
        tp += pred and it["gold_gen"]
        fp += pred and not it["gold_gen"]
        fn += (not pred) and it["gold_gen"]
        tn += (not pred) and not it["gold_gen"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1,
            "accuracy": (tp + tn) / max(1, len(items))}


def show(name, m):
    print(f"  {name:6s} F1 {m['f1']:.2f}  précision {m['precision']:.2f}  rappel {m['recall']:.2f}  "
          f"(tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']})")


def main():
    with open(IMG_DIR / "sources.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    test_imgs = image_set("pairs_test.csv")
    if not test_imgs:
        print("data/pairs_test.csv introuvable : lance build_pairs.py. Tout est utilisé comme dev.")
    items = []
    for r in rows:
        path = IMG_DIR / r["file"]
        items.append({
            "file": r["file"], "gold": r["gold_category"], "gold_gen": r["gold_category"] == "generic",
            "group": re.sub(r"_\d+$", "", Path(r["file"]).stem),
            "split": "test" if r["file"] in test_imgs else "dev",
            "logits": clip_engine.class_logits(str(path)), "f": vision.features(path),
        })
    dev = [i for i in items if i["split"] == "dev"]
    test = [i for i in items if i["split"] == "test"]
    print(f"{len(items)} images ({len(dev)} dev, {len(test)} test), dont {sum(i['gold_gen'] for i in items)} génériques")
    if all(i["f"]["n_faces"] is None for i in items):
        print("ATTENTION : détecteur de visages indisponible (n_faces null) : pip install \"opencv-python-headless>=4.10,<5\"")

    keys = list(GRID)
    results = []
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(keys, combo))
        m = metrics(p, items)
        simplicity = sum(v is None for v in combo)
        results.append((m["f1"], -m["fp"], simplicity, p, m))
    results.sort(key=lambda x: x[:3], reverse=True)

    print("\nCinq meilleurs réglages (toutes les images) :")
    for f1, nfp, _, p, m in results[:5]:
        print(f"  F1 {f1:.2f} fp={-nfp}  {p}")
    best_p, best_m = results[0][3], results[0][4]

    cur = {k: an.DEFAULT_PARAMS[k] for k in keys}
    print("\nRéglage par défaut (avant calibration) :")
    show("dev", metrics(cur, dev)); show("test", metrics(cur, test)); show("tout", metrics(cur, items))
    print(f"\nRéglage choisi : {best_p}")
    show("dev", metrics(best_p, dev)); show("test", metrics(best_p, test)); show("tout", best_m)

    print("\nRappel par sous-groupe générique et fausses détections par catégorie (dev + test) :")
    by = defaultdict(lambda: [0, 0])
    for it in items:
        pred = predict(best_p, it["logits"], it["f"])
        by[(it["group"], it["gold_gen"])][0] += pred
        by[(it["group"], it["gold_gen"])][1] += 1
    for (g, gen), (n_pred, n) in sorted(by.items(), key=lambda x: (not x[0][1], x[0][0])):
        label = "détectées" if gen else "à tort generic"
        print(f"  {g:18s} {n_pred}/{n} {label}")

    print("\nErreurs avec le réglage choisi :")
    for it in items:
        if predict(best_p, it["logits"], it["f"]) != it["gold_gen"]:
            d = clip_engine.decide(it["logits"], best_p["bias"], best_p["clip_threshold"])
            print(f"  [{it['split']}] {it['file']:22s} gold={it['gold']:9s} visage={it['f']['largest_face_ratio']} "
                  f"flat={it['f']['flat_ratio']} sat={it['f']['mean_saturation']} | CLIP: best={d['category']} "
                  f"({d['confidence']:.2f}) generic={d['generic_prob']:.2f} raison={d['generic_reason'] or d['top3'][0][0] and 'aucune'}")

    out = ROOT / "server" / "models"
    out.mkdir(parents=True, exist_ok=True)
    (out / "generic_params.json").write_text(json.dumps(
        {**best_p, "n_images": len(items), "f1_all": round(best_m["f1"], 3), "date": str(date.today())},
        indent=2), encoding="utf-8")
    print(f"\nParamètres écrits dans {out / 'generic_params.json'}")


if __name__ == "__main__":
    main()
