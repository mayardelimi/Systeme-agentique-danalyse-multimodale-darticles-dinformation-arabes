"""Évalue l'outil analyze_image COMPLET (CLIP + règles de vision) sur data/test_images.

Usage (racine du projet, venv actif) :
    python scripts/eval_image_tool.py

Affiche : précision des 7 catégories, détection "generic" (précision/rappel),
accuracy globale, matrice de confusion, latence, erreurs avec la SOURCE de la
décision (clip / face_detector / flat_background / grayscale).
Fichier : eval/image_tool_eval.csv
"""
import csv
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image.analyze import analyze  # noqa: E402

IMG_DIR = ROOT / "data" / "test_images"
OUT_CSV = ROOT / "eval" / "image_tool_eval.csv"


def main():
    with open(IMG_DIR / "sources.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("sources.csv est vide : lance d'abord fetch_test_images.py")
        return

    analyze(str(IMG_DIR / rows[0]["file"]))  # chargement des modèles hors chronomètre
    res, times = [], []
    for r in rows:
        t0 = time.time()
        a = analyze(str(IMG_DIR / r["file"]))
        times.append((time.time() - t0) * 1000)
        res.append({
            "file": r["file"], "gold": r["gold_category"], "pred": a["visual_category"],
            "best_category": a["best_category"], "confidence": a["confidence"],
            "is_generic": a["is_generic"], "generic_reason": a["generic_reason"],
            "generic_source": a["generic_source"], "n_faces": a["n_faces"],
            "ok": a["visual_category"] == r["gold_category"],
        })

    n = len(res)
    print(f"\n{n} images, latence moyenne {sum(times) / n:.0f} ms (p95 {sorted(times)[int(0.95 * (n - 1))]:.0f} ms)")
    if all(x["n_faces"] is None for x in res):
        print("ATTENTION : n_faces est null partout -> détecteur de visages indisponible "
              "(pip install opencv-python-headless)")

    non_gen = [x for x in res if x["gold"] != "generic"]
    cat_ok = sum(x["best_category"] == x["gold"] for x in non_gen)
    print(f"\nCatégories (images non génériques) : {cat_ok}/{len(non_gen)} = {cat_ok / max(1, len(non_gen)):.1%}")

    tp = sum(x["is_generic"] and x["gold"] == "generic" for x in res)
    fp = sum(x["is_generic"] and x["gold"] != "generic" for x in res)
    fn = sum((not x["is_generic"]) and x["gold"] == "generic" for x in res)
    print(f"Détection generic : précision {tp / max(1, tp + fp):.2f}  rappel {tp / max(1, tp + fn):.2f}  "
          f"(tp={tp} fp={fp} fn={fn})")
    ok = sum(x["ok"] for x in res)
    print(f"Accuracy globale : {ok}/{n} = {ok / n:.1%}")

    src = Counter(x["generic_source"] for x in res if x["is_generic"])
    print(f"Sources des décisions generic : {dict(src)}")

    labels = sorted({x["gold"] for x in res} | {x["pred"] for x in res})
    conf = defaultdict(Counter)
    for x in res:
        conf[x["gold"]][x["pred"]] += 1
    print("\nMatrice de confusion (lignes = vrai, colonnes = prédit)")
    print(" " * 10 + "".join(f"{lb[:8]:>9s}" for lb in labels))
    for g in labels:
        print(f"{g[:9]:10s}" + "".join(f"{conf[g][p]:9d}" for p in labels))

    print("\nErreurs :")
    for x in res:
        if not x["ok"]:
            print(f"  {x['file']:24s} vrai={x['gold']:9s} prédit={x['pred']:9s} "
                  f"best={x['best_category']} ({x['confidence']}) source={x['generic_source']} "
                  f"raison={x['generic_reason']} visages={x['n_faces']}")

    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    print(f"\nDétail enregistré dans {OUT_CSV}")


if __name__ == "__main__":
    main()
