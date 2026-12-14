"""Évalue le CLIP zero-shot sur data/test_images (d'après sources.csv).

Usage (racine du projet, venv actif) :
    python scripts/eval_zero_shot.py

Sortie : précision des 7 catégories, détection "generic" (précision/rappel) et
accuracy globale pour plusieurs valeurs du biais générique, puis le détail des
erreurs au meilleur biais. Fichier : eval/image_zero_shot.csv
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image.clip_engine import class_logits, decide  # noqa: E402

IMG_DIR = ROOT / "data" / "test_images"
OUT_CSV = ROOT / "eval" / "image_zero_shot.csv"
BIASES = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]


def main():
    with open(IMG_DIR / "sources.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("sources.csv est vide : lance d'abord fetch_test_images.py")
        return

    class_logits(str(IMG_DIR / rows[0]["file"]))  # chargement hors chronomètre
    data, times = [], []
    for r in rows:
        t0 = time.time()
        lg = class_logits(str(IMG_DIR / r["file"]))
        times.append((time.time() - t0) * 1000)
        data.append((r, lg))
    print(f"\n{len(data)} images, latence moyenne {sum(times) / len(times):.0f} ms\n")

    gold_gen = [r["gold_category"] == "generic" for r, _ in data]
    n_gen = sum(gold_gen)
    non_gen = [(r, lg) for r, lg in data if r["gold_category"] != "generic"]

    # 1) catégories seules, sur les images non génériques
    cat_ok = sum(decide(lg)["category"] == r["gold_category"] for r, lg in non_gen)
    print(f"Catégories (7 classes, images non génériques) : {cat_ok}/{len(non_gen)} = "
          f"{cat_ok / max(1, len(non_gen)):.1%}\n")

    # 2) balayage du biais
    print(f"{'biais':>6s} {'prec_gen':>9s} {'rappel_gen':>11s} {'acc_globale':>12s}")
    best = None
    for b in BIASES:
        tp = fp = fn = ok = 0
        for (r, lg), g in zip(data, gold_gen):
            d = decide(lg, b)
            tp += d["is_generic"] and g
            fp += d["is_generic"] and not g
            fn += (not d["is_generic"]) and g
            pred = "generic" if d["is_generic"] else d["category"]
            ok += pred == r["gold_category"]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        acc = ok / len(data)
        print(f"{b:6.1f} {prec:9.2f} {rec:11.2f} {acc:12.1%}")
        if best is None or acc > best[1]:
            best = (b, acc)
    print(f"\nMeilleur biais sur ces images : {best[0]} (acc globale {best[1]:.1%})")
    print(f"(images génériques dans l'échantillon : {n_gen})\n")

    # 3) erreurs au meilleur biais + export
    out_rows = []
    print("Erreurs au meilleur biais :")
    for r, lg in data:
        d = decide(lg, best[0])
        pred = "generic" if d["is_generic"] else d["category"]
        ok = pred == r["gold_category"]
        out_rows.append({"file": r["file"], "gold": r["gold_category"], "pred": pred,
                         "category": d["category"], "confidence": round(d["confidence"], 3),
                         "generic_prob": round(d["generic_prob"], 3), "ok": ok})
        if not ok:
            print(f"  {r['file']:24s} vrai={r['gold_category']:9s} prédit={pred:9s} "
                  f"(cat={d['category']} {d['confidence']:.2f}, generic={d['generic_prob']:.2f})")

    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nDétail enregistré dans {OUT_CSV}")


if __name__ == "__main__":
    main()
