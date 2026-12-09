"""Diagnostic de la détection "generic" : pourquoi une image est (ou n'est pas) générique.

Usage (racine du projet, venv actif) :
    python scripts/diagnose_generic.py

Affiche les images mal classées côté generic (generic prédit à tort, ou manqué) avec
toutes les mesures utiles, puis les statistiques de chaque mesure par sous-groupe
(portrait, logo, archive, catégories normales) pour choisir les seuils avec des chiffres.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image import analyze as an  # noqa: E402
from image import vision  # noqa: E402

IMG_DIR = ROOT / "data" / "test_images"


def stats(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return "n/a"
    return f"min {v[0]:.3f}  médiane {v[len(v) // 2]:.3f}  max {v[-1]:.3f}"


def main():
    with open(IMG_DIR / "sources.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"paramètres utilisés : {an.params()}\n")

    groups = defaultdict(lambda: defaultdict(list))
    bad = []
    no_face_detector = True
    for r in rows:
        p = str(IMG_DIR / r["file"])
        a = an.analyze(p)
        f = vision.features(Path(p))
        group = re.sub(r"_\d+$", "", Path(r["file"]).stem)
        no_face_detector &= f["n_faces"] is None
        for k in ("largest_face_ratio", "flat_ratio", "mean_saturation"):
            groups[group][k].append(f[k])
        groups[group]["clip_generic"].append(a["generic_prob_clip"])
        gold_gen = r["gold_category"] == "generic"
        if gold_gen != a["is_generic"]:
            bad.append((r["file"], r["gold_category"], a, f))

    if no_face_detector:
        print("ATTENTION : détecteur de visages indisponible (n_faces = null partout).")
        print("            -> pip install opencv-python-headless  puis relance.\n")

    print(f"{len(bad)} images mal classées côté 'generic' :")
    for name, gold, a, f in bad:
        sens = "generic prédit à tort" if a["is_generic"] else "generic manqué"
        print(f"  {name:22s} gold={gold:9s} {sens:22s} source={a['generic_source']} raison={a['generic_reason']} "
              f"best={a['best_category']}({a['confidence']}) clip_gen={a['generic_prob_clip']} "
              f"visages={f['n_faces']} face={f['largest_face_ratio']} flat={f['flat_ratio']} sat={f['mean_saturation']}")

    print("\nMesures par sous-groupe :")
    for g, m in sorted(groups.items()):
        print(f"\n  {g} ({len(m['flat_ratio'])} images)")
        print(f"    plus grand visage / image : {stats(m['largest_face_ratio'])}")
        print(f"    fond uni (flat_ratio)     : {stats(m['flat_ratio'])}")
        print(f"    saturation moyenne        : {stats(m['mean_saturation'])}")
        print(f"    prob. generic (CLIP)      : {stats(m['clip_generic'])}")


if __name__ == "__main__":
    main()
