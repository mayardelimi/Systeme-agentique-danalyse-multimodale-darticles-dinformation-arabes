"""Écarte des images après contrôle visuel (étiquette fausse, image inutilisable).

Usage (racine du projet, venv actif) :
    python scripts/reject_images.py medical_1 medical_2 medical_3 --reason "cabane en pierre, pas medical"

Pour chaque image : le fichier est déplacé dans data/rejected_images/, la ligne est retirée de
data/test_images/sources.csv et une ligne est ajoutée à data/rejected.csv (fichier, titre, motif).
Ce journal sert au rapport (combien d'étiquettes automatiques étaient fausses) et empêche le
téléchargement de reprendre la même image. Après un rejet, REFAIS : build_pairs, calibrations, évaluations.
"""
import argparse
import csv
import shutil
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "test_images"
REJ_DIR = ROOT / "data" / "rejected_images"
REJ_CSV = ROOT / "data" / "rejected.csv"
FIELDS = ["file", "gold_category", "title", "url", "license", "author"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="noms sans extension, ex. medical_1")
    ap.add_argument("--reason", default="étiquette fausse après contrôle visuel")
    args = ap.parse_args()

    with open(IMG_DIR / "sources.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = {n.removesuffix(".jpg") for n in args.names}
    keep, gone = [], []
    for r in rows:
        (gone if Path(r["file"]).stem in names else keep).append(r)
    missing = names - {Path(r["file"]).stem for r in gone}
    if missing:
        print(f"Introuvables dans sources.csv : {sorted(missing)}")

    REJ_DIR.mkdir(parents=True, exist_ok=True)
    new_log = not REJ_CSV.exists()
    with open(REJ_CSV, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["file", "gold_category", "title", "reason", "date"])
        for r in gone:
            src = IMG_DIR / r["file"]
            if src.exists():
                shutil.move(str(src), str(REJ_DIR / r["file"]))
            w.writerow([r["file"], r["gold_category"], r["title"], args.reason, date.today()])
            print(f"écartée : {r['file']}")

    with open(IMG_DIR / "sources.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)
    print(f"{len(gone)} image(s) écartée(s), {len(keep)} restantes. Journal : {REJ_CSV}")


if __name__ == "__main__":
    main()
