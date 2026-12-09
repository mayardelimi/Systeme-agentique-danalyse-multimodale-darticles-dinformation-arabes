"""Applique les étiquettes humaines (c / i / ?) de data/pairs_hard.csv, par id.

Usage (racine du projet) :
    python scripts/apply_labels.py

Étiquetage fait par Claude en regardant les images et les titres, SANS les scores du système.
Règle : c = une rédaction pourrait raisonnablement illustrer ce titre avec cette image ;
        i = l'image est clairement sur autre chose ; ? = vrai doute (paire ignorée).
Une copie de l'ancien fichier est gardée : data/pairs_hard_avant_relabel.csv
"""
import csv
import shutil
from pathlib import Path

ROOT = Path.cwd()  # lancer depuis la racine du projet
SRC = ROOT / "data" / "pairs_hard.csv"

LABELS = {
    1: "c", 2: "i", 3: "i", 4: "i", 5: "i", 6: "i", 7: "c", 8: "i", 9: "c", 10: "c",
    11: "i", 12: "i", 13: "c", 14: "c", 15: "i", 16: "?", 17: "i", 18: "c", 19: "c", 20: "c",
    21: "i", 22: "i", 23: "c", 24: "c", 25: "c", 26: "i", 27: "?", 28: "i", 29: "i", 30: "i",
    31: "c", 32: "i", 33: "c", 34: "c", 35: "i", 36: "i", 37: "i", 38: "i", 39: "i", 40: "i",
    41: "?", 42: "i", 43: "?", 44: "i", 45: "i",
}


def main():
    if not SRC.exists():
        raise SystemExit(f"{SRC} introuvable : lance la commande depuis la racine du projet (le dossier qui contient data et scripts).")
    with open(SRC, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    header = [h.strip() for h in rows[0]]
    n = len(header)
    ci, li = header.index("id"), header.index("human_label")
    body = [r[:n] + [""] * (n - len(r)) for r in rows[1:] if any(c.strip() for c in r)]
    ids = {int(r[ci]) for r in body}
    if ids != set(LABELS):
        raise SystemExit(f"Les ids du fichier ({len(ids)}) ne correspondent pas aux 45 étiquettes prévues : "
                         f"manquants {sorted(set(LABELS) - ids)}, en trop {sorted(ids - set(LABELS))}. "
                         "Fichier non modifié (pairs_hard.csv a-t-il été régénéré ?).")
    bak = ROOT / "data" / "pairs_hard_avant_relabel.csv"
    if not bak.exists():
        shutil.copyfile(SRC, bak)
    changed = 0
    for r in body:
        new = LABELS[int(r[ci])]
        changed += r[li].strip().lower() != new
        r[li] = new
    with open(SRC, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows(body)
    from collections import Counter
    print(f"{changed} étiquettes modifiées. Total : {dict(Counter(LABELS.values()))}")
    print("Ancien fichier gardé dans data/pairs_hard_avant_relabel.csv")
    print("Ensuite : python scripts/eval_hard_pairs.py")


if __name__ == "__main__":
    main()
