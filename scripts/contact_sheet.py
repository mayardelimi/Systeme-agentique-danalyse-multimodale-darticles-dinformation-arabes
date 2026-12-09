"""Planche-contact : toutes les images d'un groupe sur une seule image, avec la prédiction.

Usage (racine du projet, venv actif) :
    python scripts/contact_sheet.py medical
    python scripts/contact_sheet.py            # un fichier par groupe

Écrit eval/contact_<groupe>.jpg. Sert à VÉRIFIER LES ÉTIQUETTES à l'œil (une image
téléchargée automatiquement n'est pas toujours ce que la requête annonce) : un
tableau de médecin n'est pas une photo "medical". Utilise eval/image_tool_eval.csv
(écrit par eval_image_tool.py) pour afficher la catégorie prédite.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "test_images"
OUT_DIR = ROOT / "eval"
TILE_W, TILE_H, CAP_H, COLS = 340, 260, 44, 4


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # Pillow ancien
        return ImageFont.load_default()


def main():
    wanted = sys.argv[1] if len(sys.argv) > 1 else None
    pred = {}
    ev = OUT_DIR / "image_tool_eval.csv"
    if ev.exists():
        with open(ev, encoding="utf-8-sig") as f:
            pred = {r["file"]: r for r in csv.DictReader(f)}

    groups = defaultdict(list)
    for p in sorted(IMG_DIR.glob("*.jpg")):
        groups[re.sub(r"_\d+$", "", p.stem)].append(p)
    if wanted:
        groups = {g: v for g, v in groups.items() if g == wanted}
        if not groups:
            print(f"Groupe '{wanted}' introuvable. Groupes : sports, finance, medical, politics, "
                  "religion, culture, tech, generic_portrait, generic_logo, generic_archive")
            return

    OUT_DIR.mkdir(exist_ok=True)
    f_small = font(19)
    for g, files in groups.items():
        rows = (len(files) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * TILE_W, rows * (TILE_H + CAP_H)), "white")
        d = ImageDraw.Draw(sheet)
        for i, p in enumerate(files):
            x, y = (i % COLS) * TILE_W, (i // COLS) * (TILE_H + CAP_H)
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    im.thumbnail((TILE_W - 8, TILE_H - 8))
                    sheet.paste(im, (x + 4 + (TILE_W - 8 - im.width) // 2, y + 4))
            except Exception:
                d.text((x + 10, y + 10), "illisible", fill="red", font=f_small)
            r = pred.get(p.name)
            label = p.stem
            sub = ""
            if r:
                ok = r["ok"] == "True"
                sub = f"predit : {r['pred']}"
                color = (20, 120, 60) if ok else (190, 40, 40)
            else:
                color = (60, 60, 60)
            d.text((x + 8, y + TILE_H), label, fill=(0, 0, 0), font=f_small)
            d.text((x + 8, y + TILE_H + 21), sub, fill=color, font=f_small)
        out = OUT_DIR / f"contact_{g}.jpg"
        sheet.save(out, quality=88)
        print(f"{out}  ({len(files)} images)")


if __name__ == "__main__":
    main()
