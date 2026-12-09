"""Construit les paires texte-image dev/test à partir de data/test_images + titres.

Usage (racine du projet, venv actif) :
    python scripts/build_pairs.py
    python scripts/build_pairs.py --titles data/titles_seed.csv --test-frac 0.3

Entrées : data/test_images/sources.csv (file, gold_category, ...)
          data/titles_seed.csv (category, title)  <- à remplacer par de vrais titres SANAD/AMINA
Sorties : data/pairs_dev.csv et data/pairs_test.csv

Règles :
 - image générique              -> pair_type = generic   (attendu : indéterminée)
 - titre de la MÊME catégorie   -> coherent
 - catégorie INCOMPATIBLE       -> incoherent (échantillonné pour ~40 % du total)
 - catégorie voisine            -> ignorée (ambiguë, ni cohérente ni incohérente)
Dev et test ne partagent ni images ni titres ; le découpage est stratifié par sous-groupe. Les paires sont CONSTRUITES, pas
des articles réellement publiés : à dire dans le rapport.
"""
import argparse
import csv
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image.compat import is_compatible  # noqa: E402

SEED = 42


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def split_items(items, test_frac):
    """Dernier(s) élément(s) -> test. Déterministe."""
    n_test = max(1, math.ceil(len(items) * test_frac)) if len(items) > 1 else 0
    return items[: len(items) - n_test], items[len(items) - n_test:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", default=str(ROOT / "data" / "titles_seed.csv"))
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--incoherent-share", type=float, default=0.4)
    ap.add_argument("--generic-titles", type=int, default=6, help="titres par image générique")
    args = ap.parse_args()
    rnd = random.Random(SEED)

    images = read_csv(ROOT / "data" / "test_images" / "sources.csv")
    titles = read_csv(args.titles)

    # Découpage STRATIFIÉ par sous-groupe (ex. generic_portrait, generic_logo...) : sinon les
    # sous-groupes génériques, triés par ordre alphabétique, finissent tous dans le même split.
    imgs_by_group, titles_by_cat = defaultdict(list), defaultdict(list)
    for r in images:
        group = re.sub(r"_\d+$", "", Path(r["file"]).stem)
        imgs_by_group[(r["gold_category"], group)].append(r["file"])
    for r in titles:
        titles_by_cat[r["category"]].append(r["title"])

    split_imgs, split_titles = {"dev": defaultdict(list), "test": defaultdict(list)}, {"dev": [], "test": []}
    for (cat, group), files in imgs_by_group.items():
        dev, test = split_items(sorted(files), args.test_frac)
        split_imgs["dev"][cat] += dev
        split_imgs["test"][cat] += test
    for cat, ts in titles_by_cat.items():
        dev, test = split_items(ts, args.test_frac)
        split_titles["dev"] += [(cat, t) for t in dev]
        split_titles["test"] += [(cat, t) for t in test]

    for split in ("dev", "test"):
        rows = []
        for img_cat, files in split_imgs[split].items():
            for img in files:
                pool = split_titles[split]
                if img_cat == "generic":
                    for cat, t in rnd.sample(pool, min(args.generic_titles, len(pool))):
                        rows.append((img, img_cat, t, cat, "generic"))
                    continue
                coh = [(c, t) for c, t in pool if c == img_cat]
                inc = [(c, t) for c, t in pool if not is_compatible(c, img_cat)]
                n_inc = round(len(coh) * args.incoherent_share / (1 - args.incoherent_share))
                inc = rnd.sample(inc, min(n_inc, len(inc)))
                rows += [(img, img_cat, t, c, "coherent") for c, t in coh]
                rows += [(img, img_cat, t, c, "incoherent") for c, t in inc]
        out = ROOT / "data" / f"pairs_{split}.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["image_file", "image_gold", "title", "title_category", "pair_type"])
            w.writerows(rows)
        kinds = defaultdict(int)
        for r in rows:
            kinds[r[4]] += 1
        n_img = sum(len(v) for v in split_imgs[split].values())
        print(f"{split}: {len(rows)} paires, {n_img} images, {len(split_titles[split])} titres -> {out}  {dict(kinds)}")


if __name__ == "__main__":
    main()
