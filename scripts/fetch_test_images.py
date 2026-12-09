"""Télécharge des images de test sous licence libre depuis Wikimedia Commons.

Usage (depuis la racine du projet, venv actif) :
    pip install requests
    python scripts/fetch_test_images.py                      # tout refaire (ÉCRASE sources.csv)
    python scripts/fetch_test_images.py --append --only medical --per 8
                                                              # complète un groupe sans rien écraser

--append : garde sources.csv et les images existantes, et ne télécharge que ce qui manque
           pour atteindre --per images dans chaque groupe visé (--only a,b,c).
Les images écartées avec scripts/reject_images.py ne sont jamais re-téléchargées.

IMPORTANT : une recherche automatique ne garantit pas le contenu de l'image (exemple vu :
des cabanes en pierre étiquetées "medical"). Après chaque téléchargement, REGARDE les images :
    python scripts/contact_sheet.py <groupe>
puis écarte les mauvaises avec scripts/reject_images.py.

Produit : data/test_images/<groupe>_<n>.jpg et data/test_images/sources.csv
(fichier, gold_category, title, url, license, author). Garde sources.csv pour le rapport.
"""
import argparse
import csv
import io
import re
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "mlci-student-project/1.0 (educational; contact: anfel.assabaa@univ-constantine2.dz)"}
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "test_images"
REJECTED_CSV = ROOT / "data" / "rejected.csv"
FIELDS = ["file", "gold_category", "title", "url", "license", "author"]

# groupe -> (catégorie gold, requêtes de recherche Commons)
GROUPS = {
    "sports":   ("sports",   ["FIFA World Cup 2018 match", "UEFA Champions League match", "athletics championship 2019"]),
    "finance":  ("finance",  ["stock exchange traders screens", "euro banknotes", "bank headquarters skyscraper"]),
    "medical":  ("medical",  ["doctor examining patient stethoscope", "paramedics ambulance emergency",
                              "hospital ward intensive care", "COVID-19 vaccination syringe",
                              "surgeons operating room", "hospital emergency department"]),
    "politics": ("politics", ["press conference president 2019", "summit leaders flags", "parliament session members"]),
    "religion": ("religion", ["Kaaba Mecca pilgrims", "mosque prayer Ramadan", "Quran recitation"]),
    "culture":  ("culture",  ["art exhibition museum visitors", "music festival concert crowd", "theatre performance stage"]),
    "tech":     ("tech",     ["smartphone technology", "robot laboratory", "data center servers"]),
    # images génériques : doivent donner "indéterminée" (le noir et blanc y est accepté)
    "generic_portrait": ("generic", ["portrait of a man headshot", "portrait of a woman headshot"]),
    "generic_logo":     ("generic", ["company logo svg png", "emblem logo"]),
    "generic_archive":  ("generic", ["old black and white photograph archive", "historical archive photograph"]),
}

OK_LICENSE = re.compile(r"^(CC[ -]|Public domain|PD)", re.I)


def mean_saturation(data: bytes) -> float:
    arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(np.float32)
    mx, mn = arr.max(axis=2), arr.min(axis=2)
    return float(((mx - mn) / (mx + 1e-6)).mean())


def clean(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html or "").strip()


def search(query: str, limit: int = 40) -> list[dict]:
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": limit,
        "prop": "imageinfo", "iiprop": "url|extmetadata|mime|size", "iiurlwidth": 800,
    }
    for attempt in range(3):
        r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return list(r.json().get("query", {}).get("pages", {}).values())
    return []


def download(url: str) -> bytes:
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.content


def series_key(title: str) -> str:
    """Clé de série : 'File:Nurses Week 2020 (3).jpg' -> 'nurses week'. Évite 5 images quasi identiques."""
    t = re.sub(r"^File:", "", title, flags=re.I)
    t = re.sub(r"\.\w+$", "", t)
    t = re.sub(r"[\d_()\-]+", " ", t).lower()
    return " ".join(t.split()[:3])


BAD_TITLE = re.compile(r"poster|infographic|logo|cartoon|drawing|diagram|stamp|banner|flyer|map\b", re.I)


def group_of(filename: str) -> str:
    return re.sub(r"_\d+$", "", Path(filename).stem)


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=8, help="images voulues par groupe")
    ap.add_argument("--only", default="", help="groupes visés, séparés par des virgules")
    ap.add_argument("--append", action="store_true", help="compléter sans écraser")
    args = ap.parse_args()

    only = [g.strip() for g in args.only.split(",") if g.strip()]
    unknown = [g for g in only if g not in GROUPS]
    if unknown:
        raise SystemExit(f"Groupes inconnus : {unknown}. Valides : {list(GROUPS)}")
    groups = {g: v for g, v in GROUPS.items() if not only or g in only}

    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_csv(OUT / "sources.csv") if args.append else []
    rejected = read_csv(REJECTED_CSV)
    rejected_titles = {r["title"] for r in rejected}
    seen_titles = {r["title"] for r in rows} | rejected_titles
    seen_series = {series_key(t) for t in seen_titles}
    used_numbers = {}
    for r in rows + rejected:
        m = re.search(r"_(\d+)\.jpg$", r["file"])
        if m:
            g = group_of(r["file"])
            used_numbers[g] = max(used_numbers.get(g, 0), int(m.group(1)))

    for group, (gold, queries) in groups.items():
        have = sum(1 for r in rows if group_of(r["file"]) == group)
        need = args.per - have
        if need <= 0:
            print(f"{group}: déjà {have} images, rien à faire")
            continue
        added = 0
        for q in queries:
            if added >= need:
                break
            time.sleep(1)
            for page in search(q):
                if added >= need:
                    break
                title = page.get("title", "")
                info = (page.get("imageinfo") or [{}])[0]
                meta = info.get("extmetadata", {})
                lic = clean(meta.get("LicenseShortName", {}).get("value", ""))
                if title in seen_titles or info.get("mime") != "image/jpeg" or not OK_LICENSE.match(lic):
                    continue
                if BAD_TITLE.search(title) or series_key(title) in seen_series:
                    continue
                url = info.get("thumburl") or info.get("url")
                if not url:
                    continue
                seen_titles.add(title)
                seen_series.add(series_key(title))
                try:
                    data = download(url)
                except requests.RequestException as e:
                    print(f"  ! échec {title}: {e}")
                    continue
                if gold != "generic" and mean_saturation(data) < 0.06:
                    print(f"  - {title[:50]} : noir et blanc, ignorée")
                    continue
                used_numbers[group] = used_numbers.get(group, 0) + 1
                name = f"{group}_{used_numbers[group]}.jpg"
                (OUT / name).write_bytes(data)
                rows.append({"file": name, "gold_category": gold, "title": title,
                             "url": info.get("descriptionurl", url), "license": lic,
                             "author": clean(meta.get("Artist", {}).get("value", ""))})
                added += 1
                print(f"OK  {name:24s} {lic:16s} {title[:60]}")
                time.sleep(1)
        if added < need:
            print(f"  ! {group}: seulement {added}/{need} images ajoutées")

    with open(OUT / "sources.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} images dans {OUT}\nSources et licences : {OUT / 'sources.csv'}")
    print("À FAIRE : python scripts/contact_sheet.py <groupe>  puis regarder les images.")


if __name__ == "__main__":
    main()
