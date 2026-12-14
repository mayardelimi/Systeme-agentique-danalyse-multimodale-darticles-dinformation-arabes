"""Télécharge un jeu de test FRAIS depuis AMINA : photos de presse + vrais titres + vraie rubrique.

Usage (racine du projet, venv actif) :
    pip install pandas requests pillow huggingface_hub
    python scripts/fetch_amina_test.py                 # 10 images par catégorie
    python scripts/fetch_amina_test.py --per 12 --sharq-base https://www.al-sharq.com

Ce que fait le script (le dataset fait 7,6 Go, on n'en lit que le DÉBUT de quelques CSV) :
  1. lit les ~8 premiers Mo de un ou deux CSV par catégorie (requête HTTP partielle) ;
  2. pour medical et religion, garde seulement les titres contenant des mots-clés (pas de rubrique dédiée) ;
  3. télécharge l'image de chaque article (liens relatifs d'ElSharq complétés par --sharq-base) ;
  4. écrit data/amina_test/<categorie>_<n>.jpg et data/amina_test/sources.csv.

IMPORTANT
 - Les images appartiennent aux journaux, AMINA n'indique aucune licence : usage d'ÉVALUATION seulement,
   ne les redistribue pas et ne les mets pas dans un dépôt public. Cite la source dans le rapport.
 - La catégorie vient de la RUBRIQUE du journal : elle est bruitée (une photo de politicien dans
   « économie »). C'est voulu : c'est le cas réel. Regarde quand même les images (contact_sheet) et note
   celles qui sont inutilisables SANS regarder les prédictions.
 - Ces images servent au test FINAL : ne règle aucun seuil dessus.
"""
import argparse
import csv
import html
import io
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_url
from PIL import Image

ROOT = Path.cwd()
REPO = "MohamedZayton/AMINA"
OUT = ROOT / "data" / "amina_test"
HEADERS = {"User-Agent": "Mozilla/5.0 (projet etudiant, evaluation scientifique)"}

MEDICAL_KW = ["مستشفى", "المستشفيات", "طبيب", "أطباء", "الأطباء", "علاج", "دواء", "مرض", "أمراض", "سرطان",
              "لقاح", "صحة", "الصحة", "جراحة", "فيروس", "عملية جراحية", "مرضى"]
RELIGION_KW = ["رمضان", "الحج", "الحجاج", "مسجد", "المسجد", "المساجد", "القرآن", "الإسلام", "الإسلامي", "العمرة",
               "المصلين", "الأذان", "الأضحى", "الفطر", "الكعبة", "المسلمين", "الأوقاف", "الإفتاء", "الشيخ"]

# catégorie -> liste de (fichier du dataset, mots-clés ou None, base d'URL des images)
SOURCES = {
    "sports":   [("ElSharq/sport.csv", None, "sharq")],
    "finance":  [("ElSharq/economy.csv", None, "sharq")],
    "tech":     [("ElSharq/technology.csv", None, "sharq")],
    "culture":  [("ElSharq/culture-arts.csv", None, "sharq")],
    "politics": [("ElSharq/arabic-internaional.csv", None, "sharq")],
    "medical":  [("ElRai/health-beauty.csv", MEDICAL_KW, "")],
    "religion": [("ElSharq/mix.csv", RELIGION_KW, "sharq"), ("ElRai/mix.csv", RELIGION_KW, "")],
}


def load_prefix_csv(text: str) -> pd.DataFrame:
    """Lit un CSV tronqué : on enlève la dernière ligne partielle jusqu'à ce que ça se lise."""
    for _ in range(60):
        try:
            return pd.read_csv(io.StringIO(text), engine="python", on_bad_lines="skip")
        except Exception:  # noqa: BLE001
            cut = text.rfind("\n")
            if cut <= 0:
                break
            text = text[:cut]
    return pd.DataFrame()


def fetch_prefix(filename: str, mb: float) -> pd.DataFrame:
    url = hf_hub_url(REPO, filename, repo_type="dataset")
    r = requests.get(url, headers={**HEADERS, "Range": f"bytes=0-{int(mb * 1e6)}"}, timeout=60)
    r.raise_for_status()
    return load_prefix_csv(r.content.decode("utf-8", errors="ignore"))


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    img = next((c for c in ("image url", "image_path", "image") if c in df.columns), None)
    cls = next((c for c in ("class", "category") if c in df.columns), None)
    if img is None or "title" not in df.columns:
        return pd.DataFrame()
    out = pd.DataFrame({"title": df["title"], "image": df[img], "klass": df[cls] if cls else ""})
    out = out.dropna(subset=["title", "image"])
    out["title"] = out["title"].astype(str).map(lambda t: html.unescape(t).strip())
    out["image"] = out["image"].astype(str).str.strip()
    return out[(out["title"].str.len() > 15) & (out["image"].str.len() > 5)].drop_duplicates("title")


def full_url(img: str, kind: str, sharq_base: str) -> str:
    if img.startswith("http"):
        return img
    return (sharq_base.rstrip("/") if kind == "sharq" else "") + (img if img.startswith("/") else "/" + img)


def download_image(url: str):
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    if len(r.content) > 12_000_000:
        raise ValueError("trop lourde")
    im = Image.open(io.BytesIO(r.content))
    im.load()
    if min(im.size) < 200 or im.size[0] * im.size[1] < 120_000:
        raise ValueError(f"trop petite {im.size}")
    im = im.convert("RGB")
    im.thumbnail((1024, 1024))
    return im


def contact_sheets(rows):
    """Une planche par catégorie, SANS prédiction (pour juger les images sans être influencé)."""
    from PIL import ImageDraw, ImageFont
    out_dir = ROOT / "eval"
    out_dir.mkdir(exist_ok=True)
    tw, th, cap, cols = 340, 260, 30, 4
    try:
        fnt = ImageFont.load_default(size=16)
    except TypeError:
        fnt = ImageFont.load_default()
    for cat in sorted({r["gold_category"] for r in rows}):
        items = [r for r in rows if r["gold_category"] == cat]
        n_rows = (len(items) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, n_rows * (th + cap)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(items):
            im = Image.open(OUT / r["file"])
            im.thumbnail((tw - 8, th - 8))
            x, y = (i % cols) * tw, (i // cols) * (th + cap)
            sheet.paste(im, (x + 4, y + 4))
            d.text((x + 6, y + th), r["file"].replace(".jpg", ""), fill="black", font=fnt)
        p = out_dir / f"amina_contact_{cat}.jpg"
        sheet.save(p, quality=88)
        print(f"  planche : {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--mb", type=float, default=8.0, help="Mo lus au début de chaque CSV")
    ap.add_argument("--tries", type=int, default=80, help="téléchargements essayés au maximum par catégorie")
    ap.add_argument("--sharq-base", default="https://www.al-sharq.com")
    ap.add_argument("--only", default="", help="catégories séparées par des virgules")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    only = {c.strip() for c in args.only.split(",") if c.strip()}
    rnd = random.Random(2024)

    src_csv = OUT / "sources.csv"
    rows = []
    if src_csv.exists():
        with open(src_csv, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    seen_titles = {r["title"] for r in rows}
    fields = ["file", "gold_category", "title", "section", "source_file", "url"]

    for cat, srcs in SOURCES.items():
        if only and cat not in only:
            continue
        have = sum(r["gold_category"] == cat for r in rows)
        need = args.per - have
        if need <= 0:
            continue
        print(f"\n== {cat} : {have} déjà, {need} à trouver")
        cands = []
        for filename, kw, kind in srcs:
            try:
                df = normalize(fetch_prefix(filename, args.mb))
            except Exception as e:  # noqa: BLE001
                print(f"  ! lecture impossible de {filename} : {e}")
                continue
            if kw:
                df = df[df["title"].map(lambda t: any(k in t for k in kw))]
            print(f"  {filename}: {len(df)} articles candidats avec image")
            cands += [(r.title, r.klass, full_url(r.image, kind, args.sharq_base), filename) for r in df.itertuples()]
        rnd.shuffle(cands)
        added = tried = fails = 0
        for title, klass, url, filename in cands:
            if added >= need or tried >= args.tries:
                break
            if title in seen_titles:
                continue
            tried += 1
            try:
                im = download_image(url)
            except Exception as e:  # noqa: BLE001
                fails += 1
                if fails <= 3:
                    print(f"  - échec {url[:70]} : {str(e)[:60]}")
                time.sleep(0.3)
                continue
            n = max([int(re.search(r"_(\d+)\.jpg$", r["file"]).group(1)) for r in rows if r["gold_category"] == cat] + [0]) + 1
            name = f"{cat}_{n}.jpg"
            im.save(OUT / name, quality=90)
            rows.append({"file": name, "gold_category": cat, "title": title, "section": klass,
                         "source_file": filename, "url": url})
            seen_titles.add(title)
            added += 1
            print(f"  OK {name:14s} {title[:60]}")
            time.sleep(0.5)
        if added < need:
            print(f"  ⚠ seulement {added}/{need} trouvées ({fails} échecs sur {tried} essais). "
                  "Si tout échoue : vérifie --sharq-base (ouvre un lien dans le navigateur).")

    with open(src_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} images dans {OUT}\nSources : {src_csv}")
    contact_sheets(rows)
    print("Étape suivante : envoie-moi les planches eval/amina_contact_*.jpg (je les regarde AVANT toute évaluation).")


if __name__ == "__main__":
    main()
