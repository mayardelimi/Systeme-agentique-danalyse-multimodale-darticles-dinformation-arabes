"""Construit data/corpus.json (+ data/images/) à partir de la collection AMINA.

Usage (depuis la racine du projet) :
    python scripts/build_corpus.py            # 8 articles par catégorie
    python scripts/build_corpus.py --per-cat 10 --repo <id_du_dataset_hf>

Pour chaque catégorie on tire des articles avec image (graine différente du test
final ; les titres déjà utilisés dans data/amina_test/sources.csv sont exclus),
on télécharge l'image et on écrit un corpus au format attendu par get_article :
id, title, text, source, date, image_path (relatif à data/), category, image_url.
Les images ne doivent pas être redistribuées (aucune licence indiquée).
"""
import argparse, csv, html, io, json, re, sys, time
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from PIL import Image

SHARQ = "https://www.al-sharq.com"
UA = {"User-Agent": "Mozilla/5.0 (research project; contact: student)"}
# catégorie -> (fichier, source, filtre de mots-clés sur le titre ou None)
SOURCES = {
    "sports":   ("ElSharq/sport.csv", "ElSharq", None),
    "finance":  ("ElSharq/economy.csv", "ElSharq", None),
    "tech":     ("ElSharq/technology.csv", "ElSharq", None),
    "culture":  ("ElSharq/culture-arts.csv", "ElSharq", None),
    "politics": ("ElSharq/arabic-internaional.csv", "ElSharq", None),
    "medical":  ("ElRai/health-beauty.csv", "ElRai",
                 ["مستشفى", "طبيب", "الصحة", "مرض", "علاج", "دواء", "فيروس", "سرطان", "لقاح"]),
    "religion": ("ElSharq/mix.csv", "ElSharq",
                 ["المسجد", "الحرم", "الإسلام", "رمضان", "الحج", "القرآن", "الأذان", "الإفتاء", "الصلاة", "العمرة"]),
}
COLS = {  # nom des colonnes selon la source
    "ElSharq": dict(title="Title", text="Body", img="Image Url", date="Date"),
    "ElRai":   dict(title="title", text="content", img="image_path", date="publishing_date"),
}


def find_repo(root: Path):
    f = root / "scripts" / "fetch_amina_test.py"
    if f.exists():
        m = re.search(r"""["']([\w.-]+/[\w.-]*amina[\w.-]*)["']""", f.read_text(encoding="utf-8"), re.I)
        if m:
            return m.group(1)
    return None


def iso_date(v):
    """Lit AAAA-MM-JJ (avec ou sans heure) ou JJ/MM/AAAA ; sinon chaîne vide."""
    from datetime import date
    s = str(v).strip()
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.search(r"(\d{1,2})[-/](\d{1,2})[-/](\d{4})", s)
        if not m:
            return ""
        d, mo, y = map(int, m.groups())
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return ""


def abs_url(u, source):
    u = str(u).strip()
    if u.startswith("http"):
        return u
    return (SHARQ if source == "ElSharq" else "") + u if u.startswith("/") else ""


def download(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        r = requests.get(url, headers=UA, timeout=20)
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)); im.load()
        if min(im.size) < 200:
            return False
        im.convert("RGB").save(dest, "JPEG", quality=90)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cat", type=int, default=8)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--repo-type", default="dataset")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nrows", type=int, default=6000)
    a = ap.parse_args()
    root = Path.cwd()
    repo = a.repo or find_repo(root)
    if not repo:
        sys.exit("Dépôt Hugging Face introuvable : ajoute --repo <id> (voir fetch_amina_test.py).")
    out_img = root / "data" / "images"; out_img.mkdir(parents=True, exist_ok=True)
    used = set()
    src = root / "data" / "amina_test" / "sources.csv"
    if src.exists():
        with src.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f, delimiter=";"):
                used.add(html.unescape(r.get("title", "")).strip())
    corpus, n = [], 0
    for cat, (fname, source, kws) in SOURCES.items():
        print(f"\n== {cat} ({fname})")
        path = hf_hub_download(repo, fname, repo_type=a.repo_type)
        c = COLS[source]
        df = pd.read_csv(path, nrows=a.nrows)
        df = df.dropna(subset=[c["title"], c["text"], c["img"]])
        df["_t"] = df[c["title"]].map(lambda s: html.unescape(str(s)).strip())
        if kws:
            df = df[df["_t"].map(lambda t: any(k in t for k in kws))]
        df = df[~df["_t"].isin(used) & (df[c["text"]].astype(str).str.len() > 300)]
        df = df.sample(frac=1, random_state=a.seed)
        got = 0
        for _, r in df.iterrows():
            if got >= a.per_cat:
                break
            url = abs_url(r[c["img"]], source)
            if not url:
                continue
            aid = f"amina_{cat}_{got + 1:03d}"
            if not download(url, out_img / f"{aid}.jpg"):
                continue
            if got < 2:
                print(f"   date brute : {r[c['date']]!r} -> {iso_date(r[c['date']])}")
            corpus.append({
                "id": aid, "title": r["_t"],
                "text": html.unescape(str(r[c["text"]]))[:4000],
                "source": source, "date": iso_date(r[c["date"]]),
                "image_path": f"images/{aid}.jpg", "category": cat, "image_url": url,
            })
            got += 1; n += 1
            time.sleep(0.2)
        print(f"   {got}/{a.per_cat} articles avec image")
    (root / "data" / "corpus.json").write_text(
        json.dumps({"articles": corpus}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nÉcrit data/corpus.json : {n} articles ; images dans data/images/")
    print("Dates vides :", sum(1 for x in corpus if not x["date"]), "| exemples :", [x["date"] for x in corpus[:5]])


if __name__ == "__main__":
    main()
