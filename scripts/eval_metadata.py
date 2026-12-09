"""Évaluation de verify_metadata avec anomalies INSÉRÉES (construites, donc circulaires).

Usage : python scripts/eval_metadata.py data/articles_meta.csv
CSV attendu (séparateur ;) : source;date;url;title
Pour chaque article réel on mesure les faux positifs (métadonnées intactes),
puis on injecte 4 types d'anomalies et on mesure combien sont détectées.
Dans le rapport : dire que les anomalies sont construites ; le rappel mesure
seulement que les règles fonctionnent, pas la détection de vraies fraudes.
"""
import csv, sys, random
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "server"))
from metadata.verify import verify

REF = "2026-12-05"
OTHER = {"elsharq": "https://www.youm7.com/x", "elrai": "https://www.youm7.com/x",
         "youm7": "https://www.al-sharq.com/x"}

def run(rows):
    random.seed(0)
    clean_bad = sum(verify(r["source"], r["date"], r["url"], r["title"], None, REF)["verdict"] == "suspecte"
                    for r in rows)
    res = {}
    def rate(name, mut):
        hit = 0
        for r in rows:
            a = mut(dict(r))
            out = verify(a["source"], a["date"], a["url"], a["title"], None, REF)
            hit += out["verdict"] != "cohérente"
        res[name] = (hit, len(rows))
    rate("date_future", lambda a: {**a, "date": str(date(2026, 12, 5) + timedelta(days=random.randint(30, 900)))})
    rate("date_missing", lambda a: {**a, "date": ""})
    rate("source_url_mismatch", lambda a: {**a, "url": OTHER.get(a["source"].lower().replace(" ", ""), "https://www.youm7.com/x")})
    rate("future_year_title", lambda a: {**a, "title": (a["title"] or "") + " 2031"})
    print(f"Métadonnées réelles intactes marquées 'suspecte' : {clean_bad}/{len(rows)}")
    for k, (h, n) in res.items():
        print(f"{k:22s} détectées {h}/{n} ({h/n:.0%})")

if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
        run(list(csv.DictReader(f, delimiter=";")))
