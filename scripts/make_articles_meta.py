
import csv, json, random
from collections import Counter
from pathlib import Path

root = Path.cwd()
src = root / "data" / "corpus.json"
if not src.exists():
    raise SystemExit(f"Introuvable : {src}\nDemande corpus.json à ta binôme et place-le dans data\\.")
raw = json.loads(src.read_text(encoding="utf-8"))
recs = raw["articles"] if isinstance(raw, dict) else raw
print(f"{len(recs)} articles dans le corpus")
print("Clés du premier article :", sorted(recs[0].keys()))
print("Sources :", Counter(str(r.get("source")) for r in recs).most_common(10))
print("Exemples de dates :", [r.get("date") for r in recs[:5]])
print("Dates manquantes :", sum(1 for r in recs if not r.get("date")))
print("Clé url présente :", any(r.get("url") for r in recs))

random.seed(0)
sample = random.sample(recs, min(100, len(recs)))
out = root / "data" / "articles_meta.csv"
with out.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["source", "date", "url", "title"])
    for r in sample:
        w.writerow([r.get("source") or "", r.get("date") or "", r.get("url") or "",
                    (r.get("title") or "").replace(";", ",").replace("\n", " ")])
print(f"Écrit {out} ({len(sample)} lignes)")
