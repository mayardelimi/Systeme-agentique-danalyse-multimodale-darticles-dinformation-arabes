"""Évaluation FINALE sur les photos de presse AMINA (data/amina_test). À LANCER UNE SEULE FOIS.

Usage (racine du projet, venv actif) :
    python scripts/eval_amina.py --yes

Entrées : data/amina_test/sources.csv (titre réel + rubrique du journal)
          data/amina_test/labels_visual.csv (ce que l'image montre vraiment, étiqueté AVANT l'évaluation)

Étiquette visuelle (visual_gold) : une des 7 catégories, generic (portrait sans contexte, logo),
ambiguous (plusieurs lectures raisonnables : exclue des scores) ou other (l'image ne montre aucun des
7 domaines : poulet grillé, papier toilette...).

Quatre mesures :
 1. catégorie visuelle (images dont visual_gold est une des 7 catégories) : juste / abstention (generic) / fausse ;
 2. détection generic (visual_gold = generic) : rappel, et taux d'abstention à tort sur les vraies catégories ;
 3. cohérence sur les paires PUBLIÉES (titre réel + sa photo), seuils figés ; le titre est classé par sa rubrique ;
 4. contrôle : la même image avec un titre de catégorie incompatible (échantillon fixe).
Le script refuse de se relancer si eval/amina_results.json existe (--force : à éviter).
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "server"))

from image import clip_engine  # noqa: E402
from image.analyze import analyze  # noqa: E402
from image.coherence import compute_score, decide, load_thresholds  # noqa: E402
from image.compat import CATEGORIES, is_compatible  # noqa: E402

DIR = ROOT / "data" / "amina_test"
RESULTS = ROOT / "eval" / "amina_results.json"
LEVELS = ["élevée", "indéterminée", "faible"]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(a, b):
    return "n/a" if not b else f"{a}/{b} = {a / b:.0%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not args.yes:
        print("Test final, seuils figés : relance avec --yes.")
        return
    if RESULTS.exists() and not args.force:
        print(f"{RESULTS} existe déjà : ce test a déjà été utilisé.")
        return
    th = load_thresholds()
    if not th["calibrated"]:
        print("Seuils non calibrés.")
        return

    src = {r["file"]: r for r in read(DIR / "sources.csv")}
    lab = {r["file"]: r for r in read(DIR / "labels_visual.csv")}
    missing = sorted(set(src) - set(lab))
    if missing:
        print(f"Images sans étiquette visuelle ({len(missing)}) : {missing[:10]}")
        return
    rows = []
    t_img = []
    for f, r in src.items():
        t0 = time.time()
        a = analyze(str(DIR / f))
        t_img.append((time.time() - t0) * 1000)
        rows.append({"file": f, "section": r["gold_category"], "title": r["title"], "url": r.get("url", ""),
                     "visual_gold": lab[f]["visual_gold"], "pred": a["visual_category"], "best": a["best_category"],
                     "conf": a["confidence"], "low_conf": a["low_confidence"], "is_generic": a["is_generic"],
                     "generic_source": a.get("generic_source") or "", "emb": clip_engine.embed_image(str(DIR / f))})
    print(f"{len(rows)} images, {len(rows)} titres réels, seuils : {th}\n")

    # 1. catégorie visuelle
    cats = [r for r in rows if r["visual_gold"] in CATEGORIES]
    ok = sum(r["pred"] == r["visual_gold"] for r in cats)
    abst = sum(r["pred"] == "generic" for r in cats)
    wrong = len(cats) - ok - abst
    print(f"1. CATÉGORIE VISUELLE ({len(cats)} images dont le contenu est une des 7 catégories)")
    print(f"   justes {pct(ok, len(cats))} | abstentions (generic) {pct(abst, len(cats))} | fausses {pct(wrong, len(cats))}")
    print(f"   exactitude sur les images où le système répond : {pct(ok, ok + wrong)}")
    for r in cats:
        if r["pred"] != r["visual_gold"]:
            print(f"   - {r['file']:16s} vrai={r['visual_gold']:9s} prédit={r['pred']:9s} (meilleure={r['best']}, conf {r['conf']:.2f})")

    # 2. generic
    gen = [r for r in rows if r["visual_gold"] == "generic"]
    gok = sum(r["pred"] == "generic" for r in gen)
    print(f"\n2. DÉTECTION GENERIC (portraits sans contexte, logos)")
    print(f"   rappel {pct(gok, len(gen))}   |   abstention à tort sur vraies catégories {pct(abst, len(cats))}")
    for r in gen:
        if r["pred"] != "generic":
            print(f"   - {r['file']:16s} manqué, prédit={r['pred']} (conf {r['conf']:.2f})")

    # 3. cohérence sur paires publiées
    uniq = sorted({r["title"] for r in rows})
    txt = dict(zip(uniq, clip_engine.embed_texts(uniq)))
    by_group = defaultdict(Counter)
    for r in rows:
        r["score"] = round(float(compute_score(r["emb"], txt[r["title"]], th["score_mode"])), 4)
        r["level"], r["rule"] = decide(r["section"], r["pred"], r["score"], th["lo"], th["hi"])
        if r["visual_gold"] in CATEGORIES:
            g = "visuel compatible avec la rubrique" if is_compatible(r["section"], r["visual_gold"]) \
                else "visuel d'une autre catégorie (décalage éditorial)"
        else:
            g = {"generic": "image générique", "ambiguous": "ambiguë", "other": "hors des 7 domaines"}[r["visual_gold"]]
        r["group"] = g
        by_group[g][r["level"]] += 1
    print("\n3. COHÉRENCE sur les paires PUBLIÉES (titre réel + sa photo, titre classé par sa rubrique)")
    for g, c in by_group.items():
        n = sum(c.values())
        print(f"   {g:52s} n={n:2d}  " + "  ".join(f"{lv}={c.get(lv, 0)}" for lv in LEVELS))
    comp = [r for r in rows if r["group"] == "visuel compatible avec la rubrique"]
    fa = sum(r["level"] == "faible" for r in comp)
    hi = sum(r["level"] == "élevée" for r in comp)
    print(f"   -> sur les vraies paires cohérentes : fausses alertes {pct(fa, len(comp))}, « élevée » {pct(hi, len(comp))}")
    gg = [r for r in rows if r["group"] == "image générique"]
    print(f"   -> images génériques classées « indéterminée » : {pct(sum(r['level'] == 'indéterminée' for r in gg), len(gg))}")
    for r in comp:
        if r["level"] == "faible":
            print(f"      fausse alerte {r['file']:16s} {r['pred']:9s} score {r['score']:+.2f} (règle {r['rule']})  {r['title'][:40]}")

    # 4. contrôle : titres incompatibles
    rnd = random.Random(11)
    by_cat_titles = defaultdict(list)
    for r in rows:
        by_cat_titles[r["section"]].append(r["title"])
    ctrl = Counter()
    ctrl_rows = []
    for r in rows:
        if r["visual_gold"] not in CATEGORIES:
            continue
        pool = [c for c in CATEGORIES if c in by_cat_titles and not is_compatible(c, r["visual_gold"])]
        for c in rnd.sample(pool, min(2, len(pool))):
            t = rnd.choice(by_cat_titles[c])
            if t not in txt:
                txt[t] = clip_engine.embed_texts([t])[0]
            s = float(compute_score(r["emb"], txt[t], th["score_mode"]))
            lv, _ = decide(c, r["pred"], s, th["lo"], th["hi"])
            ctrl[lv] += 1
            ctrl_rows.append({"file": r["file"], "title_category": c, "title": t, "score": round(s, 4), "level": lv})
    print(f"\n4. CONTRÔLE : même image + titre d'une catégorie incompatible  -> "
          + "  ".join(f"{lv}={ctrl.get(lv, 0)}" for lv in LEVELS))
    print("   (la table suffit à les détecter : ce n'est pas une mesure de CLIP)")
    n_hi = hi + ctrl.get("élevée", 0)
    print(f"   « élevée » sur paires publiées compatibles + contrôles : précision {pct(hi, n_hi)}")
    print(f"\nanalyze_image : {sum(t_img) / len(t_img):.0f} ms par image en moyenne")

    RESULTS.parent.mkdir(exist_ok=True)
    out = {"date": datetime.now().isoformat(timespec="seconds"), "n_images": len(rows),
           "n_visual_cat": len(cats), "visual_correct": ok, "visual_abstain": abst, "visual_wrong": wrong,
           "generic_n": len(gen), "generic_found": gok,
           "published_compatible_n": len(comp), "false_alerts": fa, "elevee": hi,
           "control": dict(ctrl), "groups": {g: dict(c) for g, c in by_group.items()},
           "thresholds": {"lo": None if th["lo"] == float("-inf") else th["lo"], "hi": th["hi"], "mode": th["score_mode"]}}
    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(ROOT / "eval" / "amina_details.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "section", "visual_gold", "pred", "best", "conf", "low_conf", "is_generic",
                                          "generic_source", "group", "score", "level", "rule", "title", "url"],
                           extrasaction="ignore", delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"\nRésultats : {RESULTS}\nDétail : {ROOT / 'eval' / 'amina_details.csv'}")


if __name__ == "__main__":
    main()
