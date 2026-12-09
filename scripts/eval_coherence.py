"""Évalue check_coherence sur data/pairs_test.csv. À LANCER UNE SEULE FOIS.

Usage (racine du projet, venv actif) :
    python scripts/eval_coherence.py --yes

Les seuils viennent de server/models/coherence_thresholds.json (calibrés sur le dev).
Deux évaluations côte à côte :
 - oracle     : la catégorie visuelle est celle de l'étiquette (isole la règle de cohérence) ;
 - bout en bout : la catégorie visuelle est prédite par analyze_image (le vrai système).
Le script refuse de se relancer tant que eval/coherence_test_results.json existe
(--force pour passer outre : à éviter, ce serait régler les seuils sur le test).
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image import clip_engine  # noqa: E402
from image.analyze import analyze  # noqa: E402
from image.coherence import compute_score, decide, load_thresholds  # noqa: E402

IMG_DIR = ROOT / "data" / "test_images"
RESULTS = ROOT / "eval" / "coherence_test_results.json"
LEVELS = ["élevée", "indéterminée", "faible"]


def metrics(rows, key):
    cnt = {t: Counter() for t in ("coherent", "incoherent", "generic")}
    for r in rows:
        cnt[r["pair_type"]][r[key]] += 1
    elev_tp, elev_n = cnt["coherent"]["élevée"], sum(c["élevée"] for c in cnt.values())
    alert_tp, alert_n = cnt["incoherent"]["faible"], sum(c["faible"] for c in cnt.values())
    n_coh, n_inc, n_gen = (sum(cnt[t].values()) for t in ("coherent", "incoherent", "generic"))
    m = {
        "counts": {t: dict(c) for t, c in cnt.items()},
        "elevee_precision": elev_tp / elev_n if elev_n else None,
        "elevee_rappel": elev_tp / n_coh if n_coh else None,
        "alerte_precision": alert_tp / alert_n if alert_n else None,
        "alerte_rappel": alert_tp / n_inc if n_inc else None,
        "fausses_alertes_coherentes": cnt["coherent"]["faible"] / n_coh if n_coh else None,
        "generic_indeterminee": cnt["generic"]["indéterminée"] / n_gen if n_gen else None,
    }
    return m


def fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="confirme que les seuils sont figés")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not args.yes:
        print("Ce script ne doit tourner qu'une fois, seuils figés. Relance avec --yes.")
        return
    if RESULTS.exists() and not args.force:
        print(f"{RESULTS} existe déjà : le test a déjà été utilisé. Ne règle pas les seuils dessus.")
        return
    th = load_thresholds()
    if not th["calibrated"]:
        print("Seuils non calibrés : lance d'abord scripts/calibrate_coherence.py")
        return

    with open(ROOT / "data" / "pairs_test.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} paires test, seuils : {th}")

    pred_cat, times = {}, []
    img_emb = {}
    for r in rows:
        img = r["image_file"]
        if img not in pred_cat:
            t0 = time.time()
            pred_cat[img] = analyze(str(IMG_DIR / img))["visual_category"]
            times.append((time.time() - t0) * 1000)
            img_emb[img] = clip_engine.embed_image(str(IMG_DIR / img))
    uniq = sorted({r["title"] for r in rows})
    txt = dict(zip(uniq, clip_engine.embed_texts(uniq)))

    for r in rows:
        s = compute_score(img_emb[r["image_file"]], txt[r["title"]], th["score_mode"])
        r["score"] = round(s, 4)
        r["visual_pred"] = pred_cat[r["image_file"]]
        r["oracle"], _ = decide(r["title_category"], r["image_gold"], s, th["lo"], th["hi"])
        r["e2e"], r["e2e_rule"] = decide(r["title_category"], r["visual_pred"], s, th["lo"], th["hi"])

    # précision de la catégorie visuelle sur les images du test
    imgs = {r["image_file"]: r["image_gold"] for r in rows}
    ok = sum(pred_cat[i] == g for i, g in imgs.items())
    print(f"\nCatégorie visuelle (images du test) : {ok}/{len(imgs)} = {ok / len(imgs):.1%}")

    out = {"date": datetime.now().isoformat(timespec="seconds"), "thresholds": {
        "lo": None if th["lo"] == float("-inf") else th["lo"], "hi": th["hi"], "score_mode": th["score_mode"]},
        "n_pairs": len(rows), "visual_accuracy": ok / len(imgs)}
    for key, name in (("oracle", "ORACLE (catégorie visuelle = étiquette)"), ("e2e", "BOUT EN BOUT (analyze_image)")):
        m = metrics(rows, key)
        out[key] = m
        print(f"\n=== {name} ===")
        for t, c in m["counts"].items():
            print(f"  paires {t:10s}: " + ", ".join(f"{lv}={c.get(lv, 0)}" for lv in LEVELS))
        print(f"  'élevée'   : précision {fmt(m['elevee_precision'])}  rappel {fmt(m['elevee_rappel'])}")
        print(f"  alerte     : précision {fmt(m['alerte_precision'])}  rappel {fmt(m['alerte_rappel'])}")
        print(f"  fausses alertes sur cohérentes : {fmt(m['fausses_alertes_coherentes'])}")
        print(f"  images génériques -> indéterminée : {fmt(m['generic_indeterminee'])}")

    print("\nErreurs bout en bout (cohérent jugé faible, incohérent jugé élevée/indéterminée) :")
    for r in rows:
        bad = (r["pair_type"] == "coherent" and r["e2e"] == "faible") or \
              (r["pair_type"] == "incoherent" and r["e2e"] != "faible") or \
              (r["pair_type"] == "generic" and r["e2e"] != "indéterminée")
        if bad:
            print(f"  {r['image_file']:22s} gold={r['image_gold']:9s} visuel={r['visual_pred']:9s} "
                  f"titre={r['title_category']:9s} -> {r['e2e']} ({r['e2e_rule']}, score {r['score']})")

    if times:
        print(f"\nanalyze_image : {sum(times) / len(times):.0f} ms par image en moyenne")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(ROOT / "eval" / "coherence_test_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["image_file", "image_gold", "visual_pred", "title", "title_category",
                                          "pair_type", "score", "oracle", "e2e", "e2e_rule"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nRésultats : {RESULTS}")


if __name__ == "__main__":
    main()
