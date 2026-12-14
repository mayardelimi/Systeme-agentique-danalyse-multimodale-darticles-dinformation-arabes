"""Évalue la règle de cohérence sur les paires difficiles étiquetées à la main (data/pairs_hard.csv).

Usage (racine du projet, venv actif) :
    python scripts/eval_hard_pairs.py

Compare trois variantes sur les MÊMES paires, avec les seuils figés de coherence_thresholds.json :
  A. table seule          : tout ce qui est compatible reste « indéterminée » ou « élevée » (lo désactivé)
  B. table + CLIP (lo/hi) : la règle actuelle
  C. CLIP seul            : sans table (pour voir ce que CLIP apporte)
Pour chaque variante : alertes (« faible ») sur les paires étiquetées incohérentes (rappel),
fausses alertes sur les cohérentes, précision des alertes, et précision de « élevée ».
Affiche aussi l'AUC du score CLIP contre ton étiquette humaine.

ATTENTION : ces paires sont peu nombreuses (~40) ; les chiffres ont une grosse marge d'erreur.
Utilise-les pour DÉCIDER de garder ou non lo, pas pour annoncer un taux précis.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image import clip_engine  # noqa: E402
from image.analyze import analyze  # noqa: E402
from image.coherence import compute_score, decide, load_thresholds  # noqa: E402

IMG_DIR = ROOT / "data" / "test_images"
NEG_INF = float("-inf")


def read_rows():
    with open(ROOT / "data" / "pairs_hard.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    for r in rows:
        r["human_label"] = (r.get("human_label") or "").strip().lower()
    missing = [r["id"] for r in rows if r["human_label"] not in ("c", "i", "?")]
    if missing:
        sys.exit(f"human_label manquant ou invalide (attendu c, i ou ?) pour les ids : {', '.join(missing[:20])}")
    return [r for r in rows if r["human_label"] != "?"], sum(r["human_label"] == "?" for r in rows)


def variant_stats(rows, key):
    n_c = sum(r["human_label"] == "c" for r in rows)
    n_i = sum(r["human_label"] == "i" for r in rows)
    flagged = [r for r in rows if r[key] == "faible"]
    tp = sum(r["human_label"] == "i" for r in flagged)
    high = [r for r in rows if r[key] == "élevée"]
    high_ok = sum(r["human_label"] == "c" for r in high)
    return {
        "alertes": len(flagged),
        "rappel_incoherent": tp / n_i if n_i else None,
        "precision_alerte": tp / len(flagged) if flagged else None,
        "fausses_alertes": (len(flagged) - tp) / n_c if n_c else None,
        "n_elevee": len(high),
        "precision_elevee": high_ok / len(high) if high else None,
    }


def fmt(x):
    return "n/a " if x is None else f"{x:.2f}"


def main():
    rows, n_amb = read_rows()
    th = load_thresholds()
    n_c = sum(r["human_label"] == "c" for r in rows)
    n_i = sum(r["human_label"] == "i" for r in rows)
    print(f"{len(rows)} paires utilisées ({n_c} cohérentes, {n_i} incohérentes), {n_amb} ambiguës ignorées")
    print(f"seuils : lo={th['lo']}  hi={th['hi']}  mode={th['score_mode']}\n")
    if n_c < 5 or n_i < 5:
        print("Trop peu de paires d'une des deux classes : les chiffres ne veulent rien dire. Étiquette plus de paires.")
        return

    cats, emb = {}, {}
    for r in rows:
        f = r["image_file"]
        if f not in cats:
            cats[f] = analyze(str(IMG_DIR / f))["visual_category"]
            emb[f] = clip_engine.embed_image(str(IMG_DIR / f))
    uniq = sorted({r["title"] for r in rows})
    txt = dict(zip(uniq, clip_engine.embed_texts(uniq)))

    for r in rows:
        s = compute_score(emb[r["image_file"]], txt[r["title"]], th["score_mode"])
        r["score"] = round(float(s), 4)
        r["visual_pred"] = cats[r["image_file"]]
        r["A"], _ = decide(r["title_category"], r["visual_pred"], s, NEG_INF, th["hi"])
        r["B"], r["B_rule"] = decide(r["title_category"], r["visual_pred"], s, th["lo"], th["hi"])
        r["C"] = "faible" if s < th["lo"] else ("élevée" if s >= th["hi"] else "indéterminée")

    names = {"A": "table seule (sans lo)", "B": "table + CLIP (règle actuelle)", "C": "CLIP seul (sans table)"}
    results = {}
    for k in "ABC":
        st = variant_stats(rows, k)
        results[k] = st
        print(f"{k}. {names[k]}")
        print(f"   alertes={st['alertes']}  rappel incohérentes={fmt(st['rappel_incoherent'])}  "
              f"précision alerte={fmt(st['precision_alerte'])}  fausses alertes/cohérentes={fmt(st['fausses_alertes'])}")
        print(f"   « élevée » : {st['n_elevee']} paires, précision {fmt(st['precision_elevee'])}")

    try:
        from sklearn.metrics import roc_auc_score
        y = [int(r["human_label"] == "c") for r in rows]
        print(f"\nAUC du score CLIP vs étiquette humaine : {roc_auc_score(y, [r['score'] for r in rows]):.2f}")
        for kind in sorted({r["kind"] for r in rows}):
            sub = [r for r in rows if r["kind"] == kind]
            ys = [int(r["human_label"] == "c") for r in sub]
            if 0 < sum(ys) < len(ys):
                print(f"   {kind:9s}: AUC {roc_auc_score(ys, [r['score'] for r in sub]):.2f}  ({len(sub)} paires)")
    except Exception as e:  # noqa: BLE001
        print(f"(AUC non calculée : {e})")

    a, b = results["A"], results["B"]
    gain = (b["rappel_incoherent"] or 0) - (a["rappel_incoherent"] or 0)
    cost = (b["fausses_alertes"] or 0) - (a["fausses_alertes"] or 0)
    print(f"\nApport de lo : rappel {gain:+.2f}, fausses alertes {cost:+.2f}")
    if gain <= 0.05 and cost > 0.05:
        print("=> lo n'apporte presque rien et ajoute des fausses alertes : le désactiver est justifié.")
    elif gain > 0.15 and cost <= gain:
        print("=> lo détecte nettement plus d'incohérences que de fausses alertes qu'il crée : le garder.")
    else:
        print("=> résultat mitigé : décide selon le coût d'une fausse alerte pour l'utilisateur, et dis-le dans le rapport.")

    print("\nPaires où B se trompe :")
    for r in rows:
        wrong = (r["human_label"] == "c" and r["B"] == "faible") or (r["human_label"] == "i" and r["B"] != "faible")
        if wrong:
            print(f"  #{r['id']:>3} {r['image_file']:18s} titre={r['title_category']:9s} humain={r['human_label']} "
                  f"-> {r['B']} (score {r['score']})  {r.get('title_fr', '')[:50]}")

    out = ROOT / "eval" / "hard_pairs_results.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "image_file", "title_fr", "title_category", "kind", "human_label",
                                          "score", "A", "B", "C"], extrasaction="ignore", delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"\nDétail : {out}")


if __name__ == "__main__":
    main()
