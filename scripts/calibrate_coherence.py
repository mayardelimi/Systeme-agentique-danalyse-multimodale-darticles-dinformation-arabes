"""Calibre les seuils lo/hi de check_coherence sur data/pairs_dev.csv.

Usage (racine du projet, venv actif) :
    python scripts/calibrate_coherence.py

Score : on compare deux versions et on garde celle qui a la meilleure AUC
 - raw : cosinus image-titre ;
 - z   : cosinus normalisé par les similarités de la même image avec les prompts CLIP.
Seuils (justifiés par les courbes précision/rappel, positifs = paires incohérentes
pour lo, paires cohérentes pour hi) :
 - hi : plus petit seuil avec précision de "élevée" >= 0.95
 - lo : seuil au plus grand rappel avec précision de l'alerte >= 0.80
        (la table couvre déjà les catégories incompatibles : CLIP ne doit pas
        multiplier les fausses alertes). Si aucune valeur ne convient, lo = null
        et la règle "CLIP trop bas" est désactivée.
Écrit server/models/coherence_thresholds.json et eval/coherence_calibration.png.
Le jeu TEST ne doit être utilisé qu'une fois, à la fin.
"""
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image import clip_engine  # noqa: E402
from image.coherence import compute_score, decide  # noqa: E402

IMG_DIR = ROOT / "data" / "test_images"
HI_PRECISION, LO_PRECISION, MIN_PRED = 0.95, 0.80, 5


def load_scores(pairs_csv):
    with open(pairs_csv, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["pair_type"] in ("coherent", "incoherent")]
    img_emb = {}
    for r in rows:
        if r["image_file"] not in img_emb:
            img_emb[r["image_file"]] = clip_engine.embed_image(str(IMG_DIR / r["image_file"]))
    uniq = sorted({r["title"] for r in rows})
    txt = dict(zip(uniq, clip_engine.embed_texts(uniq)))
    for r in rows:
        e, t = img_emb[r["image_file"]], txt[r["title"]]
        r["raw"], r["z"] = compute_score(e, t, "raw"), compute_score(e, t, "z")
    return rows


def auc(scores, is_inc):
    """P(score d'une paire cohérente > score d'une paire incohérente)."""
    c, i = scores[~is_inc][:, None], scores[is_inc][None, :]
    return float((c > i).mean() + 0.5 * (c == i).mean())


def curve_lo(s, is_inc):
    out = []
    for t in np.unique(s):
        pred = s < t
        tp = int((pred & is_inc).sum())
        out.append((float(t), tp / pred.sum() if pred.sum() else 1.0, tp / max(1, is_inc.sum()), int(pred.sum())))
    return out


def curve_hi(s, is_coh):
    out = []
    for t in np.unique(s):
        pred = s >= t
        tp = int((pred & is_coh).sum())
        out.append((float(t), tp / pred.sum() if pred.sum() else 0.0, int(pred.sum())))
    return out


def main():
    rows = load_scores(ROOT / "data" / "pairs_dev.csv")
    is_inc = np.array([r["pair_type"] == "incoherent" for r in rows])
    is_coh = ~is_inc
    print(f"{len(rows)} paires dev : {is_coh.sum()} cohérentes, {is_inc.sum()} incohérentes\n")

    aucs = {}
    for mode in ("raw", "z"):
        s = np.array([r[mode] for r in rows])
        aucs[mode] = auc(s, is_inc)
        print(f"score {mode:3s} : moyenne cohérent {s[is_coh].mean():7.3f} | incohérent {s[is_inc].mean():7.3f} | AUC {aucs[mode]:.3f}")
    mode = "z" if aucs["z"] > aucs["raw"] + 0.01 else "raw"
    print(f"=> score retenu : {mode}\n")
    s = np.array([r[mode] for r in rows])

    chi = curve_hi(s, is_coh)
    ok = [c for c in chi if c[1] >= HI_PRECISION and c[2] >= MIN_PRED]
    if ok:
        hi = min(ok, key=lambda c: c[0])[0]
    else:
        hi = max((c for c in chi if c[2] >= MIN_PRED), key=lambda c: c[1], default=chi[-1])[0]
        print(f"ATTENTION : aucun hi n'atteint une précision de {HI_PRECISION}; hi choisi pour la meilleure précision.")

    clo = curve_lo(s, is_inc)
    ok = [c for c in clo if c[1] >= LO_PRECISION and c[3] >= MIN_PRED and c[0] < hi]
    lo = max(ok, key=lambda c: c[2])[0] if ok else None
    if lo is None:
        print(f"ATTENTION : CLIP seul n'atteint pas une précision de {LO_PRECISION} pour l'alerte : "
              "règle 'CLIP trop bas' désactivée (lo = null). La table décide seule des alertes.")
    lo_v = -np.inf if lo is None else lo
    print(f"lo = {lo}   hi = {hi:.4f}\n")

    # --- évaluation sur le dev ---
    tp_hi = sum(1 for r, v in zip(rows, s) if v >= hi and r["pair_type"] == "coherent")
    n_hi = int((s >= hi).sum())
    print(f"'élevée' (CLIP >= hi) : précision {tp_hi / max(1, n_hi):.2f}  "
          f"rappel sur les cohérentes {tp_hi / max(1, is_coh.sum()):.2f}")
    if lo is not None:
        pred = s < lo
        tp = int((pred & is_inc).sum())
        print(f"alerte CLIP seul (CLIP < lo) : précision {tp / max(1, pred.sum()):.2f}  rappel {tp / max(1, is_inc.sum()):.2f}")

    res = {"coherent": {}, "incoherent": {}}
    for r, v in zip(rows, s):
        level, _ = decide(r["title_category"], r["image_gold"], v, lo_v, hi)
        res[r["pair_type"]][level] = res[r["pair_type"]].get(level, 0) + 1
    n_c = int(is_coh.sum())
    print("\nRègle complète (table + CLIP) :")
    for k, v in res.items():
        print(f"  paires {k:11s}: {v}")
    fa = res["coherent"].get("faible", 0)
    print(f"  fausses alertes sur paires cohérentes : {fa}/{n_c} = {fa / n_c:.1%}")
    print("  NB : les paires incohérentes sont définies par la même table : leur rappel (100 %) est")
    print("       circulaire et ne doit pas être présenté comme un résultat. Pour mesurer la vraie")
    print("       détection d'incohérence, il faudra des paires difficiles (même catégorie, autre sujet).")

    out = ROOT / "server" / "models"
    out.mkdir(parents=True, exist_ok=True)
    (out / "coherence_thresholds.json").write_text(json.dumps({
        "lo": None if lo is None else round(lo, 4), "hi": round(hi, 4), "score_mode": mode,
        "n_dev_pairs": len(rows), "auc": {k: round(v, 3) for k, v in aucs.items()},
        "targets": {"precision_hi": HI_PRECISION, "precision_lo": LO_PRECISION},
        "date": str(date.today()),
    }, indent=2), encoding="utf-8")
    print(f"\nSeuils écrits dans {out / 'coherence_thresholds.json'}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(s.min(), s.max(), 25)
    ax[0].hist(s[is_coh], bins, alpha=.6, label="cohérentes")
    ax[0].hist(s[is_inc], bins, alpha=.6, label="incohérentes")
    if lo is not None:
        ax[0].axvline(lo, color="k", ls="--", label=f"lo={lo:.3f}")
    ax[0].axvline(hi, color="k", ls=":", label=f"hi={hi:.3f}")
    ax[0].set_title(f"Scores ({mode}) sur le dev, AUC={aucs[mode]:.2f}"); ax[0].legend()
    ax[1].plot([c[2] for c in clo], [c[1] for c in clo])
    ax[1].axhline(LO_PRECISION, color="grey", ls="--")
    ax[1].set_xlabel("rappel"); ax[1].set_ylabel("précision"); ax[1].set_title("Alerte d'incohérence (varie lo)")
    ax[2].plot([c[0] for c in chi], [c[1] for c in chi])
    ax[2].axhline(HI_PRECISION, color="grey", ls="--")
    ax[2].set_xlabel("seuil hi"); ax[2].set_ylabel("précision"); ax[2].set_title("Précision de « élevée » (varie hi)")
    fig.tight_layout()
    png = ROOT / "eval" / "coherence_calibration.png"
    png.parent.mkdir(exist_ok=True)
    fig.savefig(png, dpi=150)
    print(f"Courbes : {png}")


if __name__ == "__main__":
    main()
