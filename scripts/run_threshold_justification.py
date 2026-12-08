"""Justify the coherence thresholds with precision/recall curves on the DEV pairs, then test once.

  python scripts/run_threshold_justification.py            # report only
  python scripts/run_threshold_justification.py --apply    # also writes low/high in server/config/coherence.yaml

Input: reports/phase3_calibration/pair_scores.csv (real CLIP scores computed in phase 3).
Selection rule (eval/calibrate_thresholds.calibrate, same as the assignment asks):
  low  = best precision for the incoherence alert (similarity < low) among thresholds with recall >= 0.90
  high = best recall for "coherence_elevee" (similarity >= high) among thresholds with precision >= 0.95
Generic images are excluded from the curves (the rule sends them to "indeterminee" whatever the score).
The TEST split is only used once, after the thresholds are frozen, with the full decision rule.
Output: reports/phase3_calibration/threshold_justification.md + .png + threshold_justification.json
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

from eval.calibrate_thresholds import calibrate  # noqa: E402
from tools.common import load_config  # noqa: E402
from tools.tools_coherence import decide  # noqa: E402

CAL = ROOT / "reports" / "phase3_calibration"


def load_pairs():
    with open(CAL / "pair_scores.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def evaluate(rows, low, high, base_cfg):
    """Full decision rule (table + thresholds + generic + confidence) against the reference label."""
    cfg = {**base_cfg, "thresholds": {"low": low, "high": high}}
    tp = fp = fn = tpc = fpc = fnc = indet = 0
    for r in rows:
        st = decide(r["text_category"] or None, r["visual_category"] or None, _f(r["similarity"]),
                    _f(r["text_confidence"]), _f(r["image_confidence"]), cfg=cfg)["statut"]
        inc = r["ref_label"] == "incoherent"
        tp += st == "coherence_faible" and inc
        fp += st == "coherence_faible" and not inc
        fn += st != "coherence_faible" and inc
        tpc += st == "coherence_elevee" and not inc
        fpc += st == "coherence_elevee" and inc
        fnc += st != "coherence_elevee" and not inc
        indet += st == "indeterminee"
    p = lambda a, b: round(a / (a + b), 4) if a + b else 0.0
    return {"n": len(rows), "alerte_precision": p(tp, fp), "alerte_rappel": p(tp, fn),
            "elevee_precision": p(tpc, fpc), "elevee_rappel": p(tpc, fnc), "taux_indeterminee": round(indet / len(rows), 4)}


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, key, sel, title in ((ax[0], "curve_low", res["low_metrics"], "Alerte d'incohérence (similarité < bas)"),
                               (ax[1], "curve_high", res["high_metrics"], "Cohérence élevée (similarité ≥ haut)")):
        c = res[key]
        a.plot([x["recall"] for x in c], [x["precision"] for x in c], marker=".", lw=1)
        a.scatter([sel["recall"]], [sel["precision"]], s=120, c="red", zorder=5,
                  label=f"seuil choisi = {sel['t']:.4f}\nP={sel['precision']:.2f}  R={sel['recall']:.2f}")
        a.set_xlabel("rappel"); a.set_ylabel("précision"); a.set_title(title, fontsize=10)
        a.set_ylim(0, 1.05); a.grid(alpha=.3); a.legend(loc="lower left", fontsize=8)
    ax[0].axvline(res["target_recall"], ls="--", c="grey", lw=.8)
    ax[1].axhline(res["target_precision"], ls="--", c="grey", lw=.8)
    a = ax[2]
    cl, ch = res["curve_low"], res["curve_high"]
    a.plot([x["t"] for x in cl], [x["recall"] for x in cl], label="rappel alerte (sim < t)")
    a.plot([x["t"] for x in cl], [x["precision"] for x in cl], label="précision alerte (sim < t)")
    a.plot([x["t"] for x in ch], [x["precision"] for x in ch], label="précision élevée (sim ≥ t)")
    a.axvspan(res["low"], res["high"], color="orange", alpha=.25, label="zone indéterminée")
    a.axvline(res["low"], c="red", lw=1); a.axvline(res["high"], c="red", lw=1)
    a.set_xlabel("seuil de similarité CLIP"); a.set_title("Métriques selon le seuil (DEV)", fontsize=10)
    a.set_ylim(0, 1.05); a.grid(alpha=.3); a.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-recall", type=float, default=0.90)
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    rows = load_pairs()
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    usable = [r for r in dev if r["is_generic"] == "False" and r["ref_label"] in ("coherent", "incoherent")]
    res = calibrate([float(r["similarity"]) for r in usable], [r["ref_label"] for r in usable],
                    a.target_recall, a.target_precision)
    low, high = res["low"], res["high"]
    plot(res, CAL / "threshold_justification.png")

    base = load_config("coherence")
    configs = {"provisoire (config actuelle)": (base["thresholds"]["low"], base["thresholds"]["high"]),
               "0,22 / 0,22 (proposition phase 3)": (0.22, 0.22),
               f"{low:.4f} / {high:.4f} (courbe P/R, choisi)": (low, high)}
    table = {name: {s: evaluate(rr, lo, hi, base) for s, rr in (("dev", dev), ("test", test))}
             for name, (lo, hi) in configs.items()}
    out = {k: v for k, v in res.items() if not k.startswith("curve")}
    out.update({"n_dev_total": len(dev), "n_dev_generic_excluded": len(dev) - len(usable), "evaluation": table})
    (CAL / "threshold_justification.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Justification des seuils de cohérence (courbes précision/rappel, DEV)", "",
        f"Données : `pair_scores.csv`, scores CLIP réels. DEV : {len(dev)} paires, dont {len(usable)} non génériques "
        f"utilisées pour les courbes ({res['n_coherent']} cohérentes, {res['n_incoherent']} incohérentes). "
        f"TEST : {len(test)} paires, utilisées une seule fois après le choix des seuils.", "",
        "## Règle de choix", "",
        f"* **Seuil bas** (alerte, similarité < bas) : meilleure précision parmi les seuils de rappel ≥ {a.target_recall}. "
        "On privilégie le rappel, car manquer une incohérence est l'erreur la plus grave.",
        f"* **Seuil haut** (élevée, similarité ≥ haut) : meilleur rappel parmi les seuils de précision ≥ {a.target_precision}. "
        "On n'affirme une cohérence élevée que si l'on en est presque sûr.",
        "* Entre les deux seuils, la règle répond « indéterminée ».", "",
        "## Seuils retenus", "",
        "| Seuil | Valeur | Précision (DEV) | Rappel (DEV) |", "|---|---:|---:|---:|",
        f"| bas | **{low:.4f}** | {res['low_metrics']['precision']} | {res['low_metrics']['recall']} |",
        f"| haut | **{high:.4f}** | {res['high_metrics']['precision']} | {res['high_metrics']['recall']} |", "",
        "![courbes](threshold_justification.png)", "",
        "## Règle complète (table + seuils + image générique + confiance), DEV puis TEST", "",
        "| Seuils (bas / haut) | Split | Alerte P | Alerte R | Élevée P | Élevée R | Indéterminée |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for name, by in table.items():
        for s, m in by.items():
            lines.append(f"| {name} | {s} | {m['alerte_precision']} | {m['alerte_rappel']} | {m['elevee_precision']} | "
                         f"{m['elevee_rappel']} | {m['taux_indeterminee']} |")
    lines += ["", "Pourquoi pas 0,22 / 0,22 : avec un seuil bas égal au seuil haut, la zone intermédiaire disparaît, "
              "donc la 4e règle de l'énoncé (« cas intermédiaire → indéterminée ») ne s'applique plus jamais au score.", "",
              "## Limites", "",
              "* Les paires « cohérentes » sont les paires originales de MUNIChus, supposées cohérentes mais **non vérifiées "
              "par un humain** ; les paires « incohérentes » sont construites (image d'une autre catégorie).",
              *[f"* {w}" for w in res["warnings"]]]
    (CAL / "threshold_justification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"low": low, "high": high, "warnings": res["warnings"], "evaluation": table}, ensure_ascii=False, indent=2))

    if a.apply:
        p = ROOT / "server" / "config" / "coherence.yaml"
        s = p.read_text(encoding="utf-8")
        s = re.sub(r"(\n  high:\s*)[0-9.]+", rf"\g<1>{high:.4f}", s)
        s = re.sub(r"(\n  low:\s*)[0-9.]+", rf"\g<1>{low:.4f}", s)
        p.write_text(s, encoding="utf-8")
        print(f"coherence.yaml updated: low={low:.4f} high={high:.4f}"
              + (" (provisional flag kept: see warnings)" if "provisional: true" in s else ""))


if __name__ == "__main__":
    main()
