"""Rejoue le test AMINA avec la règle « faible confiance », SANS relancer le test ni aucun modèle.

Usage (racine du projet, venv actif) :
    python scripts/replay_lowconf.py

Lit eval/amina_details.csv (écrit par eval_amina.py) et recalcule : quand la règle de décision était
« table_incompatible » et que la confiance de la catégorie visuelle est < 0,5, le verdict devient
« indéterminée ». À présenter comme une analyse APRÈS COUP : la règle a été décidée après avoir vu ces
résultats, elle doit être validée sur de nouvelles photos avant d'être annoncée comme une amélioration.
Limite : le coût de la règle (alertes justifiées qui disparaissent) n'est mesurable que sur les paires
publiées ; les paires de contrôle n'ont pas été enregistrées.
"""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
MIN_CONF = 0.5
SRC = ROOT / "eval" / "amina_details.csv"


def main():
    if not SRC.exists():
        raise SystemExit(f"{SRC} introuvable : lance la commande depuis la racine du projet.")
    with open(SRC, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    changed = []
    for r in rows:
        r["new"] = r["level"]
        if r["rule"] == "table_incompatible" and float(r["conf"]) < MIN_CONF:
            r["new"] = "indéterminée"
            changed.append(r)
    print(f"{len(rows)} paires publiées ; {len(changed)} verdicts changent (« faible » -> « indéterminée »).\n")

    groups = sorted({r["group"] for r in rows})
    print(f"{'groupe':55s} {'faible avant':>12s} {'faible après':>12s}")
    for g in groups:
        sub = [r for r in rows if r["group"] == g]
        print(f"{g:55s} {sum(r['level'] == 'faible' for r in sub):12d} {sum(r['new'] == 'faible' for r in sub):12d}")

    comp = [r for r in rows if r["group"] == "visuel compatible avec la rubrique"]
    fa0, fa1 = sum(r["level"] == "faible" for r in comp), sum(r["new"] == "faible" for r in comp)
    print(f"\nFausses alertes sur les {len(comp)} paires cohérentes : {fa0} ({fa0 / len(comp):.0%}) -> {fa1} ({fa1 / len(comp):.0%})")
    print("\nVerdicts modifiés :")
    for r in changed:
        print(f"  {r['file']:16s} {r['group'][:44]:44s} conf {float(r['conf']):.2f}  prédit={r['pred']}")
    lost = [r for r in changed if r["group"] in ("visuel d'une autre catégorie (décalage éditorial)",)]
    print(f"\nAlertes plausiblement justifiées perdues (décalage éditorial) : {len(lost)}")
    print("Rappel : analyse après coup, à valider sur de nouvelles photos.")


if __name__ == "__main__":
    main()
