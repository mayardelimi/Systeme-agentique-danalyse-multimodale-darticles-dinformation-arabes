"""Teste check_coherence sur quelques paires texte-image.

Usage : python scripts/try_coherence.py
Les titres arabes sont dans ce fichier (UTF-8). Seuls des champs ASCII sont
affichés pour éviter les soucis d'affichage de la console Windows.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image.analyze import analyze  # noqa: E402
from image.coherence import check  # noqa: E402
from image.validate import ImageError  # noqa: E402

IMG = "data/test_images/"
CASES = [
    # (nom du cas, catégorie du texte, titre arabe, image)
    ("sport + image sport", "sports", "منتخب الجزائر يفوز في مباراة ودية", "sports_1.jpg"),
    ("finance + image sport", "finance", "ارتفاع أسعار النفط وتراجع أسواق البورصة", "sports_1.jpg"),
    ("finance + image finance", "finance", "ارتفاع أسعار النفط وتراجع أسواق البورصة", "finance_2.jpg"),
    ("medical + image religion", "medical", "وزارة الصحة تطلق حملة تلقيح جديدة", "religion_1.jpg"),
    ("medical + image medical", "medical", "وزارة الصحة تطلق حملة تلقيح جديدة", "medical_1.jpg"),
    ("religion + image religion", "religion", "ملايين المصلين يؤدون صلاة الجمعة", "religion_1.jpg"),
    ("sport + portrait generic", "sports", "منتخب الجزائر يفوز في مباراة ودية", "generic_portrait_1.jpg"),
    ("tech + image tech", "tech", "شركة تطلق هاتفا ذكيا جديدا", "tech_1.jpg"),
]

print(f"{'cas':28s} {'visuel':9s} {'cohérence':14s} {'alerte':7s} {'score':>7s}  règle")
for name, t_cat, title, img in CASES:
    try:
        v_cat = analyze(IMG + img)["visual_category"]
        r = check(t_cat, v_cat, title, IMG + img)
        print(f"{name:28s} {v_cat:9s} {r['coherence']:14s} {str(r['alert']):7s} {r['clip_score']:7.3f}  {r['rule']}")
    except ImageError as e:
        print(f"{name:28s} ERREUR {e.code}: {e.message}")
print("\nthresholds :", r["thresholds"] if "r" in dir() else "n/a")
