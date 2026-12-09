"""Affiche le JSON d'analyze_image pour une ou plusieurs images.

Usage : python scripts/try_analyze.py data/test_images/sports_1.jpg
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from image.analyze import analyze  # noqa: E402
from image.validate import ImageError  # noqa: E402

for p in sys.argv[1:]:
    try:
        out = analyze(p)
    except ImageError as e:
        out = {"error": e.code, "message": e.message}
    print(p)
    print(json.dumps(out, ensure_ascii=False, indent=2))
