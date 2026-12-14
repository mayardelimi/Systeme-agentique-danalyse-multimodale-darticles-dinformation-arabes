import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from image.clip_engine import classify_image
for path in sys.argv[1:]:
    r = classify_image(path)
    print(path)
    for c, p in r["ranked"][:3]:
        print(f"   {c:18s} {p:.3f}")