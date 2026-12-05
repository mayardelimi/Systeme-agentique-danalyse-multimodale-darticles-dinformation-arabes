"""Generate SYNTHETIC images (flat colours + shapes) for technical smoke tests only.
They have no semantic value: never use them for evaluation or calibration.
    python scripts/make_smoke_images.py
Output: data/images/_synthetic_smoke/*.png"""
from pathlib import Path

from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent.parent / "data" / "images" / "_synthetic_smoke"
out.mkdir(parents=True, exist_ok=True)
img = Image.new("RGB", (320, 200), (20, 160, 40)); d = ImageDraw.Draw(img)
d.rectangle([10, 10, 310, 190], outline="white", width=3); d.line([160, 10, 160, 190], fill="white", width=3)
d.ellipse([130, 70, 190, 130], outline="white", width=3); img.save(out / "synthetic_pitch_like.png")
img = Image.new("RGB", (320, 200), (240, 240, 240)); d = ImageDraw.Draw(img)
for i, h in enumerate((40, 70, 55, 110, 90, 140)):
    d.rectangle([30 + i * 45, 180 - h, 60 + i * 45, 180], fill=(30, 60, 200))
img.save(out / "synthetic_bar_chart_like.png")
img = Image.new("RGB", (320, 200), (128, 128, 128)); d = ImageDraw.Draw(img)
d.ellipse([125, 30, 195, 100], fill=(210, 180, 160)); d.rectangle([110, 100, 210, 200], fill=(40, 40, 60)); img.save(out / "synthetic_portrait_like.png")
print("written:", *sorted(p.name for p in out.glob("*.png")))
