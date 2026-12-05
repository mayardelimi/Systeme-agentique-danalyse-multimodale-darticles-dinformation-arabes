"""Download and VERIFY the image models (run once, needs internet):
    python scripts/download_models.py [--skip-blip]
Checks: models load, image and multilingual-text embeddings have the same dimension, and an Arabic
sentence is closer to its English CLIP equivalent than to an unrelated Arabic sentence."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from PIL import Image  # noqa: E402
from tools import vision  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--skip-blip", action="store_true"); a = ap.parse_args()
names = vision.model_names()
print("models:", names)
img = vision.encode_image(Image.new("RGB", (224, 224), (20, 160, 40)))
ml = vision.encode_text_multilingual(["مباراة كرة القدم", "ارتفاع التضخم وأسعار البنك"])
en = vision.encode_text_english(["a football match in a stadium"])[0]
print("image dim:", img.shape[0], "| multilingual text dim:", ml.shape[1])
assert img.shape[0] == ml.shape[1], "image and text encoders are NOT in the same space: do not use this pair"
s1, s2 = vision.cosine_similarity(en, ml[0]), vision.cosine_similarity(en, ml[1])
print(f"AR football vs EN football: {s1:.3f} | AR economy vs EN football: {s2:.3f}")
print("Arabic alignment sanity check:", "OK" if s1 > s2 else "FAILED: choose another multilingual text model")
if not a.skip_blip:
    cap, warn = vision.caption_image(Image.new("RGB", (224, 224), (20, 160, 40)))
    print("BLIP caption:", cap, "| warning:", warn)
