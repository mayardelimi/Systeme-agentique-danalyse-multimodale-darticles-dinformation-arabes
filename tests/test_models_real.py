"""OPT-IN checks with the REAL models (downloads ~1.5 GB on first run).
    RUN_MODEL_TESTS=1 python -m unittest tests.test_models_real -v
Real semantic assertions on images need REAL photos in data/images/ (see docs/IMAGE_DATASET.md)."""
import os
import unittest
from pathlib import Path

from tests import support as S
from tools import vision

RUN = os.environ.get("RUN_MODEL_TESTS") == "1"


@unittest.skipUnless(RUN, "set RUN_MODEL_TESTS=1 to run (needs sentence-transformers, transformers, torch, network/cache)")
class RealModels(unittest.TestCase):
    def setUp(self):
        vision.set_test_encoders()          # make sure no test double is active

    def test_image_and_multilingual_text_share_one_space(self):
        from PIL import Image
        img = Image.new("RGB", (224, 224), (20, 160, 40))
        a = vision.encode_image(img)
        b = vision.encode_text_multilingual(["مباراة كرة القدم"])[0]
        self.assertEqual(a.shape, b.shape)                 # same dimensionality (512)
        self.assertTrue(-1.0 <= vision.cosine_similarity(a, b) <= 1.0)

    def test_arabic_text_is_aligned_with_english_clip_text(self):
        en = vision.encode_text_english(["a football match in a stadium"])[0]
        ar_sport = vision.encode_text_multilingual(["مباراة كرة قدم في الملعب"])[0]
        ar_econ = vision.encode_text_multilingual(["ارتفاع التضخم وأسعار البنك المركزي"])[0]
        self.assertGreater(vision.cosine_similarity(en, ar_sport), vision.cosine_similarity(en, ar_econ))

    def test_real_images_if_present(self):
        pics = sorted((S.ROOT / "data" / "images" / "sports").glob("*.jp*g"))
        if not pics:
            self.skipTest("no real image in data/images/sports/: add one to run this check")
        r = S.registry()["analyze_image"](image_path=str(pics[0]))
        self.assertNotIn("error", r, r)
        self.assertEqual(r["categorie_visuelle"], "sports")


if __name__ == "__main__":
    unittest.main()
