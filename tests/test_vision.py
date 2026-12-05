import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests import support as S
from tools import vision


class ImageLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = S.registry()

    def tearDown(self):
        self.tmp.cleanup()
        vision.set_test_encoders()

    def test_valid_image_png_jpeg_webp(self):
        for ext, fmt in ((".png", "PNG"), (".jpg", "JPEG"), (".webp", "WEBP")):
            p = S.make_image(Path(self.tmp.name) / f"a{ext}", "pitch", fmt=fmt)
            self.assertEqual(vision.load_image(p).mode, "RGB")

    def test_missing_image(self):
        r = self.t["analyze_image"](image_path=str(Path(self.tmp.name) / "none.png"))
        self.assertEqual(r["error"], "image_not_found")

    def test_empty_or_null_path(self):
        self.assertEqual(self.t["analyze_image"](image_path="")["error"], "invalid_input")
        self.assertEqual(self.t["analyze_image"](image_path=None)["error"], "invalid_input")

    def test_unsupported_extension(self):
        p = Path(self.tmp.name) / "x.tiff"
        p.write_bytes(b"x")
        self.assertEqual(self.t["classify_image"](image_path=str(p))["error"], "unsupported_image_format")

    def test_corrupt_file_with_image_extension(self):
        p = Path(self.tmp.name) / "bad.jpg"
        p.write_bytes(b"this is not an image")
        self.assertEqual(self.t["classify_image"](image_path=str(p))["error"], "image_decode_failed")

    def test_url_blocked_by_default(self):
        os.environ.pop("ALLOW_IMAGE_URLS", None)
        r = self.t["analyze_image"](image_path="https://example.com/a.jpg")
        self.assertEqual(r["error"], "url_not_allowed")

    def test_too_large(self):
        p = S.make_image(Path(self.tmp.name) / "big.png", "pitch")
        old = vision.MAX_IMAGE_MB
        vision.MAX_IMAGE_MB = 0.00001
        try:
            self.assertEqual(self.t["classify_image"](image_path=p)["error"], "image_too_large")
        finally:
            vision.MAX_IMAGE_MB = old


class ImageAnalysisWithFakeEncoders(unittest.TestCase):
    """Plumbing tests with test-double encoders (not a quality evaluation)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = S.registry()
        S.install_fake_models()

    def tearDown(self):
        self.tmp.cleanup()
        vision.set_test_encoders()

    def test_classification_result_structure(self):
        p = S.make_image(Path(self.tmp.name) / "p.png", "pitch")
        r = self.t["classify_image"](image_path=p)
        self.assertEqual(r["categorie_visuelle"], "sports")
        self.assertTrue(0 <= r["confiance"] <= 1)
        self.assertEqual(len(r["top3"]), 3)
        self.assertAlmostEqual(sum(x["confiance"] for x in vision.classify_visual(vision.load_image(p))["top3"]) <= 1.0001, True)

    def test_generic_portrait_flagged(self):
        r = self.t["analyze_image"](image_path=S.make_image(Path(self.tmp.name) / "g.png", "portrait"))
        self.assertTrue(r["generique"])
        self.assertTrue(any("generic_image" in w for w in r["warnings"]))

    def test_caption_present_and_optional(self):
        p = S.make_image(Path(self.tmp.name) / "p.png", "pitch")
        self.assertIsNotNone(self.t["analyze_image"](image_path=p)["description"])
        os.environ["CAPTIONING_ENABLED"] = "0"
        try:
            r = self.t["analyze_image"](image_path=p)
            self.assertIsNone(r["description"])
            self.assertEqual(r["categorie_visuelle"], "sports")       # still works without captioning
            self.assertTrue(any("captioning_disabled" in w for w in r["warnings"]))
        finally:
            os.environ.pop("CAPTIONING_ENABLED")

    def test_caption_failure_is_not_fatal(self):
        def boom(img):
            raise RuntimeError("x")
        vision.set_test_encoders(image=S.fake_image_encoder, text_english=lambda ts: np.vstack([S._text_vec(t) for t in ts]), caption=boom)
        r = self.t["analyze_image"](image_path=S.make_image(Path(self.tmp.name) / "p.png", "pitch"))
        self.assertIsNone(r["description"])
        self.assertTrue(any("caption_unavailable" in w for w in r["warnings"]))

    def test_model_unavailable_error_contract(self):
        vision.set_test_encoders()          # real encoders; sentence-transformers is absent in the sandbox
        try:
            import sentence_transformers  # noqa
            self.skipTest("sentence-transformers installed: model may load")
        except ImportError:
            r = self.t["classify_image"](image_path=S.make_image(Path(self.tmp.name) / "p.png", "pitch"))
            self.assertEqual(r["error"], "model_unavailable")


class Similarity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = S.registry()
        S.install_fake_models()
        self.pitch = S.make_image(Path(self.tmp.name) / "p.png", "pitch")

    def tearDown(self):
        self.tmp.cleanup()
        vision.set_test_encoders()

    def test_cosine_formula(self):
        self.assertAlmostEqual(vision.cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(vision.cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(vision.cosine_similarity([1, 2, 3], [-1, -2, -3]), -1.0)
        self.assertAlmostEqual(vision.cosine_similarity([2, 0], [5, 0]), 1.0)     # scale invariant
        self.assertEqual(self.t and vision.cosine_similarity([1, 1], [1, 0]) > 0, True)

    def test_cosine_rejects_bad_vectors(self):
        from tools.common import ToolError
        with self.assertRaises(ToolError):
            vision.cosine_similarity([0, 0], [1, 0])
        with self.assertRaises(ToolError):
            vision.cosine_similarity([1, 0], [1, 0, 0])

    def test_related_higher_than_unrelated_plumbing(self):
        rel = self.t["calculate_similarity"](text="مباراة كرة القدم", image_path=self.pitch)["similarite"]
        unrel = self.t["calculate_similarity"](text="تضخم اقتصاد البنك", image_path=self.pitch)["similarite"]
        self.assertGreater(rel, unrel)
        self.assertTrue(-1 <= unrel <= rel <= 1)

    def test_arabic_text_is_accepted_and_deterministic(self):
        a = self.t["calculate_similarity"](text="مباراة ودية", image_path=self.pitch)
        b = self.t["calculate_similarity"](text="مباراة ودية", image_path=self.pitch)
        self.assertEqual(a["similarite"], b["similarite"])
        self.assertIn("modele_texte", a)

    def test_invalid_inputs(self):
        self.assertEqual(self.t["calculate_similarity"](text="  ", image_path=self.pitch)["error"], "invalid_input")
        self.assertEqual(self.t["calculate_similarity"](text="x", image_path="/no/such.png")["error"], "image_not_found")

    def test_long_text_truncated_with_warning(self):
        r = self.t["calculate_similarity"](text="مباراة " * 300, image_path=self.pitch)
        self.assertTrue(any("text_truncated" in w for w in r["warnings"]))


if __name__ == "__main__":
    unittest.main()
