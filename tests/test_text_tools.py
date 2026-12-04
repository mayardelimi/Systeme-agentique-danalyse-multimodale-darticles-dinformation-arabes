import unittest
from pathlib import Path

from tests import support as S
from tools import tools_text

MODEL_OK = tools_text.MODEL_PATH.exists()


class TextToolsWithFakeClassifier(unittest.TestCase):
    """Error handling and low-confidence logic (fake model: test double)."""

    def setUp(self):
        self.t = S.registry()
        self.saved = tools_text._bundle

    def tearDown(self):
        tools_text._bundle = self.saved

    def test_preprocess_normalizes(self):
        r = self.t["preprocess_text"](text="الْعَرَبِيَّةُ ـ أَإآ")
        self.assertEqual(r["normalized_text"].count("ـ"), 0)       # tatweel removed
        self.assertNotIn("َ", r["normalized_text"])                  # diacritics removed
        self.assertEqual(self.t["preprocess_text"](text="")["error"], "invalid_input")

    def test_classify_structure_and_high_confidence(self):
        S.install_fake_classifier("sports", 0.97)
        r = self.t["classify_text"](text=S.SPORT_TEXT)
        self.assertEqual((r["category"], r["low_confidence"]), ("sports", False))
        self.assertEqual(len(r["top3"]), 3)

    def test_low_confidence_flag(self):
        S.install_fake_classifier("sports", 0.30)
        r = self.t["classify_text"](text=S.SPORT_TEXT)
        self.assertTrue(r["low_confidence"])

    def test_non_arabic_and_short_text_rejected(self):
        S.install_fake_classifier("sports", 0.9)
        self.assertEqual(self.t["classify_text"](text="This is English text only, quite long enough")["error"], "not_arabic")
        self.assertEqual(self.t["classify_text"](text="مباراة")["error"], "text_too_short")
        self.assertEqual(self.t["classify_text"](text="")["error"], "invalid_input")

    def test_analyze_text_structure(self):
        r = self.t["analyze_text"](text=S.SPORT_TEXT)
        if "error" in r:
            self.fail(r)
        self.assertIn("keywords", r)
        self.assertIsInstance(r["summary"], str)
        self.assertTrue(r["entities"] is None or isinstance(r["entities"], list))
        if r["entities"] is None:      # NER not installed here: must be reported, not invented
            self.assertTrue(any("ner_unavailable" in w for w in r["warnings"]))


@unittest.skipUnless(MODEL_OK, "trained classifier server/models/tfidf_svc.joblib not present")
class RealClassifier(unittest.TestCase):
    def test_football_text_is_sports(self):
        tools_text._bundle = None
        r = S.registry()["classify_text"](text=S.SPORT_TEXT)
        self.assertEqual(r["category"], "sports")

    def test_economy_text_is_finance(self):
        tools_text._bundle = None
        self.assertEqual(S.registry()["classify_text"](text=S.ECON_TEXT)["category"], "finance")


class NormalizerConsistency(unittest.TestCase):
    def test_builder_and_server_normalizers_agree(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_corpus", S.ROOT / "builders" / "build_corpus.py")
        bc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bc)
        for s in ("الْعَرَبِيَّةُ ـ أَإآ ى ة", S.SPORT_TEXT, "  مرحبا   بالعالم  "):
            self.assertEqual(bc.preprocess_text(s), tools_text.normalize_arabic(s))


if __name__ == "__main__":
    unittest.main()
