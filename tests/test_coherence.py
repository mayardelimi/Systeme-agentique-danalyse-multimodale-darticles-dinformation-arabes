import unittest
from tests import support  # noqa: F401  (sets sys.path)
from tools import tools_coherence as C
from tools.common import load_config


class DecisionLogic(unittest.TestCase):
    """Logic tests: similarity values are explicit INPUTS here, not model outputs."""
    cfg = load_config("coherence")
    hi, lo = cfg["thresholds"]["high"], cfg["thresholds"]["low"]

    def d(self, t, v, s, **kw):
        return C.decide(t, v, s, **kw)

    def test_football_article_football_image_is_high(self):
        r = self.d("sports", "sports", self.hi + 0.05, text_confidence=0.97, image_confidence=0.9)
        self.assertEqual(r["statut"], "coherence_elevee")
        self.assertEqual(r["compatibilite_categories"], "compatible")
        self.assertEqual(r["alertes"], [])

    def test_economy_article_football_image_is_low_with_alert(self):
        r = self.d("finance", "sports", self.lo - 0.05, text_confidence=0.94, image_confidence=0.9)
        self.assertEqual(r["statut"], "coherence_faible")
        self.assertEqual(r["compatibilite_categories"], "incompatible")
        self.assertTrue(any("Incohérence" in a for a in r["alertes"]))

    def test_incompatible_even_if_clip_high_is_low(self):
        self.assertEqual(self.d("finance", "sports", self.hi + 0.1, text_confidence=.9, image_confidence=.9)["statut"],
                         "coherence_faible")

    def test_political_article_political_image_is_high(self):
        self.assertEqual(self.d("politics", "politics", self.hi, text_confidence=.8, image_confidence=.8)["statut"], "coherence_elevee")

    def test_generic_portrait_is_indeterminate(self):
        r = self.d("politics", "generic", self.hi + 0.1, text_confidence=.9, image_confidence=.9)
        self.assertEqual(r["statut"], "indeterminee")
        self.assertEqual(r["regle"], "image_generique")

    def test_intermediate_similarity_is_indeterminate(self):
        r = self.d("sports", "sports", (self.hi + self.lo) / 2, text_confidence=.9, image_confidence=.9)
        self.assertEqual(r["statut"], "indeterminee")

    def test_compatible_but_very_low_clip_is_low(self):
        r = self.d("sports", "sports", self.lo - 0.05, text_confidence=.9, image_confidence=.9)
        self.assertEqual(r["statut"], "coherence_faible")
        self.assertTrue(any("contradictoires" in a for a in r["alertes"]))

    def test_missing_image_never_gives_a_coherence_decision(self):
        r = self.d("sports", None, None, has_image=False)
        self.assertEqual(r["statut"], "indeterminee")
        self.assertEqual(r["regle"], "image_absente")

    def test_missing_text_category(self):
        self.assertEqual(self.d(None, "sports", 0.3)["regle"], "texte_indisponible")

    def test_low_confidence_classification_is_indeterminate(self):
        r = self.d("sports", "sports", self.hi + 0.1, text_confidence=0.2, image_confidence=0.9)
        self.assertEqual(r["statut"], "indeterminee")
        r = self.d("sports", "sports", self.hi + 0.1, text_confidence=0.9, image_confidence=0.1)
        self.assertEqual(r["regle"], "confiance_faible")

    def test_clip_unavailable(self):
        self.assertEqual(self.d("finance", "sports", None, text_confidence=.9, image_confidence=.9)["statut"], "coherence_faible")
        self.assertEqual(self.d("sports", "sports", None, text_confidence=.9, image_confidence=.9)["statut"], "indeterminee")

    def test_thresholds_come_from_config_and_are_provisional(self):
        r = self.d("sports", "sports", 0.5, text_confidence=.9, image_confidence=.9)
        self.assertEqual(r["seuils"], {"haut": self.hi, "bas": self.lo, "provisoire": True})
        self.assertIn("PROVISOIRES", r["explication"])
        custom = {**self.cfg, "thresholds": {"high": 0.9, "low": 0.8}, "provisional": False}
        r = C.decide("sports", "sports", 0.5, 0.9, 0.9, cfg=custom)
        self.assertEqual(r["statut"], "coherence_faible")
        self.assertNotIn("PROVISOIRES", r["explication"])

    def test_every_text_category_has_a_compatible_visual_category(self):
        for t, e in self.cfg["compatibility"].items():
            self.assertTrue(e["compatible"], t)


class CheckCoherenceTool(unittest.TestCase):
    def setUp(self):
        self.tools = support.registry()

    def test_invalid_inputs_return_error_contract(self):
        for kw in ({"similarity": 3.0}, {"text_category": "banana"}, {"similarity": float("nan")}):
            r = self.tools["check_coherence"](**{"text_category": "sports", "visual_category": "sports", **kw})
            self.assertEqual(r["error"], "invalid_input", kw)
            self.assertFalse(r["retryable"])

    def test_tool_ok(self):
        r = self.tools["check_coherence"](text_category="finance", visual_category="sports", similarity=0.1,
                                          text_confidence=0.9, image_confidence=0.9)
        self.assertEqual(r["statut"], "coherence_faible")


if __name__ == "__main__":
    unittest.main()
