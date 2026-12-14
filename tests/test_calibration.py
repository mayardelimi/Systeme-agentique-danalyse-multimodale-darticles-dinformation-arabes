import unittest
from tests import support as S  # noqa: F401  (puts server/ on sys.path)
from eval.calibrate_thresholds import calibrate


class Calibration(unittest.TestCase):
    """Tests the ALGORITHM on SYNTHETIC scores. This is not a calibration of the real system."""

    def test_separable_scores(self):
        s = [0.10, 0.12, 0.15, 0.30, 0.32, 0.35]
        y = ["incoherent"] * 3 + ["coherent"] * 3
        r = calibrate(s, y, target_recall=0.9, target_precision=0.95)
        self.assertTrue(0.15 <= r["low"] <= 0.30)
        self.assertTrue(r["low"] <= r["high"] <= 0.30 + 1e-9 or r["high"] <= 0.30)
        self.assertEqual(r["low_metrics"]["recall"], 1.0)
        self.assertEqual(r["low_metrics"]["precision"], 1.0)

    def test_overlapping_scores_and_small_sample_warning(self):
        s = [0.1, 0.2, 0.25, 0.22, 0.3, 0.35]
        y = ["incoherent", "incoherent", "coherent", "incoherent", "coherent", "coherent"]
        r = calibrate(s, y)
        self.assertLessEqual(r["low"], r["high"])
        self.assertTrue(r["warnings"])             # too few pairs: must warn

    def test_needs_both_classes(self):
        with self.assertRaises(ValueError):
            calibrate([0.1, 0.2], ["coherent", "coherent"])


if __name__ == "__main__":
    unittest.main()
