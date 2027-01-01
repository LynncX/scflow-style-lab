import unittest
import numpy as np

from policy import allocate, calibrate
from experimental_policy import adaptive_alpha, allocate_inverted, sharpen_mask


class ExperimentalPolicyTests(unittest.TestCase):
    def setUp(self):
        self.features = np.array([[x, x / 4, x / 9] for x in range(1, 19)], dtype=float)
        self.cal = calibrate(self.features)

    def test_inverted_allocation_mirrors_frozen_policy(self):
        for row in self.features:
            std = allocate(row, self.cal)
            inv = allocate_inverted(row, self.cal)
            self.assertEqual(inv["standard_steps"], std["steps"])
            self.assertEqual(inv["steps"], 5 - std["steps"])
            self.assertEqual(inv["score"], std["score"])
            self.assertEqual(inv["strategy"], "inverted_5_minus_k")
        self.assertEqual(allocate_inverted([-1, -1, -1], self.cal)["steps"], 4)
        self.assertEqual(allocate_inverted([100, 100, 100], self.cal)["steps"], 1)

    def test_sharpen_mask_identity_and_suppression(self):
        raw = np.array([[0.0, 0.25, 0.5, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(sharpen_mask(raw, 1.0), raw, atol=1e-6)
        sharp = sharpen_mask(raw, 1.5)
        self.assertEqual(sharp.dtype, np.float32)
        self.assertAlmostEqual(float(sharp[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(sharp[0, 3]), 1.0, places=6)
        self.assertLess(float(sharp[0, 1]), 0.25)
        self.assertAlmostEqual(float(sharp[0, 1]), 0.25 ** 1.5, places=6)
        for bad in (0.1, 3.5, float("nan"), True):
            with self.assertRaises(ValueError):
                sharpen_mask(raw, bad)

    def test_adaptive_alpha_bounds_and_monotonicity(self):
        self.assertAlmostEqual(adaptive_alpha(0.0), 0.40)
        self.assertAlmostEqual(adaptive_alpha(0.5), 0.525)
        self.assertAlmostEqual(adaptive_alpha(1.5), 0.65)
        self.assertLess(adaptive_alpha(0.2), adaptive_alpha(0.8))
        with self.assertRaises(ValueError):
            adaptive_alpha(float("inf"))


if __name__ == "__main__":
    unittest.main()
