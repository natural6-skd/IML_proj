import unittest
import numpy as np
from .morphology import groups, peak_features
from .run import HAND, RUNS


class FeatureTests(unittest.TestCase):
    def test_endpoints_and_missing_peaks(self):
        x = np.zeros(205)
        self.assertEqual(peak_features(x)[:2], (0, -1))
        x[0] = 1
        self.assertEqual(peak_features(x)[4], -1)
        x[-1] = .8
        self.assertEqual(peak_features(x), (2, 0, 1, 1, 204, 1, .8))

    def test_order_and_power(self):
        x = np.zeros((2, 205))
        x[0, 0] = x[1, -1] = 1
        data = groups(x)
        for names, a in data.values():
            self.assertEqual(a.shape, (2, len(names)))
            self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(*data["stats"][1])
        np.testing.assert_allclose(data["energy"][1][:, 0], [1/8, 0])
        np.testing.assert_allclose(data["energy"][1][:, -1], [0, 1/37])

    def test_contrasts(self):
        for g in HAND[1:]:
            ablation, weight = RUNS["B4_no_" + g][:2]
            self.assertEqual(set(ablation), set(HAND) - {g})
            self.assertIsNone(weight)
        self.assertEqual(RUNS["B5_weighted"][:2], (HAND, "balanced"))
        self.assertEqual(RUNS["B3_combined"][0], HAND + ("raw",))

class PaddingTests(unittest.TestCase):
    def test_suffix_and_interpolation(self):
        from .padding import stretch, trailing
        x = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 1, 0, 0],
                      [0, 0, 1, 0, 1]], dtype=np.float32)
        np.testing.assert_array_equal(trailing(x), [5, 4, 2, 0])
        np.testing.assert_allclose(stretch(x), [[0]*5, [1]*5, [1, .5, 0, .5, 1], x[-1]])
