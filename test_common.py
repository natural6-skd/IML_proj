"""用 python -m unittest -v test_common 验证公共模块。"""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from common.data_loader import load_data, load_raw_data, parse_signals
from common.metrics import evaluate, save_results
from common.split import make_indices, validate_indices


class CommonTests(unittest.TestCase):
    def test_invalid_waveforms(self):
        for last in ("nan", "inf", "x", "2.3x", ""):
            with self.assertRaises(ValueError):
                parse_signals(["1," * 204 + last])
        with self.assertRaises(ValueError):
            parse_signals(["1,2"])

    def test_metrics(self):
        result = evaluate([0, 1, 2, 3], [0, 0, 0, 0])
        self.assertAlmostEqual(result["macro_f1"], .1)
        self.assertEqual(result["recall_1"], 0)
        self.assertEqual(result["confusion_matrix"][3][0], 1)
        for bad in ([[1, 2]], [1, 4], [1], [0, .25]):
            with self.assertRaises(ValueError):
                evaluate([1, 2], bad)

    def test_save(self):
        with TemporaryDirectory() as tmp:
            save_results("tiny", "val", [102, 101], [1, 2], [1, 1], folder=tmp)
            self.assertTrue((Path(tmp) / "tiny_val.json").exists())
            self.assertIn("101,2,1", (Path(tmp) / "predictions/tiny_val.csv").read_text())

    def test_data_and_indices(self):
        X, y, ids = load_raw_data()
        parts = load_data(return_ids=True)
        self.assertEqual(len(load_data()), 6)
        indices = make_indices(y)
        validate_indices(indices, y)
        for k, idx in enumerate(indices):
            np.testing.assert_array_equal(parts[2*k], X[idx])
            np.testing.assert_array_equal(parts[2*k+1], y[idx])
            np.testing.assert_array_equal(parts[6+k], ids[idx])
        indices[0][0] = indices[1][0]
        with self.assertRaises(ValueError):
            validate_indices(indices, y)


if __name__ == "__main__":
    unittest.main()
