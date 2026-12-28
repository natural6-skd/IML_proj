import contextlib
import io
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from common.metrics import save_results
from .morphology import groups, peak_features
from .run import HAND, RUNS, main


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


class EvaluationTests(unittest.TestCase):
    def test_requires_one_explicit_test_model(self):
        with patch("features.run.load_data") as load, contextlib.redirect_stderr(io.StringIO()):
            for args in (["--test"], ["--test", "--runs", "B2_shape", "B3_combined"]):
                with self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code, 2)
            load.assert_not_called()

    def test_synthetic_split_outputs(self):
        x = np.eye(4, 205, dtype=np.float32)
        y = np.arange(4)
        parts = (x, y, x[:2], y[:2], x[2:], y[2:], y, y[:2]+10, y[2:]+20)
        with (
            TemporaryDirectory() as tmp,
            patch("features.run.load_data", return_value=parts),
            patch("features.run.save_results", partial(save_results, folder=tmp)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main(["--runs", "B3_combined"])
            main(["--runs", "B3_combined", "--test"])
            for split, ids, labels in [("val", parts[7], parts[3]), ("test", parts[8], parts[5])]:
                stem = "B3_combined_" + split
                record = json.loads((Path(tmp) / (stem + ".json")).read_text(encoding="utf8"))
                self.assertEqual(record["split"], split)
                self.assertEqual(len(record["settings"]["features"]), 239)
                csv = Path(tmp) / "predictions" / (stem + ".csv")
                rows = np.loadtxt(csv, delimiter=",", skiprows=1, dtype=int)
                np.testing.assert_array_equal(rows[:, :2], np.column_stack((ids, labels)))
