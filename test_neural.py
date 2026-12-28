"""用小型合成数据验证 C 的 Dataset、MLP 和训练循环。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from neural.data import WaveformDataset, make_loaders
from neural.engine import fit, seed_everything
from neural.models import MLP


def simple_metrics(y_true, y_pred):
    accuracy = float(np.mean(y_true == y_pred))
    return {"macro_f1": accuracy, **{f"recall_{label}": accuracy for label in range(4)}}


class NeuralTests(unittest.TestCase):
    def test_dataset_and_mlp_shapes(self):
        X = np.zeros((8, 205), dtype=np.float64)
        y = np.arange(8) % 4
        dataset = WaveformDataset(X, y)
        wave, label = dataset[0]
        self.assertEqual(tuple(wave.shape), (205,))
        self.assertEqual(wave.dtype, torch.float32)
        self.assertEqual(label.dtype, torch.int64)
        self.assertEqual(tuple(MLP()(torch.zeros(3, 205)).shape), (3, 4))
        self.assertEqual(tuple(MLP().encode(torch.zeros(3, 205)).shape), (3, 64))

    def test_train_validation_and_early_stopping_path(self):
        seed_everything(42)
        rng = np.random.default_rng(42)
        X = rng.normal(size=(32, 205)).astype(np.float32)
        y = np.arange(32, dtype=np.int64) % 4
        train_loader, val_loader = make_loaders(
            X[:24], y[:24], X[24:], y[24:], batch_size=8, seed=42,
        )
        result = fit(
            MLP(), train_loader, val_loader, epochs=2, patience=1,
            metric_fn=simple_metrics,
        )
        self.assertGreaterEqual(result["best_epoch"], 1)
        self.assertLessEqual(len(result["history"]), 2)
        self.assertEqual(result["y_true"].shape, (8,))
        self.assertEqual(result["y_pred"].shape, (8,))
        self.assertTrue(set(result["y_pred"]).issubset({0, 1, 2, 3}))

    def test_training_entrypoint_uses_shared_metrics_and_saves_validation(self):
        from neural import train

        rng = np.random.default_rng(7)
        X_train = rng.normal(size=(32, 205)).astype(np.float32)
        y_train = (np.arange(32) % 4).astype(np.int64)
        X_val = rng.normal(size=(16, 205)).astype(np.float32)
        y_val = (np.arange(16) % 4).astype(np.int64)
        X_test = rng.normal(size=(4, 205)).astype(np.float32)
        y_test = (np.arange(4) % 4).astype(np.int64)
        ids = (np.arange(32), np.arange(100, 116), np.arange(200, 204))
        shared_data = (X_train, y_train, X_val, y_val, X_test, y_test, *ids)

        with TemporaryDirectory() as tmp:
            with patch.object(train, "load_data", return_value=shared_data), \
                    patch.object(train, "ROOT", Path(tmp)):
                train.main([
                    "mlp", "--epochs", "1", "--patience", "1",
                    "--batch-size", "8", "--device", "cpu", "--run-id", "test_mlp",
                ])

            results = Path(tmp) / "results"
            self.assertTrue((results / "test_mlp_val.json").is_file())
            self.assertTrue((results / "predictions" / "test_mlp_val.csv").is_file())
            self.assertTrue((results / "models" / "test_mlp_best.pt").is_file())
            history_path = results / "training_curves" / "test_mlp_history.csv"
            self.assertTrue(history_path.is_file())
            self.assertEqual(len(history_path.read_text(encoding="utf-8").splitlines()), 2)

            with patch.object(train, "load_data", return_value=shared_data), \
                    patch.object(train, "ROOT", Path(tmp)), \
                    patch.object(train, "fit", side_effect=AssertionError("test mode must not retrain")):
                train.main([
                    "mlp", "--test", "--run-id", "test_mlp",
                    "--batch-size", "8", "--device", "cpu",
                ])
            self.assertTrue((results / "test_mlp_test.json").is_file())
            self.assertTrue((results / "predictions" / "test_mlp_test.csv").is_file())
            import json
            test_record = json.loads((results / "test_mlp_test.json").read_text(encoding="utf-8"))
            self.assertEqual(test_record["settings"]["selected_by"], "validation Macro F1")
            self.assertEqual(test_record["settings"]["validation_run_id"], "test_mlp")


if __name__ == "__main__":
    unittest.main()
