"""用小型合成数据验证 C 的 Dataset、MLP 和训练循环。"""

import unittest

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


if __name__ == "__main__":
    unittest.main()
