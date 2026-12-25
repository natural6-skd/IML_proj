"""B1: amplitude statistics only. Run from the repository root with python -m features.stats."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from common.data_loader import load_data
from common.metrics import evaluate, save_results
from common.split import SEED

NAMES = ("min", "max", "mean", "std", "q25", "median", "q75", "q95",
         "iqr", "skewness", "excess_kurtosis", "zero_fraction")


def extract_stats(X):
    """Keep all 205 points including padding. Constant signals get zero for both shape moments."""
    x = np.asarray(X, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 205 or not np.isfinite(x).all():
        raise ValueError("Expected finite N x 205 waveforms")
    mean, std = x.mean(axis=1), x.std(axis=1)
    lo, hi = x.min(axis=1), x.max(axis=1)
    q25, median, q75, q95 = np.percentile(x, [25, 50, 75, 95], axis=1)
    varying = hi > lo
    z = (x - mean[:, None]) / np.where(varying, std, 1)[:, None]
    z[~varying] = 0
    z2 = z * z
    skew = (z2 * z).mean(axis=1)
    kurt = np.where(varying, (z2 * z2).mean(axis=1) - 3, 0)
    features = np.column_stack((lo, hi, mean, std, q25, median, q75, q95,
                                q75 - q25, skew, kurt, (x == 0).mean(axis=1)))
    if not np.isfinite(features).all():
        raise ValueError("Non-finite statistical features")
    return features


def main():
    X, y, V, v, _, _, _, val_ids, _ = load_data(return_ids=True)
    train, val = extract_stats(X), extract_stats(V)
    ranges = {}
    for name, matrix in (("train", train), ("val", val)):
        ranges[name] = {key: [float(col.min()), float(col.max())]
                        for key, col in zip(NAMES, matrix.T)}
        print(name, matrix.shape, ranges[name])
    model = RandomForestClassifier(n_estimators=100, max_depth=None, class_weight=None,
                                   random_state=SEED, n_jobs=4)
    model.fit(train, y)
    settings = dict(seed=SEED, rf=model.get_params(), features=NAMES, ranges=ranges,
                    reason="固定 A2 的随机森林配置，检验仅保留幅值分布、去掉时间顺序后的分类能力。",
                    train_macro_f1=evaluate(y, model.predict(train))["macro_f1"])
    print("Train Macro F1", settings["train_macro_f1"])
    print(save_results("B1_stats", "val", val_ids, v, model.predict(val), settings=settings))


if __name__ == "__main__":
    main()
