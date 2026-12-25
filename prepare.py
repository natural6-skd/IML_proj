"""在项目根目录运行 python prepare.py，核对数据并生成缓存和共享划分。"""
import numpy as np
from common.data_loader import load_raw_data, fingerprint
from common.split import get_indices


def main():
    X, y, ids = load_raw_data()
    indices = get_indices(y, fingerprint(X, y, ids))
    print("X, y, IDs:", X.shape, y.shape, ids.shape)
    print("Class counts:", np.bincount(y))
    rows = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    print("Duplicate waveforms (float32):", len(rows) - len(np.unique(rows)))
    for name, idx in zip(("Train", "Validation", "Test"), indices):
        print(name, len(idx), "first IDs:", ids[idx[:5]])
    print("Split ID:", fingerprint(*indices)[:16])
    print("OK")


if __name__ == "__main__":
    main()
