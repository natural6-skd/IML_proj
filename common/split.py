"""只在缺少索引时生成团队共用的分层划分。"""
import numpy as np
from sklearn.model_selection import train_test_split
from .data_loader import SPLIT, N, fingerprint

SEED = 42
KEYS = ("train_idx", "val_idx", "test_idx")


def make_indices(y):
    train, rest = train_test_split(np.arange(len(y), dtype=np.int64),
                                   test_size=0.30, stratify=y, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    return train, val, test


def validate_indices(indices, y):
    for idx, size in zip(indices, (70_000, 15_000, 15_000)):
        if idx.shape != (size,) or idx.dtype.kind not in "iu":
            raise ValueError("划分大小或索引类型不正确")
    if not np.array_equal(np.sort(np.concatenate(indices)), np.arange(N)):
        raise ValueError("索引存在交叉、越界、重复或遗漏")
    for idx in indices:
        expected = np.bincount(y) * len(idx) / N
        if np.max(np.abs(np.bincount(y[idx], minlength=4) - expected)) > 2:
            raise ValueError("各类比例异常，请检查划分")


def get_indices(y, data_hash):
    if SPLIT.exists():
        with np.load(SPLIT, allow_pickle=False) as saved:
            if saved["data_hash"].item() != data_hash or saved["seed"].item() != SEED:
                raise ValueError("数据或种子与共享划分不符，请核对原始文件及顺序")
            indices = tuple(saved[key] for key in KEYS)
            validate_indices(indices, y)
            if saved["index_hash"].item() != fingerprint(*indices):
                raise ValueError("索引发生过变化，请恢复团队共享的 splits.npz")
    else:
        indices = make_indices(y)
        validate_indices(indices, y)
        SPLIT.parent.mkdir(exist_ok=True)
        np.savez_compressed(SPLIT, **dict(zip(KEYS, indices)), seed=SEED,
                            data_hash=data_hash, index_hash=fingerprint(*indices))
    return indices
