"""将公共数据接口提供的 NumPy 数组转换为 PyTorch 数据集。"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class WaveformDataset(Dataset):
    """返回单条波形和类别标签，不做标准化或幅值变换。"""

    def __init__(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[1] != 205:
            raise ValueError(f"波形应为 (N, 205)，实际形状为 {X.shape}")
        if y.ndim != 1 or len(X) != len(y) or not len(y):
            raise ValueError("标签应为与波形等长的非空一维数组")
        if not np.isfinite(X).all() or not np.isin(y, (0, 1, 2, 3)).all():
            raise ValueError("波形必须为有限数值，标签必须是 0、1、2 或 3")

        self.waveforms = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.labels = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.waveforms[index], self.labels[index]


def make_loaders(X_train, y_train, X_val, y_val, *, batch_size=256, seed=42, num_workers=0):
    """创建打乱训练集、保持顺序的验证集 DataLoader。"""
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size 必须为正数，num_workers 不能为负数")
    train_set = WaveformDataset(X_train, y_train)
    val_set = WaveformDataset(X_val, y_val)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, generator=generator),
        DataLoader(val_set, batch_size=batch_size, shuffle=False,
                   num_workers=num_workers),
    )
