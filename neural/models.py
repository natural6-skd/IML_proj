"""适用于原始心跳波形的神经网络模型。"""

import torch
from torch import nn


class MLP(nn.Module):
    """周五基线：205 -> 128 -> 64 -> 4 的全连接网络。"""

    def __init__(self, input_dim=205, hidden_dims=(128, 64), num_classes=4):
        super().__init__()
        if input_dim <= 0 or num_classes <= 1 or not hidden_dims or any(width <= 0 for width in hidden_dims):
            raise ValueError("网络维度必须为正数，且至少包含一个隐藏层")

        layers = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(previous, num_classes)

    def encode(self, waveforms):
        """返回最后一个隐藏层向量，供后续表示分析使用。"""
        return self.encoder(waveforms)

    def forward(self, waveforms):
        return self.classifier(self.encode(waveforms))


class CNN1D(nn.Module):
    """基础一维卷积分类器，显式利用相邻采样点的局部形状。"""

    def __init__(self, input_length=205, num_classes=4, kernel_size=5, dropout=0.0):
        super().__init__()
        if input_length <= 0 or num_classes <= 1:
            raise ValueError("输入长度必须为正数，类别数必须大于 1")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("卷积核大小必须为正奇数")
        if not 0 <= dropout < 1:
            raise ValueError("Dropout 概率必须在 [0, 1) 内")

        padding = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        with torch.no_grad():
            flattened = self.features(torch.zeros(1, 1, input_length)).flatten(1).shape[1]
        self.encoder = nn.Sequential(
            nn.Linear(flattened, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(64, num_classes)

    def encode(self, waveforms):
        """返回卷积和全连接层得到的 64 维隐藏表示。"""
        if waveforms.ndim == 2:
            waveforms = waveforms.unsqueeze(1)
        if waveforms.ndim != 3 or waveforms.shape[1] != 1:
            raise ValueError("CNN 输入应为 (N, 205) 或 (N, 1, 205)")
        return self.encoder(self.features(waveforms).flatten(1))

    def forward(self, waveforms):
        return self.classifier(self.encode(waveforms))
