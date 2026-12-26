"""适用于原始心跳波形的神经网络模型。"""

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
