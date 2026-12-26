# C 的实验记录

此文件按实验顺序记录神经网络路线的设置和观察。验证阶段只使用共享训练集与验证集。共享测试集暂未使用。

## C0：MLP 基线

- **目的**：检验全连接网络能否直接从 205 个采样点学习四分类边界，为后续 1D-CNN 建立参照。
- **数据划分**：训练集 70,000 条，验证集 15,000 条，Split ID `ce9ace5349009550`。
- **模型与训练**：`205 → 128 → 64 → 4`，隐藏层使用 ReLU，Cross Entropy Loss，Adam，学习率 `0.001`，batch size `256`，最多 20 epochs，early-stopping patience `5`，seed `42`。
- **验证结果**：Accuracy `97.35%`，Macro F1 `93.09%`。各类 Recall 为 Class 0 `99.07%`、Class 1 `69.29%`、Class 2 `96.76%`、Class 3 `97.25%`。
- **观察**：最佳验证 Macro F1 出现在第 20 轮，即本次设置的训练轮数上限。相较组内提供的原始 Random Forest 参考值，Macro F1 低约 `1.13` 个百分点，Class 1 Recall 低约 `0.93` 个百分点。本轮 MLP 未超过参考模型。
- **下一步**：实现基础 1D-CNN，保持相同数据划分和评估接口，再根据验证结果决定后续对照因素。
- **运行产物**：本地 `results/C0_mlp_val.json`、`results/predictions/C0_mlp_val.csv`、`results/training_curves/C0_mlp_history.csv`。这些完整产物受 `.gitignore` 排除，当前提交保留本摘要记录。
