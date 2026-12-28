# 心跳信号分类 · CS182 Problem 11

给定 205 个采样点，预测类别 0、1、2 或 3。主指标为 Macro F1，同时比较每类召回率。训练数据来自课程提供的天池心跳信号分类数据包。

## 第一次使用

用 Python 3.10 或更高版本，在本文件所在目录运行命令。把原始 `11-heartbeat.zip` 放在本目录或上一级目录即可，不必解压。已有解压数据时也可使用 `data/train.csv`，该文件优先。数据放在其他位置时可通过环境变量 `HEARTBEAT_SOURCE` 指向 CSV 或压缩包。

```bash
python -m pip install -r requirements.txt
python prepare.py
python -m unittest -v test_common
```

已有依赖时可跳过安装。实测环境为 Python 3.13.9、NumPy 2.3.5、scikit-learn 1.7.2 和 Matplotlib 3.10.6。首次运行会生成本地缓存 `data/processed.npz`。预期输出如下。

```text
Class counts: [64327  3562 14199 17912]
Train 70000 first IDs: [12535 32116 67050  6510 88112]
Validation 15000 first IDs: [58451 88561  2121 82635 24265]
Test 15000 first IDs: [97071 65725 31831 80384  7198]
Split ID: ce9ace5349009550
OK
```

请提交代码和 `data/splits.npz`。原始数据、缓存、实验结果默认由 `.gitignore` 排除。划分文件已经随包提供，缺失时程序按种子 42 重新分层生成。若编号不一致，先核对数据源，再恢复组内共享的索引。

## 团队接口

- A 维护 `common/` 公共模块和 `traditional/` 原始信号模型。
- B 在 `features/` 下做统计特征、形态特征与消融，第一轮沿用 A 的 100 棵树、不限深度、不加权、随机种子 42。
- C 在 `neural/` 下比较 MLP、1D-CNN 和加权损失。卷积输入可用 `torch.from_numpy(X_train).unsqueeze(1)` 转为三维张量。

```python
from common.data_loader import load_data
from common.metrics import evaluate, save_results

X_train, y_train, X_val, y_val, X_test, y_test = load_data()
# 需要按 ID 保存预测时使用以下形式
X_train, y_train, X_val, y_val, X_test, y_test, train_ids, val_ids, test_ids = load_data(return_ids=True)
```

X 的形状为 (N, 205)，类型为 float32。y 和 ID 为一维 int64 数组。ID 仅用于对齐样本。保留末尾零和原始幅值，标准化和 PCA 等变换只在训练集上拟合。验证集用于调参，方案确定后再评估留出的测试集。无标签的 testA.csv 不参与本地评估。

```python
# 在已有验证集预测 y_pred 后运行。传入一维类别编号，顺序与 val_ids 相同。
scores = evaluate(y_val, y_pred)
print(scores["macro_f1"], scores["recall_1"])
save_results("B1_stats", "val", val_ids, y_val, y_pred, settings={"seed": 42})
```

每次新实验使用独立编号。同名同子集会覆盖上次结果。混淆矩阵的行表示真实类别，列表示预测类别。逐样本预测保存在 `results/predictions/`，参数与指标保存在 `results/` 下的 JSON。每次记录改动理由、指标变化、失败原因和下一步计划。

## A 的实验命令

```bash
python -m traditional.explore
python -m traditional.train dummy
python -m traditional.train lr --C 1
python -m traditional.train rf --jobs 4
python -m traditional.train rf --weight balanced --jobs 4
python summarize.py
```

第一条命令在 `results/figures/` 生成训练集分布、示例波形、平均波形及验证集 PCA 图。B 和 C 可按其中的 `pca_ids.csv` 选取相同的 3,000 条验证样本。最后一条命令汇总生成 `results/summary_val.csv`，常见误判方向按误判条数统计。把 B、C 用相同接口得到的 JSON 放进 `results/` 即可一并汇总。

### 后续对照实验

每轮只改一个因素。可以先比较树深 10、20、30 和默认不限深度，再固定深度比较 50、100、200 棵树。每次先检查训练和验证 Macro F1，再看各类召回率与类别 1 的精确率。可按以下示例修改参数。

```bash
python -m traditional.train rf --depth 20 --trees 100
python -m traditional.train lr --C 0.1
python summarize.py
```

## C 的神经网络实验

神经网络依赖 PyTorch。先运行下面的测试确认 Dataset、MLP 前向计算和训练验证循环正常：

```bash
python -m unittest -v test_neural
```

数据已按 RUN.md 开头的步骤准备好后，只用共享训练集训练、用共享验证集早停和评估：

```bash
python -m neural.train mlp --epochs 20 --patience 5 --batch-size 256 --lr 0.001 --seed 42
```

基线结构为 `205 → 128 → 64 → 4`，使用 ReLU、交叉熵和 Adam。验证指标及逐样本预测写入 `results/`，逐轮训练/验证 loss 和 Macro F1 写入 `results/training_curves/C0_mlp_history.csv`，曲线图写入 `results/figures/C0_mlp_training_curve.png`。训练脚本不会将测试集传入模型或计算测试指标。若运行环境没有 GPU，可使用 `--device cpu`。

基础 1D-CNN 使用两层 `Conv1d + ReLU + MaxPool1d`，通道数为 16 和 32，最后使用 64 维隐藏层分类：

```bash
python -m neural.train cnn --epochs 20 --patience 5 --batch-size 256 --lr 0.001 --seed 42 --run-id C1_cnn
```

每轮只改变一个因素。卷积核大小和 Dropout 对照可以使用：

```bash
python -m neural.train cnn --kernel-size 3 --epochs 20 --patience 5 --seed 42 --run-id C2_cnn_k3
python -m neural.train cnn --kernel-size 9 --epochs 20 --patience 5 --seed 42 --run-id C2_cnn_k9
python -m neural.train cnn --dropout 0.30 --epochs 20 --patience 5 --seed 42 --run-id C3_cnn_dropout
```

类别加权只改变损失函数，权重由训练集频率计算：

```bash
python -m neural.train cnn --weighted --epochs 20 --patience 5 --seed 42 --run-id C4_cnn_weighted
```

在确定代表模型后，可导出 3,000 个验证样本的 CNN 隐藏表示二维 PCA：

```bash
python -m neural.train cnn --epochs 20 --patience 5 --seed 42 --run-id C1_cnn_pca --pca --pca-samples 3000
```

PCA 的 CSV、图像和抽样位置保存在 `results/figures/`。抽样位置按验证集顺序记录，之后可以与其他成员使用的验证样本对齐。

### C 的最终测试

最终测试只加载验证阶段保存的最佳模型权重，不会重新训练或根据测试集选择参数。C2 k9 的权重尚未保存时，先用完全相同的参数重跑验证选模：

```bash
python -m neural.train cnn --kernel-size 9 --epochs 20 --patience 5 --batch-size 256 --lr 0.001 --seed 42 --device cpu --run-id C2_cnn_k9
```

该命令会根据验证 Macro F1 保存 `results/models/C2_cnn_k9_best.pt`。然后运行一次最终测试：

```bash
python -m neural.train cnn --test --run-id C2_cnn_k9 --device cpu
```

结果写入 `results/C2_cnn_k9_test.json` 和 `results/predictions/C2_cnn_k9_test.csv`。测试模式从关联的验证 JSON 读取网络结构，并加载对应的最佳 checkpoint。

只在组内确定最终方案后，给所选模型和简单基线的训练命令追加 `--test`，最后运行 `python summarize.py --split test`。测试集指标单独保存。根据最终混淆矩阵选出常见误判方向，在预测 CSV 中按样本 ID 找到真实波形并比较。

课程允许 AI 辅助编程，报告和展示幻灯片由组员自行完成。
