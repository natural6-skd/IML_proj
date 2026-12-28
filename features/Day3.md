# 12 月 27 日 · B 组验证实验与错例记录

## 复现

在仓库根目录使用已安装 requirements.txt 的 Python 环境，先运行 python prepare.py 核对 ce9ace5349009550。若需从头跑 B 组全部验证实验与图表，可运行 python -m features.all_val。重复运行会更新同名本地结果。

仅补跑 Day 3 时使用以下命令。已有 B3_combined_val.csv 时跳过第一条。

~~~sh
python -m features.run --runs B3_combined
python -m features.padding
python -m features.analysis
python summarize.py
python -m unittest -q test_common features.test_features
~~~

验证指标及参数保存在 `results/` 下各编号的 JSON，逐条预测在 `results/predictions/`，图在 `results/figures/`。

## 最终评估（仅供全组冻结模型后由 A 运行）

若选定 B3，以下命令保持 70,000 条训练样本和原有参数不变，仅将评价对象改为留出的测试集。默认验证流程不会调用这些命令。`--test` 必须配合单个明确指定的模型，避免批量在测试集上比较候选方案。

~~~sh
python -m features.run --runs B3_combined --test
python summarize.py --split test
python -m features.analysis --test-predictions results/predictions/B3_combined_test.csv
~~~

测试结果单独写入 `results/B3_combined_test.json` 和上面的 CSV，图为 `results/figures/cases_B3_combined_test.png`。如果 A 已生成最终预测，直接运行最后一条并替换路径即可，无须重新训练。支持其他路线使用公共 `save_results` 生成的三列 CSV，要求包含完整测试集 ID 和一致的真实标签。绘图脚本按 ID 对齐，行顺序可不同。

## 末尾连续零

B1 统计所有零，B6 仅从末端往前数连续的精确零。检查长度线索本身能提供多少分类信息。B6 用单列浅决策树，预设最大深度 3。B7 复现原始 RF 后，仅改变输入处理。删掉末尾零，保留中间零，在剩余区间上等距线性插值为 205 点。全零保持全零，单点重复。RF 均为 100 棵树、不限深度、不加权，随机种子 42，训练 70,000 条，验证 15,000 条。

| 验证集，单位 % | Macro F1 | R0 | R1 | R2 | R3 |
|---|---:|---:|---:|---:|---:|
| B6_zeros |40.30|83.84|0.00|8.12|84.67|
| B7_raw |94.22|99.74|70.22|96.29|98.21|
| B7_stretch |93.33|99.56|67.42|95.40|97.21|
| B3_combined（此前候选）|95.29|99.81|75.47|96.90|98.47|

- B6_zeros.png 按类归一化。训练集四类末尾零中位数为 89、88、80、74。类别 3 中间一半集中在 70–78，类别 0 和 1 分别为 66–103 和 56–101。浅树对 3 类召回较高，但从未预测 1 类。不能据此断言长度对 1 类完全无用。
- 与 B7_raw 按 ID 对照，B7_stretch 纠正 67 条、新增 145 条错误，类别 1 正确数由 375 降至 360。仅凭观测无法确认哪些零是填充。插值还会改变时间尺度、斜率与采样位置，不能将 0.89 个百分点的差距全部归因于长度，也不能断言数据泄漏。
- B3 相对 B7_raw 纠正 112 条、新增 57 条错误。建议保留 B3 作为 B 组候选，不根据本次探索继续调参。

## 表示与错误

pca_handcrafted.png 用 B2 的 34 列。标准化和 PCA 仅在训练集拟合。pca_ids.csv 已验证与 A 的种子 42、无放回抽取的 3,000 个验证 ID 及顺序一致。使用 A 的颜色。PC1 和 PC2 共解释约 48.0% 方差，0 和 1 在二维中有重叠，不能直接推断原空间的可分性。

cases_B3_combined_val.png 按 B3 验证混淆矩阵选择最高频错误 1 → 0，占 122/256 次误判。中列按这组错误的末尾零数量排序，抽取约 25%、50%、75% 位置。左右列分别从正确预测的 1、0 中找原波形欧氏距离最近的样本，因此会强调相似性，不能代表总体。第三行 ID 1787 与 57153 都有起点尖峰、随后低幅区间和接近下标 80 的第二个峰，末尾零为 112 和 114。相似性提供排查方向，不能证明 RF 的决策依据。最终模型错例须以 A 的实际预测另行核对。
