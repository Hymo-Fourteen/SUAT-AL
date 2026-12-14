# 特征后处理 · 配置判定

> 本文件由 `scripts/decide_postprocess.py` 从 `postprocess_probe.csv` 生成；**不重训**，只应用规则。
> 这是**配置选择**，不是研究结论。协议见 `../rationale.md` §6。

- 基准 kind：`l2`
- 负面对照（排除）：`center`
- 训练轴阈值：≥ 10% 相对提升，且需**全部 3 种归一化**同向
- 检索轴阈值：≥ 10% 相对提升，条件同上
- 种子：0；归一化：imagenet, instance, dataset

## 读数（跨 seed 均值）

| norm | kind | `test/top1_micro_all` | `test/knn1_micro_ind` |
|---|---|---:|---:|
| imagenet | l2 | 8.92 | 1.65 |
| imagenet | center ⚠️负面对照 | 3.25 | 1.96 |
| imagenet | center_l2 | 8.93 | 1.96 |
| instance | l2 | 8.05 | 1.26 |
| instance | center ⚠️负面对照 | 5.60 | 1.48 |
| instance | center_l2 | 8.09 | 1.48 |
| dataset | l2 | 8.46 | 1.52 |
| dataset | center ⚠️负面对照 | 1.96 | 1.74 |
| dataset | center_l2 | 8.27 | 1.74 |

## 相对 `l2` 的提升

| kind | 训练·imagenet | 训练·instance | 训练·dataset | 检索·imagenet | 检索·instance | 检索·dataset |
|---|---:|---:|---:|---:|---:|---:|
| center_l2 | +0.1% | +0.5% | -2.2% | +18.4% | +18.1% | +14.0% |

## 结论

- **训练用特征后处理：`l2`**（无候选在全部归一化上达到 10%）
- **检索/诊断用特征后处理：`center_l2`**（`center_l2` 在全部归一化上达阈值）

> 阈值本次取 0.10 / 0.10 仅为**先跑通**；正式取值以 `../rationale.md` §6.7 为准。
