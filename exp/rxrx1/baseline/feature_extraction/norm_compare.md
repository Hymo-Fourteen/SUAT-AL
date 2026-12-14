# 输入归一化 · 配置判定

> 本文件由 `scripts/decide_norms.py` 从 `norm_compare.csv` 生成；**不重训**，只应用规则。
> 这是**配置选择**，不是研究结论。协议见 `../rationale.md` §5。

- 主读数：`test/top1_micro_all`（跨 seed 均值 ± 标准差）
- 种子：0, 1
- 规则 2 门槛 `--min-relative-gain` = **0.10**；规则 1 下限 `--floor` = 0.01；兜底 `--fallback` = `dataset`

## 读数

| norm | `test/top1_micro_all` | `test/top1_micro_ind` | `test/recall_macro_all` | `test/knn1_micro_ind` | `test/top1_exp_worst_all` |
|---|---:|---:|---:|---:|---:|
| imagenet | 8.72 ± 0.29 | 10.22 ± 0.25 | 6.63 ± 0.22 | — | 1.78 ± 0.03 |
| instance | 8.43 ± 0.53 | 9.97 ± 0.52 | 6.25 ± 0.52 | — | 1.74 ± 0.26 |
| dataset | 8.17 ± 0.41 | 9.58 ± 0.36 | 6.07 ± 0.42 | — | 1.64 ± 0.17 |

## 结论

- 最优：`imagenet` = 8.72%
- 相对领先次优：+3.5%
- **规则 3：最大差距仅 +3.5% < 10% → 采用 `dataset`**
- **选定输入归一化：`dataset`**

> 阈值本次取值仅需**先跑通**；正式取值以 `../rationale.md` §5 为准。
