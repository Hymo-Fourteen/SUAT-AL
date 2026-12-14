# feature_extraction — 特征素材库

> **这不是实验。** 本目录是**素材/基础设施**：为 `03` 及其后所有实验提供
> 预计算的 DINOv3 特征。它不做判定、不产出结论、不参与实验清单编号。
>
> 之所以单独建目录，是为了让"素材生成"与"实验"分开管理：
> `common/` 放通用代码，`configs/` 放共享配置，本目录放**数据产物**。

---

## 1. 这里有什么

```
feature_extraction/
├── README.md          ← 本文件（素材清单与用法）
├── spec.md            ← 提取规格（参数、范围、产物字段）
├── rationale.md       ← 为什么这样提取（含归一化选择的依据）
├── scripts/
│   ├── run_extraction.py        ← 编排：拟合统计量 / 批量提取 / 拼 train_all
│   ├── measure_norms.py         ← **测量**：归一化三选一（无阈值）
│   ├── decide_norms.py          ← **判定**：读 norm_compare.csv → 结论
│   ├── measure_postprocess.py   ← **测量**：特征后处理 3×3（无阈值）
│   └── decide_postprocess.py    ← **判定**：读 postprocess_probe.csv → 结论
├── features/          ← **唯一特征库**，按归一化方案分子目录
│   ├── imagenet/      ← ImageNet 均值方差
│   │   ├── train_site1.npz
│   │   ├── train_site2.npz
│   │   ├── val.npz
│   │   ├── test.npz
│   │   └── train_all.npz
│   ├── instance/      ← 逐图逐通道标准化
│   │   ├── train_site1.npz
│   │   ├── train_site2.npz
│   │   ├── val.npz
│   │   ├── test.npz
│   │   └── train_all.npz
│   └── dataset/       ← RxRx1 自身统计量
│       ├── norm_stats.json   ← 该方案的统计量落盘处
│       ├── train_site1.npz
│       ├── train_site2.npz
│       ├── val.npz
│       ├── test.npz
│       └── train_all.npz
├── checkpoints/       ← 可训练权重（仅测量用，见 §7.3）
├── norm_compare.csv / .md              ← 归一化：测量产物 / 判定报告
├── postprocess_probe.csv / .md         ← 后处理：测量产物 / 判定报告
└── run.log
```

**目录规则**：一种归一化方案 = 一个子目录。目录名即 `--norm` 取值。
特征文件名只用 split 规范名，不带归一化后缀——归一化信息由所在目录承载。
`norm_stats.json` 只属于 `dataset` 方案，因此放在 `dataset/` 下。

## 2. 三种归一化方案

| `--norm` | 定义 | 实测输入均值 (R/G/B) | 实测输入标准差 |
|---|---|---|---|
| `imagenet` | `(x/255 − [.485,.456,.406]) / [.229,.224,.225]` | −1.98 / −1.85 / −1.78 | 0.19 / 0.31 / 0.21 |
| `instance` | 每图每通道独立 `(x − mean) / std` | 0 / 0 / 0 | 0.97 / 0.98 / 0.98 |
| `dataset` | `(x/255 − μ) / σ`，μ/σ 由 RxRx1 训练集拟合 | −0.08 / 0.11 / −0.05 | 0.74 / 1.17 / 0.77 |

RxRx1 是荧光显微图，原始通道均值极低（R=0.023 / G=0.065 / B=0.041），
与 ImageNet 的自然图像分布差异极大——这正是必须把三种方案都跑一遍的原因。
选择依据见 `rationale.md` §5（阈值取值）；测量用 `scripts/measure_norms.py`，
判定用 `scripts/decide_norms.py`。
注意：**特征层面的后处理（去均值）是另一个正交轴**，见 `rationale.md` §6。

## 3. 现有的特征

| split | 图像 | `imagenet` | `instance` | `dataset` |
|---|---:|---|---|---|
| `train_site1` | 40,612 | ✅ | ✅ | ✅ |
| `train_site2` | 40,612 | ✅ | ✅ | ✅ |
| `val` | 9,854 | ✅ | ✅ | ✅ |
| `test` | 34,432 | ✅ | ✅ | ✅ |
| `train_all` | 81,224 | ✅（由前两者拼接） | ✅ | ✅ |

合计 125,510 张 = RxRx1 全量，**三种归一化全部就绪**（共 15 个文件、1.7 GB）。
每个方案 563 MB；`imagenet` 先提取，`instance`/`dataset` 于 2026-12-13 完成（各 34.9 / 34.7 分钟）。

**三方案确实是不同的特征**（`test` 逐样本余弦）：`imagenet↔instance` 0.890、
`imagenet↔dataset` 0.929、`instance↔dataset` 0.923。特征仍高度相关，但差异足以影响下游性能。

## 4. 怎么用

任何实验脚本都通过 `--cache` 指向 `features/`，再用 `--norm` 选方案：

```python
from exp.rxrx1.baseline.common import l2_normalize
import numpy as np

d = np.load("exp/rxrx1/baseline/feature_extraction/features/"
            "imagenet/train_all.npz", allow_pickle=True)
X = l2_normalize(d["X"].astype(np.float32))   # 注意：缓存里是**原始**特征，未做 L2
y = d["y"]                                    # 原始 sirna_id (0..1138)
```

或用 `common/build_features.py` 的辅助函数，避免手写路径：

```python
from exp.rxrx1.baseline.common.build_features import (
    DEFAULT_OUT, cache_path, load_norm_stats)

f = cache_path(DEFAULT_OUT, "train_all", "imagenet")   # features/imagenet/train_all.npz
stats = load_norm_stats(DEFAULT_OUT)                   # features/dataset/norm_stats.json
```

`common/build_features.py` 与 `02_osdal_baseline/scripts/run_osdal.py` 的默认
`--out` / `--cache` 已指向这里。

## 5. 生成 / 扩展

```bash
cd /home/yuxuan/my_project/SUAT-AL
source /data/yuxuan/miniconda3/etc/profile.d/conda.sh && conda activate joda-cuda

# 拟合 dataset 归一化统计量（CPU，约 1 分钟）
#   产物：features/dataset/norm_stats.json
python exp/rxrx1/baseline/feature_extraction/scripts/run_extraction.py --fit-norm

# 提取新归一化（GPU）
#   产物：features/<norm>/<split>.npz
python exp/rxrx1/baseline/feature_extraction/scripts/run_extraction.py \
    --norms instance dataset --device cuda

# 拼接 train_all（CPU，秒级）
python exp/rxrx1/baseline/feature_extraction/scripts/run_extraction.py --assemble

# 归一化准备性测量（CPU）
#   ① 测量：产出 norm_compare.csv（加 --no-knn 可只跑训练轴）
python exp/rxrx1/baseline/feature_extraction/scripts/measure_norms.py --device cpu
#   ② 判定：只读 CSV，秒级；阈值取值见 rationale.md §5.3
python exp/rxrx1/baseline/feature_extraction/scripts/decide_norms.py
```

## 6. 三条使用约束

1. **缓存里的 `X` 是原始 pooled 特征，未做 L2**（范数 ≈ 10.5）。
   L2 / 中心化 / 白化一律在**使用侧**做——这样换后处理不用重算特征。
2. **不同归一化的特征不可混用**。同名文件散落在 `<norm>/` 子目录下，
   路径里的目录名就是方案名；加载时务必核对 `--norm` 与目录一致。
3. **`train_site2` 与 `train_site1` 共享同一批 40,612 个 well**（另一视野）。
   它只能作 seen-well 探针，不能作为独立测试集（见 `../METRICS.md` §1.1）。
   用 `train_all` 训练时它完全泄漏，必须停用。

---

## 7. 本目录下的两项测量

本目录是**素材库**，两项测量都只产出**配置决定**，不产出研究结论。

每项测量都拆成两个脚本，分工固定：

| 层 | 做什么 | 允许含阈值吗 |
|---|---|---|
| `measure_*.py` | 训练、评测、算指标、写长表 `.csv` | ❌ **不允许** |
| `decide_*.py` | 只读 `.csv`，按规则写 `.md` 结论 | ✅ 但取值由 `rationale.md` 声明、CLI 复述 |

这样改阈值不必重跑测量（秒级重新判定）。

| 测量 | 测量脚本 | 判定脚本 | 问题 | 产物 | 状态 |
|---|---|---|---|---|---|
| **输入归一化** | `scripts/measure_norms.py` | `scripts/decide_norms.py` | 送进 backbone 前用哪种归一化 | `norm_compare.csv` / `.md` | ⬜ 未跑 |
| **特征后处理** | `scripts/measure_postprocess.py` | `scripts/decide_postprocess.py` | 送进分类器前要不要去均值 | `postprocess_probe.csv` / `.md` | ✅ 9 格完成 |

### 7.1 输入归一化

- 自变量：`imagenet` / `instance` / `dataset`
- 固定：`train_site1` 全 1,139 类、01 v0.2c 分类器、CPU、早停于 `val`
- 主读数：`test/top1_micro_all`；辅助：`top1_micro_ind` / `recall_macro_all` /
  `knn1_micro_ind` / `top1_exp_worst_all`
- 协议与**阈值取值**：[`rationale.md`](rationale.md) §5
- 判定链：`measure_norms.py` → `norm_compare.csv` → `decide_norms.py` → `norm_compare.md`
- 判定参数：`--min-relative-gain` / `--floor` / `--fallback`（默认 0.10 / 0.01 / `dataset`）

### 7.2 特征后处理

- 自变量：`l2` / `center` / `center_l2` × 3 种归一化 = 9 格
  （`center` 是**负面对照**，由 `--exclude center` 显式排除）
- 已固定的两条配置：`03` 训练用 **`l2`**；kNN / 原型 / 余弦检索类诊断用 **`center_l2`**
- 完整协议、读数与局限：[`rationale.md`](rationale.md) §6
- 判定链：`measure_postprocess.py` → `postprocess_probe.csv` →
  `decide_postprocess.py` → `postprocess_probe.md`
- 判定参数：`--min-train-gain` / `--min-knn-gain`（默认均 0.10）

### 7.3 `checkpoints/` 的定位

| 目录 | 内容 |
|---|---|
| `checkpoints/postprocess_probe/` | 9 个 `.pt`，各 3.13 MB（共 29 MB） |

存 ckpt 的目的**不是**省重训时间（CPU probe 重训只需几分钟且结果逐位相同），
而是：① 报告里的数字能回溯到确切权重；② `architecture` + `postprocess.mu` 与
`state_dict` 锁在一起，杜绝“`center_l2` 训的模型配 `l2` 特征推理”这类错配；
③ 不重训即可做事后诊断。**ckpt 不参与任何判定**。schema 见 `../common/checkpoint.py`。
