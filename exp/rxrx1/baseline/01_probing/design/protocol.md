# 01 · Probing — 冻结特征可用性探针

> **本文件只写参数与配置。** 为什么这样设计、备选方案与取舍见 [`rationale.md`](rationale.md)。

---

## 1. 定位

| 项 | 值 |
|---|---|
| 实验编号 | 01 |
| 目录 | `exp/rxrx1/baseline/01_probing/` |
| 类型 | 一次性探针（不是 AL 实验，无查询循环） |
| 产出用途 | 为 `02_osdal_baseline` 与后续全部实验**确定输入配置** |

---

## 2. 输入

### 2.1 backbone

| 项 | 值 |
|---|---|
| 变体 | `DinoV3B` |
| timm 名 | `vit_base_patch16_dinov3.lvd1689m` |
| 权重 | `/data/yuxuan/models/hf_cache/`（预训练 LVD-1689M） |
| 状态 | **冻结**（`requires_grad=False`），`eval()` |
| 输出 | pooled 特征，维度 **768** |
| patch size | 16 |
| 参数量 | 85.6 M（可训练 0） |

### 2.2 数据

| split | 定义 | 角色 | 样本数 |
|---|---|---|---|
| `pool` | `dataset==train & site==1`，且类别 ∈ InD696 | 线性分类器**训练集** | ≈ 26,018 |
| `id_test` | `dataset==train & site==2`，同上类别 | 同分布评估 | ≈ 26,018 |
| `ood_test` | `dataset==test`，同上类别 | 跨 experiment 评估 | ≈ 22,000 |

- InD 类别：`baseline/configs/ind696.json`（B60 协议，696 类 = 665 treatment + 31 control）
- 标签：原始 `sirna_id` → 重映射为 `0..695`（按 `ind696.json` 顺序）
- 图像：`data/wilds/rxrx1_v1.0`，走 memmap 缓存（23 GB，`sample_size=256`）

### 2.3 输入分辨率

**固定 256×256。** 224 / 384 本轮不测。

### 2.4 自变量：归一化方式

| 取值 | 定义 |
|---|---|
| `imagenet` | `(x/255 - [0.485,0.456,0.406]) / [0.229,0.224,0.225]`，DINOv3 官方预处理 |
| `instance` | 逐图逐通道 `(x - mean_c) / std_c`，即 RxRx1 惯用的实例标准化 |

### 2.5 固定项

| 项 | 值 |
|---|---|
| batch size（特征提取） | 128 |
| num workers | 8 |
| 数据增强 | 无（纯 eval transform） |
| 特征后处理 | L2 归一化（`z / ||z||₂`），零向量保护 `eps=1e-8` |

### 2.6 线性分类器

| 项 | 值 |
|---|---|
| 结构 | `nn.Linear(768, 696)`，无 bias 之后接 softmax（实现为 `Linear` + `CrossEntropyLoss`） |
| 初始化 | 默认 |
| 优化器 | Adam，`lr=1e-3`，`weight_decay=1e-4` |
| batch | 1024 |
| epoch | 50 |
| 早停 | 无（固定 epoch，保证两配置可比） |
| seed | 0 |

---

## 3. 评估指标

在每个配置 × 每个评估 split 上计算：

| 指标 | 定义 |
|---|---|
| `acc` | 微平均准确率（pooled） |
| `balanced_acc` | 696 类的宏平均召回 |
| `f1_macro` | 696 类的宏平均 F1 |
| `acc_avg_exp` | 各 `experiment` 准确率的算术平均 |
| `acc_worst_exp` | 最差 `experiment` 的准确率 |
| `n_zero_recall` | 召回为 0 的类别数 |

---

## 4. 运行

```bash
cd /home/yuxuan/my_project/SUAT-AL
source /data/yuxuan/miniconda3/etc/profile.d/conda.sh && conda activate joda-cuda

python exp/rxrx1/baseline/01_probing/scripts/run_probe.py \
    --norms imagenet instance \
    --splits pool id_test ood_test \
    --device auto
```

常用变体：

```bash
# 只重算分类器（复用已缓存特征）
python exp/rxrx1/baseline/01_probing/scripts/run_probe.py --skip-extract

# 只跑某一个归一化
python exp/rxrx1/baseline/01_probing/scripts/run_probe.py --norms instance
```

---

## 5. 产物

| 路径 | 内容 |
|---|---|
| `results/features/<norm>_<split>.npz` | 特征（`X` float32 `[N,768]`）+ 标签 + experiment 名 |
| `results/probe_matrix.csv` | 一行 = 一个（归一化 × split）组合的全部指标 |
| `results/probe_matrix.md` | 同上，Markdown 表格（供报告直接引用） |
| `results/run.log` | 完整 stdout |

---

## 6. 判定规则（**预先写定，事后不得修改**）

探针结束后的配置选择：

1. 若某归一化在 `id_test` 与 `ood_test` 上的 `acc` 同时领先另一种 ≥ 5 个百分点 → **选它，作为后续全部实验的输入配置**。
2. 若领先 < 5 百分点 → 视作"无显著差异"，**沿用 `instance`**（与 RxRx1 既有实践一致，减少变量）。
3. 两者 `acc` 均 < 10% → backbone 或链路有问题，**停止后续实验**并排查。

---

## 7. v0.2 变更记录：引入可训练投影头（2026-12-07）

### 7.1 变更原因

v0.1 的分类器是**单层线性头**（768 → 696）。经与用户确认，此前所说的
"投影头"**不是口误**——目标架构是：

```
DINOv3 (frozen) → z(768) → MLP 投影头（可训练）→ z' → 线性分类头（可训练）→ logits
```

即 backbone 与分类头之间应有一个可训练的 MLP 投影层。v0.1 缺少这一层。

### 7.2 新的分类器定义（v0.2）

| 项 | 定义 |
|---|---|
| backbone | DINOv3-B/16，**冻结**，输出 768 维（与 v0.1 相同） |
| 投影头 | `Linear(768→h1) → GELU → [Linear(h1→h2) → GELU →] …`，**可训练** |
| 投影输出 | `z'`，默认**不做** L2 归一化（`--proj-normalize` 可开） |
| 分类头 | `Linear(d_proj → 696)`，**可训练** |

### 7.3 实验矩阵（v0.2）

变量：投影头结构

| 代号 | 结构 | 投影参数量 |
|---|---|---|
| `linear` | 无投影（= v0.1 baseline） | 0 |
| `p256` | 768 → 256 | 197k |
| `p512-256` | 768 → 512 → 256 | 525k |
| `p1024-256` | 768 → 1024 → 256 | 1.05M |
| `p1024-512-256` | 768 → 1024 → 512 → 256 | 1.58M |

控制变量：

| 项 | 值 |
|---|---|
| 输入特征 | 复用 v0.1 缓存的 `results/features/*.npz`（**不重跑 backbone**） |
| 归一化 | `imagenet`（v0.1 中 id_test 8.33% 优于 instance 7.66%） |
| lr | 1e-3 与 1e-2 各跑一遍 |
| weight_decay | **0**（v0.1 已证明 1e-4 会摧毁训练，见 DIAGNOSIS.md） |
| epoch | 200 |
| batch | 1024 |
| seed | 0 |

### 7.4 额外记录

投影后的特征空间（`z'`）要额外报告三项，供第二阶段支持域设计参考：

1. 各向异性 `‖μ‖ / mean‖z'‖`（v0.1 在 backbone 输出上测得 0.89）
2. 两两余弦均值
3. kNN top-1 同类命中率

### 7.5 判定规则（预先写定）

1. 若某投影头配置在 `id_test` 与 `ood_test` 上**同时**超过 `linear` 基线 ≥ 3 个百分点 → 采用该结构，并记录为后续实验的默认分类器。
2. 若所有投影头配置均未超基线 → 说明在该特征上增加投影层无益，回退到 `linear`，并把结论写入 DIAGNOSIS。
3. 若投影头提升显著但 `train/test` gap 进一步扩大 → 说明是容量增加而非表征改善，需要在报告中区分这两种解释。
