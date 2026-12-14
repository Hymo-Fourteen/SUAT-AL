# RxRx1 · Baseline 实验族

本目录存放**自研模型（特征空间正负支持域）的 baseline 对照实验**。

这些 baseline 之间**逻辑平级**：它们共同回答「在可靠 backbone 下，现有方法到底能做到什么」，
为后续自研机制提供参照系。编号只表示**推进顺序**，不表示重要性。

---

## 与旧目录的关系

| 目录 | 状态 | 说明 |
|---|---|---|
| `exp/rxrx1/exp1_osal/`<br>`exp/rxrx1/exp2_domain_shift/`<br>`exp/rxrx1/exp3_combined/` | **历史存档** | 2026-10 期间的设计。当时的协议/脚本在新阶段可能不再适用（backbone 换成 DINOv3、方法臂换成 JodaLite/Random），**不再修改，也不再复用其产物** |
| `exp/rxrx1/common/` | **复用（仅函数层）** | 数据读取、变换、memmap、划分工具、离线指标计算。这是基础设施，不是实验协议 |
| `exp/rxrx1/baseline/` | **当前工作区** | 新的实验协议、配置、脚本、结果 |

> 边界原则：**`common/` 提供能力，`baseline/` 定义协议。**
> baseline 不 import `exp1_osal` 的任何脚本或配置；需要的类别划分在
> `baseline/configs/` 下自持一份。

---

## 目录约定

```
baseline/
├── INDEX.md                    ← 本文件（分工、划分、清单）
├── METRICS.md                  ← **指标规范（唯一口径来源，强制遵守）**
├── configs/                    ← 跨实验共享的冻结配置（类别划分等）
├── common/                     ← 共享代码（分类器、训练、指标）
├── feature_extraction/         ← **特征素材库（不编号，非实验）**
│   ├── README.md               ←   素材清单与用法
│   ├── spec.md                 ←   提取规格（参数、范围、产物字段）
│   ├── rationale.md            ←   为什么这样提取（含归一化选择依据）
│   ├── scripts/                ←   生成脚本
│   └── features/               ←   **唯一**特征库（*.npz + norm_stats.json）
├── 01_probing/                 ← 实验（有编号）
│   ├── design/                 ← 设计记录
│   │   ├── protocol.md         ←   纯参数/配置（快速查"这次跑的是什么"）
│   │   └── rationale.md        ←   为什么这样设计（意义、取舍、备选方案）
│   ├── scripts/                ← 可执行脚本
│   ├── configs/                ← 本实验独有的配置（可选）
│   └── results/                ← 产物（CSV / 图 / 日志 / checkpoint）
└── 02_...                      ← 后续实验，同构
```

## 两类目录（不要混）

| 类别 | 是否编号 | 写法 | 例子 |
|---|---|---|---|
| **实验** | ✅ `<两位编号>_<英文>` | 有 `design/protocol.md` + `rationale.md`，有预注册判定与结论 | `01_probing`、`02_osdal_baseline`、`03_*` |
| **素材 / 基础设施** | ❌ **不编号** | `README.md`（清单＋用法）+ `spec.md`（规格）+ `rationale.md`（为什么） | `common/`、`configs/`、`feature_extraction/` |

> 素材目录只声明"提供了什么"，**不做判定、不产出结论、不进实验清单**。
> 它自己的测量（如归一化三选一）属于"为下游实验定输入配置"，证据强度要求低于实验。

**命名规则**：`<两位编号>_<简短英文描述>`，如 `01_probing`、`02_osdal_baseline`。

**设计记录的两文件分工**（严格执行）：

| 文件 | 只写 | 不写 |
|---|---|---|
| `protocol.md` | 参数、数据、变量、指标、命令、产物清单 | 任何"为什么"、"取舍"、"动机" |
| `rationale.md` | 动机、假设、方案取舍、风险、失效条件 | 具体参数值（引用 protocol） |

目的：`protocol.md` 让人（或脚本）在 30 秒内查到"这次跑的是什么"；
`rationale.md` 让人理解"为什么不是别的做法"。

---

## 实验清单

| 编号 | 目录 | 科学问题 | 状态 |
|---|---|---|---|
| 01 | `01_probing/` | 冻结 DINOv3 特征在 RxRx1 上**能用吗**？归一化怎么选？ | ✅ **已完成**（含一次结论更正）：正确超参下 `train_site2/top1_micro_ind` = **11.74%**（CPU 口径，随机 0.14% 的 82 倍）。详见 [`01_probing/results/DIAGNOSIS.md`](01_probing/results/DIAGNOSIS.md) |
| 02 | `02_osdal_baseline/` | B60 OSDAL 协议下，**JodaLite vs Random** 谁更好？ | ✅ **已完成（v1.1）**：**两臂不可区分**。Δ(`test/recall_macro_ind`)=+0.50 pt（同 seed 配对），曲线来回交叉 5 次。详见 [`02_osdal_baseline/results/RESULTS.md`](02_osdal_baseline/results/RESULTS.md) |
| 03 | `03_vit_nac/` | 把 JODA 的 NAC 特征增强**适配到 ViT** 后是否更强？ | 计划（后续） |

### 01 的最终结论（2026-12-07）

**分类器演进**（同一份冻结 DINOv3-B/16 特征，`imagenet` 归一化）：

| 版本 | 分类器 | 正则化 | id_test | ood_test | train | gap |
|---|---|---|---|---|---|---|
| 随机基线 | — | — | 0.14% | 0.14% | — | — |
| v0.1 | `linear` 768→696 | 无 | 8.33% | 7.76% | 46.3% | 38.0 |
| v0.2 | `p512-256` 投影头 | 无（wd=0） | 6.71% | 5.86% | 100% | 93.3 |
| v0.2b | `p512-256` | AdamW wd=0.1 + dropout 0.5 + 早停 | 11.94% | 10.56% | 44.0% | 33.4 |
| **v0.2c（采用）** | **`p512-256`** | **AdamW wd=0.05 + dropout 0.6 + 早停** | **12.88%** | **11.71%** | 33.8% | 22.1 |

**最终配置（后续全部实验的默认分类器）**：

| 项 | 值 |
|---|---|
| backbone | DINOv3-B/16（`vit_base_patch16_dinov3.lvd1689m`），**冻结**，768 维 |
| 输入归一化 | `imagenet` |
| 特征后处理 | L2 归一化 |
| 投影头 | **768 → 512 → 256**，GELU，**dropout 0.6**，可训练 |
| 分类头 | 256 → 696 线性，可训练 |
| 优化器 | **AdamW**，`lr=1e-2`，`weight_decay=0.05` |
| 早停 | `ood_val`（6,310 样本 / 4 个留出 experiment），每 5 epoch 评估，patience=4，**回滚最优 epoch** |
| 结果 | id_test **12.88%**、ood_test **11.71%**（随机基线 0.14% 的 **92 倍**） |

**关键规律（三条，均已验证）**：

1. **`weight_decay` 必须用 AdamW**。经典 Adam 的 L2 在 `lr=1e-2` + L2 归一化特征下会把权重按 `η` 的绝对量削减，0.036 量级的权重 4 步即归零（见 DIAGNOSIS.md）。
2. **linear 与投影头需要相反的正则化强度**。linear 最优是无正则化（8.33%），加 wd=0.3+do=0.5 会腰斩到 4.34%；投影头必须强正则化（wd=0.05+do=0.6）。
3. **dropout 有明确最优点**：0.5→11.59%、**0.6→12.88%**、0.7→10.82%。已调至饱和，继续加大反而退化。
4. **数值与运行设备有关（新发现，2026-12-07）**：同一份特征、同一份超参（`wd=0.05/do=0.6`），
   在 **GPU** 上跑出 id_test 12.88%，在 **CPU** 上跑出 11.74%（ood_test 10.55%）。
   原因：dropout 掩码的随机流与矩阵乘累加顺序随设备不同，训练轨迹分叉。
   > 结论：**跨设备数值不可直接比较**。02 的两臂必须在同一设备上跑（本项目统一用 CPU，
   > 顺带消除共享 GPU 竞争）；与 01 的 12.88% 对比时须注明设备差异，
   > 或用 CPU 复现值 11.74% 作为"全池标注"参照。

> ⚠️ **约束 1（已验证，几何）**：该特征空间 ‖μ‖/mean‖x‖ = **0.89**（强各向异性）。
> 若在该空间构建支持域 P/N，**必须先去均值（必要时白化）**，
> 否则余弦/欧氏距离与 KDE 密度估计都会被公共分量主导。
>
> ⚠️ **约束 2（已验证，优化）**：L2 归一化后单维幅值 ~0.036。
> **经典 Adam 的 `weight_decay` 必须为 0**；`1e-4` 即足以让模型退化到随机。
> 改用 **AdamW**（解耦）后 `wd=0.05` 安全且最优——这才是 v0.2c 采用的配置。
>
> 📌 **留作消融**：多层特征融合（block 3/6/9/12 拼接）与 SISOMe 的 coverage 语义接近，
> 不纳入 baseline，避免与 JODA 臂的归因混淆。

### 三个臂的关系

```
02_osdal_baseline
├── arm: JodaLite   ← JODA 去掉 NAC，保留 energy 过滤 + Eq.(4) 类平衡
├── arm: Random     ← 随机 + 同款训练/评测
└── (03 完成后) arm: Joda-NAC ← 原版 JODA 在 ViT 上的忠实移植
```

> ⚠️ **命名纪律**：`JodaLite` ≠ `Joda`。两者唯一差异是选择分数里有没有 NAC 覆盖增益 `Q`。
> 报告与图注中不得混称。

---

## 共享配置（`configs/`）

| 文件 | 内容 | 来源 |
|---|---|---|
| `ind696.json` | B60 协议的 696 个 InD 类别（665 treatment + 31 control） | 从 `exp1_osal/configs/splits/B60_s0.json` 复制并注明来源；后续实验直接引用，避免跨目录依赖 |

---

## 环境与模型

| 项 | 值 |
|---|---|
| conda 环境 | `joda-cuda`（`/data/yuxuan/miniconda3/envs/joda-cuda`） |
| backbone | `vit_base_patch16_dinov3.lvd1689m`（timm 名），代码名 `DinoV3B` |
| 权重缓存 | `/data/yuxuan/models/hf_cache/`（327 MB，HF blobs + snapshots 符号链接） |
| 训练形态 | 冻结 ViT，**只训练投影头（768→512→256）+ 线性分类头**；特征**预计算缓存**后复用 |
| 输入 | 256×256（patch16 整除）；归一化方案是三选一变量（见下） |

### 特征库（`feature_extraction/features/`）

> **目录规则：一种归一化方案 = 一个子目录**。目录名就是 `--norm` 取值：
> `imagenet/` / `instance/` / `dataset/`。特征文件名只用 split 规范名
> （见 [`METRICS.md`](METRICS.md) §1.1），**不带归一化后缀**。

| 文件 | 内容 |
|---|---|
| `features/<norm>/<split>.npz` | `X`(N,768) float32 **未 L2**、`y` = 原始 `sirna_id`、`experiments`、`cell_types`、`meta` |
| `features/dataset/norm_stats.json` | `dataset` 归一化的通道统计量（`--fit-norm` 产物，只属于该方案） |
| 生成脚本 | `feature_extraction/scripts/run_extraction.py` → `common/build_features.py` |
| 路径辅助 | `common/build_features.py: cache_path(out, split, norm)` / `norm_stats_path(out)` |

三种方案实测输入分布（说明为何要跑全三种）：

| `--norm` | 定义 | 输入均值 R/G/B | 输入 std R/G/B |
|---|---|---|---|
| `imagenet` | `(x/255 − ImageNet 均值) / ImageNet std` | **−1.98 / −1.85 / −1.78** | 0.19 / 0.31 / 0.21 |
| `instance` | 每图每通道标准化 | 0 / 0 / 0 | 0.97 / 0.98 / 0.98 |
| `dataset` | `(x/255 − μ) / σ`，RxRx1 拟合 | −0.08 / 0.11 / −0.05 | 0.74 / 1.17 / 0.77 |

RxRx1 原始通道均值极低（R=0.023 / G=0.065 / B=0.041），与 ImageNet 分布相隔甚远，
`imagenet` 归一化把输入推到 −1.9 附近，是否影响表征质量由
`feature_extraction/scripts/measure_norms.py` 测量（判定见 `decide_norms.py`）。

**状态（2026-12-13）**：三种方案 × 5 个 split = **15 个文件全部就绪**（1.7 GB）。
`imagenet` 先提取；`instance` 34.9 分钟、`dataset` 34.7 分钟（56–80 img/s，显存 3.9 GB）。
三方案产出的确是不同特征：`test` 上逐样本余弦 `imagenet↔instance` 0.890、
`imagenet↔dataset` 0.929、`instance↔dataset` 0.923。

为什么缓存：backbone 冻结 ⇒ 特征恒定。走图像管线 9 轮 × 2 臂 ≈ 180 小时；
缓存后 AL 循环为分钟级。**代价是放弃数据增强**（见 `02_osdal_baseline/design/rationale.md` §3）。
（LoRA 微调 DINO 无法用缓存，必须走图像管线。）

**任何实验报告都必须复述以上模型配置**（用户要求）。
