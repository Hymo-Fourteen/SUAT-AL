# 实验协议 · 实验二：RxRx1 原生任务上的跨批次主动学习（域偏移纯 AL）

| 项 | 说明 |
|---|---|
| 版本 | v0.1（草稿，可开始实施） |
| 最近更新 | 2026-10-09 |
| 状态 | **Random 基线已实现并跑通冒烟**；其余方法待补 |
| 配套文件 | 全量记录 / 实现细节 / 坑点 → [`notes.md`](notes.md)；共用背景 → [`../README.md`](../README.md)；原始设计 → [`design.md`](design.md) |
| 交付物 | `configs/`（划分 + 配置）、`scripts/`（启动 / 划分生成）、`results/`（结果） |

---

## 1. 实验背景

**数据集（RxRx1，WILDS 版）**：125,510 张 256×256×3 荧光显微图像；**1,139 类**
siRNA（1,108 treatment + 30 positive control + 1 negative control/EMPTY）；
51 个 experiment（批次）；4 种 cell_type（HUVEC / RPE / HEPG2 / U2OS）。
任务是由细胞**形态学变化**反推 siRNA，不同 experiment 之间存在显著 **batch effect**。

**划分**（`train` 与 `val`/`test` 的 experiment **零重叠**；1,139 类在四个划分中
完全共享）—— 这条「类不变、域变」的性质正是本实验的立足点：

| split | 样本 | experiment | 本实验角色 |
|---|---|---|---|
| `train`（site 1） | 40,612 | 33 | **AL 池**（纯 InD，全部 1,139 类） |
| `id_test`（`train` 且 site 2） | 40,612 | 33（同 train） | 同分布测试 → 离线补算 `acc_id` |
| `val` | 9,854 | 4（留出） | 域偏移验证 → 早停 / 选模型 |
| `test` | 34,432 | 14（留出） | 域偏移测试 → **主指标 `acc_ood`** |

**与实验一的关系**：实验一在**类别**维度切 I/D/O 做 OSDAL；本实验在**域**维度做
纯 AL —— 池是纯 InD（无 far-OOD、无待发现类），考察的是「选择策略在真实 batch
effect 下的可迁移性」。论文没有覆盖这一设定，因此本实验是**补充评测**，
结论要按「选择策略在域偏移下的可迁移性」来陈述，**不能说成「JODA 全流程」**。

| | 实验一 OSDAL | 实验二 域偏移纯 AL |
|---|---|---|
| 池组成 | I + D + O（三类混合） | **纯 I**（多 batch） |
| JODA 组件 | 训练(OE) + **过滤** + 选择 + 平衡 | **仅** 选择 + 平衡 |
| 论文覆盖 | ✅ 核心场景 | ❌ 未覆盖（新设定） |
| 主要产出 | 过滤精度、发现速度、目标类准确率 | 标注效率曲线、gen gap、最差组 |

---

## 2. 实验目的与假设

1. **H1（效率）**：把 JODA 的选择策略（SISOMe + 类平衡 Eq.4）用于纯 InD、但存在
   强 batch effect 的场景，能否比 Random / Entropy / BADGE / CoreSet 更省标注？
2. **H2（泛化间隙）**：域偏移下，AL 是**缓解**还是**加剧**了 ID/OOD 的泛化差距
   （`gen_gap = acc_id − acc_ood`）？
3. **H3（类平衡）**：在 1,139 类、且 U2OS 在池中仅占 9% 的强不平衡下，
   Eq.4 的类平衡项是否比同分布场景更关键？

> **本文件先实现 Random**：它是所有对照的参照系。任何方法只有在同一预算、
> 同一 seed、同一训练超参下显著优于 Random，才算有效。

---

## 3. 实验设计

### 3.1 语义澄清：JODA 的「过滤」组件在本实验中是失效且被跳过的

- 池是纯 InD（`data_scenario: standard`），不构造 near/far 集合；
- `estimate_ood_threshold()` 在只有单一类别时直接返回 `optimal_threshold=None`；
- `get_ind_candidate_mask()` 在阈值为 `None` 时返回全 `True` → 不过滤。

⇒ 本实验实际评估的是 **JODA 的「选择 + 类平衡」子模块（≈ SISOMe-BC）**。
配置里显式写 `apply_ood_filter: false`，避免默认值意外生效。

### 3.2 变量声明

| 变量 | 取值 |
|---|---|
| 自变量 | 方法（Random / Ent / LLoss / Badge / CoreSet / LfOSA / Joda）× seed（0/1/2） |
| 控制变量 | 池、初始标注集、query 大小、轮数、模型、优化器、epoch 数、变换 |
| 因变量 | `acc_ood`（主）、`acc_id`、`gen_gap`、`acc_worst_celltype`、`f1_macro`、`query_time` |

### 3.3 类别角色划分：纯 InD（`pure` 方案）

本实验**没有 Discovery 类**，全部 1,139 类都是 InD。为此在
`common/splits.py` 新增了 `pure` 方案：

| 方案 | I（InD 类） | D（Discovery） | 池规模 | 用途 |
|---|---|---|---|---|
| `pure` | **1,139**（全部） | 0 | 40,612 | 正式实验 |
| `pure_smoke` | 24（前 24 个 treatment 类） | 0 | 792 | CPU 分钟级冒烟 |

冻结的划分文件（`configs/splits/*.json`，由 `scripts/make_splits_exp2.py` 生成）：

| 文件 | 方案 | L0 | 池 | id_test | ood_val | 用途 |
|---|---|---|---|---|---|---|
| `pure_s0/1/2.json` | pure | 1,139 | 40,612 | 40,612 | 9,854 | seed 0/1/2 正式 |
| `pure_smoke_s0.json` | pure_smoke | 120 | 792 | 792 | 192 | 冒烟 |

> 三个 seed 各冻结一份划分，避免初始标注集在 seed 间被意外共享。
> **划分一旦用于正式实验就不应再改动**（改动等于换了实验设定）。

### 3.4 主动学习迭代协议

| 项目 | 设计 | 依据 |
|---|---|---|
| AL 池 | `train`(site1) 40,612 | 全部 1,139 类 |
| 初始标注集 | **按类分层 1 张/类 = 1,139** | 随机 1,139 张只能覆盖 ~63% 的类 |
| query | **1,139 / 轮**（≈1 张/类/轮） | ≈池的 2.8%/轮 |
| cycles | **9** → 最终 10,251 张 ≈ 池的 25% | 池内每类仅 ~33 张 |
| 每轮策略 | `strategy: retrain`（每轮从零重训） | AL 公平比较的标准做法 |
| seeds | 0 / 1 / 2 | 至少 3 个才能看方差 |

**预算对照点**：`1139 → 2278 → 3417 → … → 10251`（池的 `2.8% → … → 25.2%`）。

> ⚠️ **硬约束**：池内 1,108 个 treatment 类只有 **31–33 张/类**（control 类
> 131–153 张）。因此「每类最终 ≥ 50 张」不可能达成，轮数/query 必须据此设计。

### 3.5 训练配置

| 项目 | 取值 | 说明 |
|---|---|---|
| 模型 | **`Resnet18FL`** | torchvision 风格 ResNet18 + **单层线性头**。**不能用 `Resnet18T`**：其头部是 3 层 MLP + dropout(0.3)，小预算下无法收敛，见 `notes.md` §收敛缺陷 |
| 输入 | 256×256，**逐图实例标准化** | 全局均值仅 0.02–0.06，ImageNet 归一化会失效 |
| 增强 | 随机 90° 旋转 + 水平翻转 | 细胞显微图旋转不变；无插值不污染 |
| 预训练 | ImageNet（离线权重） | 小预算下至关重要 |
| 优化器 | Adam，lr 1e-3，wd 1e-5 | 对齐 WILDS |
| batch size | 32 | 本机 `/dev/shm` 只有 2.0 GB，DataLoader worker 靠它把 batch 传给主进程；64 时「训练+验证」两个 loader 峰值 ≈1.6 GB，跑几轮后耗尽 → worker 被 `Bus error` 杀死。改用 torch 的 `file_system` 共享策略也无效（它写根目录 `/torch_*`，容器里 `/` 不可写）。详见 `notes.md` §5 #11–#13 |
| epochs | 30 / 轮 | 固定 epoch（`early_stopping: none`）保证各方法训练量一致 |
| 调度器 | `MultiStep`，milestones=[18, 26]，γ=0.1 | JODA 的 cosine 硬编码 `T_max=200`，30 epoch 下几乎不衰减 |
| 评估频率 | 每 5 epoch 评 val | 降低 I/O |

### 3.6 对照组与消融

| 方法 | `method_type` | 说明 |
|---|---|---|
| **Random** | `Random` | **本文件实现**；已在 `static_querys.py` 注册，开箱可用 |
| Entropy | `LogitEntropy` | 经典不确定性 |
| LLoss | `lloss` | 论文中 CIFAR 上的强基线 |
| Badge | `Badge` | 多样性+不确定性；1,139 类下算梯度可能吃显存 |
| CoreSet | `CoreSet` | 纯多样性 |
| LfOSA | `LfOSA` | 开放集 AL 方法（池纯 InD 时应退化） |
| Joda | `Joda` | 选择 + 类平衡（`apply_ood_filter: false`） |

| 编号 | 消融 | 目的 |
|---|---|---|
| E2-1 | Joda：`acl_balancing` on/off | 类平衡项在 1,139 类不平衡下的作用 |
| E2-2 | 初始集：分层 1/类 vs 随机 1,139 | 验证分层初始化必要性 |
| E2-3 | `pretrained` on/off | 小预算下预训练作用 |
| E2-4 | 实例标准化 vs 全局常数归一化 | 验证归一化结论 |
| E2-5 | 旋转增强 on/off | 增强对 batch shift 的作用 |
| E2-6 | 9 轮 vs 15 轮 | 曲线是否饱和 |

### 3.7 运行命名与目录

```
exp/rxrx1/exp2_domain_shift/
├── protocol.md            # 本文件
├── notes.md               # 全量记录 / 坑点 / 实现细节
├── design.md              # 原始设计（远程维护，不改）
├── configs/
│   ├── splits/*.json      # 冻结的划分（生成物，纳入版本控制）
│   └── README.md          # 配置说明
├── scripts/
│   ├── make_splits_exp2.py
│   └── run.py             # 统一启动器（解析相对路径 + 派生 ind_classes）
└── results/
    └── <tag>/             # tag = exp2_<method>_<smoke|main>_s<seed>
        ├── config.resolved.yml   # 解析后的完整配置（可追溯）
        ├── stats_file.csv        # 每轮 JODA 指标
        ├── checkpoint_*.model    # 每轮 checkpoint（verbosity>2）
        └── log.txt
```

---

## 4. 评价指标

### 4.1 主指标
- **`acc_ood`** —— `test`（14 个未见实验，34,432 张）的 top-1 准确率。

### 4.2 副指标
| 指标 | 定义 | 用途 |
|---|---|---|
| `acc_id` | `id_test`（同 33 实验的 site 2）准确率 | 分离「学习」与「域偏移」 |
| `gen_gap` | `acc_id − acc_ood` | 域偏移造成的能力损失；看 AL 是否加剧 |
| `acc_worst_celltype` | 按 cell_type 分组的最差组 | WILDS 标准；U2OS 是天然短板 |
| `acc_avg_celltype` | 分组平均 | 抗 cell_type 数量不平衡 |
| `f1_macro` | 宏平均 F1 | 抗类别不平衡 |
| `query_time` | 每轮选择耗时 | 方法效率对比（CoreSet/BADGE 会慢很多） |
| `n_labeled` | 累计标注数 | 曲线横轴 |

### 4.3 指标口径注意事项

1. **JODA 单 test set**：本实验把 `data_config.eval_split` 设为 `ood_test`，
   所以 JODA 的 `test_acc` **就是** `acc_ood`；`acc_id` 由
   `common/eval_offline.py` 在 checkpoint 上补算。
   （冒烟已验证：`joda_test_acc` 与离线 `ood_acc` 逐轮完全一致。）
2. **`gen_gap` 的符号**：正值表示 ID 比 OOD 好（正常）。若某方法让 `gen_gap` 变小，
   说明它选到了对域偏移更鲁棒的样本——这是 H2 要看的信号。
3. **`acc_worst_celltype` 噪声大**：U2OS 在池中仅 3,696 张，最差组指标方差大，
   **不要只凭它下结论**，须结合 3 seeds 的 std。
4. **低预算区绝对值低是预期的**：1,139 类 + 1 张/类的起点接近随机水平
   （随机基线 `1/1139 = 0.088%`）。这是「极低预算区」的真实形态，不是 bug。
   参考：WILDS 官方用 40,612 张 + ResNet50 + 90 epoch，OOD 准确率也只有 ~30% 量级。

---

## 5. 实验矩阵（主实验）

| 方法 | seeds | cycles | query | 备注 |
|---|---|---|---|---|
| Random | 0,1,2 | 9 | 1,139 | 参照系（本文件） |
| Ent / LLoss / Badge / CoreSet / LfOSA / Joda | 0,1,2 | 9 | 1,139 | 待补 |

**算力估算**（H100 空闲时，单 seed）：约 30–45 min。
I/O 是潜在瓶颈：`common/memmap.py` 提供 24.7 GB 预解码缓存（见 notes.md），
但当前 loader 仍直接解码 PNG，**是否接入待定**。

---

## 6. 实施前提

| # | 前提 | 状态 |
|---|---|---|
| 1 | 数据已就绪：`data/wilds/rxrx1_v1.0`（7.2 GB，125,510 张 + metadata.csv） | ✅ |
| 2 | JODA 侧薄适配层 + 4 处注册（loader / trans_map ×2 / `ALL_DATASETS`） | ✅ 远程已提供 |
| 3 | 划分文件冻结（`configs/splits/pure_*.json`） | ✅ 本文件生成 |
| 4 | ImageNet 预训练权重离线可加载（`Model_Weights/resnet18-f37072fd.pth`，cwd 必须是 `JODA/`） | ✅ |
| 5 | `Resnet18FL`（单层线性头）已在 `torchResnet.py` + 工厂注册 | ✅ |
| 6 | 离线评测脚本 `common/eval_offline.py` | ✅ |
| 7 | GPU 可用 | ⚠️ 共享机器，需确认 |

---

## 7. 待定决策

| # | 决策点 | 现状 / 建议 |
|---|---|---|
| D1 | 是否把 `common/memmap.py` 接入 loader | 40,612 张 PNG 在 9×30 epoch 下 I/O 可能成为瓶颈；**建议接入**（需改 `rxrx1_dataset.py`） |
| D2 | `query_size` 是否随轮次递增 | 现为固定 1,139；递增可让后期轮次更"值钱" |
| D3 | 是否补 `acc_target`（未发现类按 0 计的口径） | 本实验无 Discovery 类，不需要 |
| D4 | 初始集分层 vs 随机（E2-2）是否作为主消融 | 建议是 |
| D5 | `Resnet18T` 对照是否要跑 | 可量化 §3.5 的收敛缺陷影响，约 +1 倍算力 |
