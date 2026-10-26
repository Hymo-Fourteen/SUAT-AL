# 阶段 1 · 工程核查报告（2026-10-26）

> 对应「使用 ResNet-50 重新验证 RxRx1-WILDS 上的 JODA 效果」计划的**阶段 1**：
> 先核查现有工程，只输出问题与证据，不重构、不覆盖原始结果。
>
> 核查方式：**只读代码 + 读冻结产物 + 少量本地数据统计**，全程未占用 GPU。

---

## 0. 结论速览

| # | 结论 | 严重度 | 状态 |
|---|---|---|---|
| P1 | `exp1_no-ood` 原始产物在 **H100 服务器**，不在本机（非丢失） | — | 已澄清 |
| P2 | 逐图标准化与训练增强**与 WILDS 官方完全一致** | 🟢 好消息 | 无需改 |
| P3 | 官方基线超参与我们不同：`batch 72 / cosine+warmup 5415 / 90 epochs` | 🟡 | 阶段 3 处理 |
| P4 | 指标分组口径不同：官方按 `experiment`，我们按 `cell_type` | 🟡 | **已修**（本轮） |
| P5 | `run.py` 的默认 tag 不含骨干名 → ResNet-18/50 会撞目录 | 🟡 | **已修**（本轮） |
| P6 | 缺逐类召回分布（§6 要求） | 🟡 | **已修**（本轮） |
| P7 | `exp1_no-ood` 的 far-OOD 为空 → 不能评价 OOD 过滤 | 🟢 设计如此 | 无需改 |
| **P8** | **P1a 里 JODA 的 energy 过滤实际**从未生效**（不只是 cycle 0）** | 🔴 **影响解读** | **需你确认**（见 §4） |

---

## 1. 已有实验的资产清单

| 资产 | 位置 | 状态 |
|---|---|---|
| 配置生成 | `exp1_osal/scripts/run.py`（程序化，`ind_classes` 从划分文件派生） | ✅ |
| 协议 | `exp1_osal/protocol.md`（v0.3 总览）+ `protocols/p1a_*.md` / `p1b_*.md` | ✅ |
| 数据加载 | `exp/rxrx1/common/rxrx1_dataset.py` → JODA 薄适配器 `rxrx1_data_loader.py` | ✅ |
| 选样模块 | `JODA/.../Coverage_Based_Methods/active_coverage_learning.py` + `Joda_logic.py` | ✅（含本仓库两处修复） |
| 评测 | 内置 `ClassificationHandler`（`test_acc`/`test_f1`/`avg_acc`）+ `common/eval_offline.py`（严格口径） | ✅（本轮增强） |
| 历史结果 | **H100 服务器**，本机仅保留 602 行报告 `report_2026-10-11_phase1.md` | 🟡 异地 |

---

## 2. 预训练 ResNet-18 的加载与训练配方

| 项 | 实际实现 | 证据 |
|---|---|---|
| 权重加载 | `_resnet(..., pretrained=True)` → `load_state_dict_from_url(url, model_dir="../Model_Weights")`。`model_dir` 是**相对 CWD**，从 `JODA/` 启动时落在**仓库根** `Model_Weights/` | `torchResnet.py:_resnet` |
| 骨干 | torchvision 风格：stride-2 stem + maxpool，`only_features=True`（跳过 `fc`，直接返回 avgpool 特征） | `ResNet.forward` |
| 分类头 | `LinearHead(512, C)` —— **单层线性**。选它的原因是 3 层 MLP+dropout(0.3) 在"每类 5 张"下无法过拟合 | `torchResnet.py:LinearHead` |
| 优化器 | Adam，`lr=1e-3`，`weight_decay=1e-5` | `run.py:training_config` |
| 调度器 | `poly`（无 warmup） | 同上 |
| 早停 | `val_acc`，每 **5** epoch 评估，`patience=5`（≈25 epoch 无提升） | 同上 |
| 最佳 checkpoint | 每轮评测前载入 **val 最优** checkpoint（不是最后一个 epoch） | `report_2026-10-11_phase1.md` §166 |
| 每轮 epoch | ≤100（cycle 8 与 final 均跑满未早停） | 同上 §264 |

---

## 3. 标签映射与划分

### 3.1 1,139 → 696 / 443

```
原始 sirna_id:  0..1107 treatment | 1108..1137 positive control(30) | 1138 negative "EMPTY"
B60:  InD = treatment 0..664 (665) + 控制类 1108..1138 (31) = 696
      D   = treatment 665..1107 = 443
```

池内重映射（`check_data.py` 断言过）：

| 角色 | 池内标签 |
|---|---|
| InD | `0 .. 695` |
| D（未提升） | `696 .. 1138` |
| far-OOD | `-1` |

每轮提升后 `AlteredDataset.set_map(ind_classes, near_classes, far_classes)` 把已提升类**压实**到 `0..C_t-1`，`num_classes` 同步扩容；`reinit_altered_propertysubset_set` 重建 val/test 子集。

### 3.2 四个 split 与指标名一致性

| split | 用途 | 谁在用 |
|---|---|---|
| pool = `train∩site1`（40,612） | AL 池 | JODA |
| id_test = `train∩site2`（40,612） | **同分布**测试 | `data_config.eval_split=id_test` → JODA 的 `test_acc` |
| ood_val（9,854，4 留出实验） | 早停 / 选模型 | JODA |
| ood_test（34,432，14 留出实验） | **域偏移**测试 | 仅 `eval_offline.py` 离线补算 |

⚠️ **口径提醒**：JODA 日志里的 `Test Acc` 是「`id_test` ∩ **当前已提升类**」的**子集重建口径**（未发现类样本不进分母），不等于 `id_test` 全量准确率；`ood_test` 必须看离线 CSV。两者不可混用。

---

## 4. P8（新发现，影响结果解读）：P1a 里过滤从未生效

### 因果链

1. `estimate_ood_threshold` 判据（`Joda_logic.py:172`）：
   ```python
   ood_stats = (all_statistics[:, 6] == 2).float()   # 正类 = far-OOD(label<0)
   if torch.unique(ood_stats).numel() < 2: self.optimal_threshold = None; return
   ```
   其中 `ood_stats = (label < 0)*2 + (label >= num_class)`。
2. P1a 的池里**没有任何 label<0 的样本**（far-OOD 为空，见 `p1a` 协议「不掺 far-OOD」）。
3. 于是 `ood_stats` 恒为 `{0,1}`，**每一轮**都得到 `optimal_threshold=None` → `get_ind_candidate_mask` 直接放行 → **能量过滤在 P1a 全程不生效**。

### 含义

* P1a 的 JODA vs Random 差异，只能来自 **OE 表示 + SISOMe 覆盖度选样 + 类平衡**，**不包含**过滤组件；
* 已完成的报告里「JODA 的优势是选得更精」应理解为**选择策略**的功劳，不能归因于过滤；
* 过滤的收益/风险由 **P1b** 负责检验（这正是两条线分线的原因）。

### 需要你确认

请在 H100 上确认 P1a 全量运行的 `log.txt` 中 **`Optimal threshold` 是否一次都没出现**、`OOD threshold omitted` 是否在每个 cycle 都出现。若确实如此，建议在 P1a 报告里显式加一句限定语（"本实验的过滤组件处于关闭状态"）。

> 注：10-04 冒烟里出现过 `Optimal threshold`，那是因为**冒烟配置掺了噪声 far-OOD**，与 P1a 不同。

---

## 5. 与 WILDS 官方口径的差异（阶段 3 的依据）

官方定义：`wilds/examples/configs/datasets.py:400` 的 `'rxrx1'` 条目。

| 超参 | 官方 | 我们（P1a） | 差异 |
|---|---|---|---|
| 骨干 / 预训练 | ResNet-50 / ImageNet | ResNet-18FL → 阶段 2 换 50 | 🟡 正在对齐 |
| 输入分辨率 | 256×256 | 256×256 | ✅ |
| 变换 | 逐图逐通道标准化 + rot90 + hflip | 同 | ✅ **完全一致** |
| 损失 | cross entropy | OutlierExposure（CE + 0.5·OE） | 🟡 故意（JODA 需要） |
| 优化器 / lr / wd | Adam / 1e-3 / 1e-5 | 同 | ✅ |
| batch size | **72** | **32** | ❌ |
| scheduler | **cosine + warmup 5,415 步**（≈9.6 epoch） | **poly**，无 warmup | ❌ |
| epochs | **90** | 100 + 早停 | 🟡 |
| 分组维度 | **`experiment`**（51 个批次） | `cell_type`（4 个） | ❌（本轮已补 experiment） |
| `acc_avg` 语义 | **pooled（微平均）** | `acc_avg_celltype` 是**组织等权** | ❌（本轮已拆名） |
| `acc_worst` | 最差 **experiment** | `acc_worst_celltype` | ❌（本轮已补） |

### `acc_avg` 的坑（必须记住）

`wilds/wilds/common/metrics/metric.py`：

```python
def _compute(...):  return element_wise_metrics.mean()      # ← _avg 是 pooled
@property
def agg_metric_field(self):  return f'{self.name}_avg'
def _compute_group_wise(...):
    group_metrics, group_counts = avg_over_groups(...)       # ← 只有 worst 用分组
    worst_group_metric = self.worst(group_metrics[group_counts > 0])
```

即：**`acc_avg` 是全体样本微平均，不是"各实验准确率的平均"**；`acc_worst` 才用到分组。所以 `acc_avg_celltype` / `acc_avg_exp` **都不能**直接与官方 `acc_avg` 相比。

---

## 6. 本轮已完成的代码改动（全部 CPU 可验证）

| 文件 | 改动 | 验证 |
|---|---|---|
| `common/eval_offline.py` | ①`compute_metrics` 增加 `experiments=` → `acc_avg_exp` / `acc_worst_exp` / `acc_exp_*` / `n_experiments`；②新增显式 `acc_pooled` 别名（= WILDS `acc_avg` 语义）；③新增 `per_class_recall()` + `recall_summary()`，输出逐类召回长表与分位摘要；④`build_model` 支持 `Resnet50FL`；⑤修 `--out` 指向仓库外时 `relative_to` 抛错 | 在 `exp1_joda_smoke_s0` 上 CPU 跑通，产出 `*_per_class_recall.csv`（`cycle,split,class_id,sirna,role,n_test,n_correct,recall`） |
| `exp1_osal/scripts/run.py` | 实验目录名加入骨干短标识（`Resnet50FL → r50fl`），修复 18/50 撞 tag | `--dry-run` 验证：`exp1_joda_b60_r50fl_s0` / `..._r18fl_s0` |
| `exp/rxrx1/README.md` | 实验索引表更新（exp1 → v0.3 + P1a 完成 / P1b 阻塞），新增 `diag_supervised` 规划行 | — |

### 逐类召回的实际效果（冒烟 cycle 0，id_test）

| class_id | sirna | n_test | recall |
|---|---|---|---|
| 0 | s21507 | 28 | 0.571 |
| 1 | s27448 | 28 | 0.893 |
| 2 | s224921 | 28 | **0.000** |
| 3 | s27876 | 28 | **0.000** |
| 4 | s228536 | 28 | **0.000** |

10 个类里 **8 个召回为 0**，`recall` 中位数 0 —— 正是 `balanced_acc` 会掩盖的双峰分布（"少数类学会了、大多数没学会"）。

---

## 7. 遗留事项

| # | 事项 | 归属 |
|---|---|---|
| R1 | 确认 P8（P1a 的过滤是否全程未生效） | 需 H100 日志 |
| R2 | 阶段 3 的全监督诊断需新建 `exp/rxrx1/diag_supervised/`（两套配方：(a) 官方 batch72+cosine+90ep / (b) 我们 batch32+poly+100ep） | 阶段 3 |
| R3 | 阶段 3 需在指标里同时报 `id_test` 与 `ood_test`，且 `acc_avg` 只用作"pooled"含义 | 阶段 3 |
| R4 | ResNet-50 改动仍未提交（4 改 + 2 新增） | 待授权 |
| R5 | 结果归档：`*/results/*` 被 gitignore，异地跑完需手动取回指标 CSV | 建议 |
