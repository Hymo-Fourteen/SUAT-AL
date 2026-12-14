# 02 · OSDAL baseline — JodaLite vs Random

> **本文件只写参数与配置。** 为什么这样设计、方案取舍与风险见 [`rationale.md`](rationale.md)。

---

## 1. 定位

| 项 | 值 |
|---|---|
| 实验编号 | 02 |
| 目录 | `exp/rxrx1/baseline/02_osdal_baseline/` |
| 类型 | 主动学习（AL）对照实验，9 轮查询循环 |
| 科学问题 | B60 OSDAL 协议下，`JodaLite` 的选择策略是否优于随机选择？ |
| 前置依赖 | `01_probing`（分类器配置）、`common/build_features.py`（特征缓存） |

---

## 2. 输入

### 2.1 backbone 与分类器（沿用 01 v0.2c 采用配置）

| 项 | 值 |
|---|---|
| backbone | DINOv3-B/16（`vit_base_patch16_dinov3.lvd1689m`），**冻结** |
| 特征 | pooled 特征，**768** 维，**预计算缓存** |
| 输入归一化 | `imagenet` |
| 特征后处理 | L2 归一化（`z/‖z‖₂`, `eps=1e-8`） |
| 投影头 | `768 → 512 → 256`，GELU，**dropout 0.6** |
| 分类头 | `256 → n_known` 线性 |
| 优化器 | **AdamW**，`lr=1e-2`，`weight_decay=0.05` |
| batch | 1024 |
| 最大 epoch | 200 |
| 早停 | `ood_val`（6,310 / 4 个留出 experiment），每 5 epoch，`patience=4`，**回滚最优** |

### 2.2 特征缓存

| 文件 | 内容 |
|---|---|
| `baseline/cache/<split>.npz` | `X` float32 `[N,768]`（未归一化）、`y` = **原始 `sirna_id`**、`experiments`、`cell_types`、`meta` |

| split | 样本 | 类数 | 角色 |
|---|---|---|---|
| `pool` | 40,612 | 1,139 | AL 未标注池 |
| `id_test` | 40,612 | 1,139 | 同分布评估 |
| `ood_val` | 9,854 | 1,139（评测用 696） | 早停/模型选择 |
| `ood_test` | 34,432 | 1,139 | 跨 experiment 主评估 |

### 2.3 类别角色（B60 协议）

| 角色 | 类数 | 说明 |
|---|---|---|
| InD `I` | **696**（665 treatment + 31 control） | 任务相关类，初始即"已知" |
| 可发现 `D` | **443** | near-OOD，与 I 同模态，可经标注累积被提升 |
| 合计 | 1,139 | — |

- InD 类别清单：`baseline/configs/ind696.json`（`class_ids`）
- `D` = 池内出现的其余类（自动推导，不单独配置）

---

## 3. AL 协议（B60）

| 项 | 值 |
|---|---|
| 初始标注 `L0` | **5 张/InD 类 = 3,480**（分层随机，按 `--seed` 抽取） |
| 每轮查询量 `q` | **1,000** |
| 轮数 `cycles` | **9** = cycle 0（仅用 L0 训练）+ 8 次查询 |
| 最终标注量 | 3,480 + 8×1,000 = **11,480** |
| 新类提升阈值 `t_e` | **5**（某 D 类累计标注 ≥ 5 即并入已知类集，分类头扩容） |
| 训练策略 | 每轮**从零重训**（`retrain`），不继承上一轮权重 |
| val 集 | `ood_val`（每轮都用于早停，与 01 一致） |

### 3.1 两个臂

| 臂 | 选择规则 |
|---|---|
| **`JodaLite`** | `E(x) = -logsumexp(logits)` → 在已标注集上归一化 `(E-μ)/σ` → 减去 Eq.(4) 类平衡项 `σ·(share-1)` → **Youden-J 能量阈值过滤** `E < thr` → 取分数最高 `q` 个 |
| **`Random`** | 未标注池内**均匀随机**取 `q` 个 |

两臂**只在选择器上不同**：分类器结构、优化器、早停、评估口径、初始标注集（同一 seed 下完全相同）全部共用 `common/` 的实现。

### 3.2 JodaLite 细节

| 步骤 | 实现 |
|---|---|
| energy | `-logsumexp(logits)`，与 `Joda_logic.get_energy_score` 一致 |
| 归一化统计量 | 已标注集（含未提升的 D 类样本）上 `μ`、`σ` |
| 阈值拟合 | `sklearn.roc_curve(pos=near-OOD, score=energy)` → 最大化 `TPR-FPR` |
| 正类判定 | **`is_ind` 布尔掩码**，而非 JODA 的 `label >= num_class`（新类提升后已知类数会增长，数值比较会误判，见 `rationale.md` §4） |
| 类平衡 | `score -= σ·(class_counts[pred]·n_known/n_labeled − 1)` |
| 候选为空时的兜底 | 取消过滤，全池参与排序 |

### 3.3 标注揭示规则（oracle）

| 被选样本的真实类 | 处理 |
|---|---|
| InD 类 | 直接进入训练集 |
| 已被提升的 D 类 | 直接进入训练集 |
| 未提升的 D 类 | 计入该类的累计计数，**不进训练集**；累计达到 `t_e` 时整批并入训练集并分配新类号（`n_known += 1`） |

预算按**查询次数**计（`budget_used` = 累计查询数），与是否可用于训练无关。

---

## 4. 评估

每个 cycle 在 `id_test` 与 `ood_test` 上各算四项：

| 指标 | 定义 |
|---|---|
| `acc_ind` | 仅 InD 真值样本，微平均准确率（预测到 D/新类记为错） |
| `bal_acc_ind` | 仅 InD 真值样本，696 类逐类召回的平均 |
| `avg_acc_full` | **1,139 个真值类**逐类召回的平均（未发现类必然 0；OSDAL 论文口径） |
| `acc_all` | 全部样本微平均准确率 |

另记录：`n_known`、`n_discovered`、`n_labeled_train`、`budget_used`、`train_acc`、`best_epoch`、`best_val_acc`、`selection_precision`（被选样本中 InD 占比）、`sel/*`（能量均值/标准差/阈值/候选留存数）。

---

## 5. 运行

```bash
cd /home/yuxuan/my_project/SUAT-AL
source /data/yuxuan/miniconda3/etc/profile.d/conda.sh && conda activate joda-cuda

# 0) 先建特征缓存（GPU，约 65 分钟）
python exp/rxrx1/baseline/common/build_features.py \
    --splits pool id_test ood_val ood_test --device cuda

# 1) 主实验：两臂 × 3 seeds
python exp/rxrx1/baseline/02_osdal_baseline/scripts/run_osdal.py \
    --arms JodaLite Random --seeds 0 1 2 --device cpu

# 2) 消融
... --no-ood-filter            # 去掉能量阈值过滤
... --no-balance               # 去掉 Eq.(4) 类平衡
... --te 0                     # 关闭新类发现（闭集 AL）
... --arms JodaLite --seeds 0  # 单臂快速验证
```

---

## 6. 产物

| 路径 | 内容 |
|---|---|
| `results/osdal_cycles.csv` | 一行 = 一个（arm × seed × cycle），含全部指标 |
| `results/run_config.json` | 本次运行的**完整参数 + 模型配置**（必须附入实验报告） |
| `results/run.log` | 完整 stdout（含新类提升事件） |

---

## 7. 判定规则（**预先写定，事后不得修改**）

比较用**同 seed 配对**，报告均值 ± 标准差（3 seeds）。

1. **主判定**：若 `JodaLite` 在**最终 cycle** 的 `id_test/bal_acc_ind` 与 `ood_test/bal_acc_ind` 上**同时**高于 `Random` ≥ 1.0 个百分点，且配对 3 seeds 中至少 2 个种子同向 → 判 `JodaLite` 有效。
2. 若差距 < 1.0 个百分点 → 判**无显著差异**，需增大 seeds 或换更强的选择信号，**不得**用"曲线在中途某轮更高"来主张有效性。
3. 若 `JodaLite` 的 `selection_precision` 显著高于 `Random` 但最终精度无差异 → 结论限定为"过滤有效但不转化为精度"，这本身是有价值的负结果。
4. 若两臂均低于 01 的参照值（`bal_acc_ind` 12.88% 对应上下文不同，仅作量级参照）→ 先查协议实现（标注量、t_e、类映射）再解读方法差异。

> ⚠️ **规则 2 的门槛标定问题（v1.1 事后发现，必须随结论一起报告）**：
> 1.0 pt 的阈值是在假设基数 ~13%（01 探针的 `bal_acc_ind`）时设的。
> 实际 AL 基数只有 1.4–2.2%，此时 1.0 pt 相当于 45–70% 的相对提升，
> 门槛远比设计时严。本次**不改规则**（事后修改判定规则等于自证），
> 改为在下一次运行前把规则改成"绝对 + 相对双条件"。

---

## 8. v1.1 变更记录：能量过滤后补足配额（2026-12-07）

### 8.1 变更原因

v1.0 沿用 JODA 原行为：`keep = E < threshold` 后若候选不足 `q`，只记日志、不补足。
实测导致 **JodaLite 的实际标注预算低于 Random**：

| arm | cycle 8 `budget_used` |
|---|---|
| Random | 11,480 / 11,480 / 11,480 |
| JodaLite | 11,139 / 10,641 / 11,144（少 1–7%） |

两臂在同一实验中花不同量的标注预算，属于无法排除的混杂。

### 8.2 变更内容

`joda_lite_select(..., topup=True)`：候选不足 `q` 时，从**被过滤掉的样本**中
按分数降序补足到 `q`。新增 `--no-topup` 复现原行为。新增记录列 `sel/n_topup`。

### 8.3 对结果的影响（已实测）

| 版本 | Δ(`id_test/bal_acc_ind`) | 判定 |
|---|---|---|
| v1.0（不补足） | +0.63 pt（3/3 seed 正） | 无显著差异 |
| **v1.1（补足）** | **+0.61 pt（2/3 seed 正）** | **无显著差异** |

结论对预算口径**不敏感**；但补足会损害 JodaLite（补进来的是能量最高=最像 D 的样本），
因为"强制花完预算"恰好抵消了过滤器的设计意图。两种口径都需在报告中说明。
