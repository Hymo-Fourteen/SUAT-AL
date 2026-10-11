# 实验一 · 总览协议（RxRx1 上的 JODA 开放式发现主动学习）

| 项 | 说明 |
|---|---|
| 版本 | **v0.3**（2026-10-11 瘦身解耦）|
| 本文件 | **总览 + 公共数据/口径 + 指针**；v0.2 全文存档 → [`protocols/archive_protocol_v0.2.md`](protocols/archive_protocol_v0.2.md) |
| P1a | **无 OOD · 类发现实验** → [`protocols/p1a_discovery_no_ood.md`](protocols/p1a_discovery_no_ood.md)（进行中）|
| P1b | **有 OOD · 过滤张力实验（H1′）** → [`protocols/p1b_filter_with_ood.md`](protocols/p1b_filter_with_ood.md)（阻塞：待 far-OOD 预检）|
| 配套 | 全量记录/坑点 → [`notes.md`](notes.md)；far-OOD 论证台账 → [`远OOD讨论记录.md`](远OOD讨论记录.md)；共用背景 → [`../README.md`](../README.md) |

## 1. 背景（一句话版）

RxRx1@WILDS：125,510 张 256² 荧光显微图、**1,139 类** siRNA（1,108 treatment + 31 控制类）、51 experiments、4 cell types；任务 = 由细胞形态反推 siRNA，存在显著 batch effect。本实验把 **JODA**（Schmidt et al. 2025；① OE 训练 → ② energy+Youden 过滤 → ③ SISOMe+类平衡选样）放到**开放式主动学习（OSDAL）**场景：未标注池含已知类 I、待发现类 D（near-OOD）；是否掺入无关数据 O（far-OOD）把实验一分成两条**独立产物线**：

| 线 | 问题 | 自变量 | O | 就绪度 |
|---|---|---|---|---|
| **P1a** | 发现机制能否推进类发现 | 选择方法（JODA vs 基线）| 无 | **已开跑** |
| **P1b** | 过滤在什么混淆程度下有害（H1′）| O 难度 × 2×2 臂 | 有（待构造+预检）| 阻塞 |

> 跨线问题：H2 域偏移（`gen_gap`）由离线脚本对两条线的 run 统一补算（§3 第 7 条）。

## 2. 数据与划分（冻结，两线共用）

| split | 张数 | 角色 | 来源 |
|---|---|---|---|
| pool = `train` site1 | 40,612 | AL 池 | `split_rules.pool` |
| id_test = `train` site2 | 40,612 | 同分布测试 | `split_rules.id_test` |
| ood_val = `val`（4 留出实验）| 9,854 | 早停 / 选模型 | `split_rules.ood_val` |
| ood_test = `test`（14 留出实验）| 34,432 | 域偏移测试（离线补算）| `split_rules.ood_test` |

**B60 方案（主）**：I = **696** = round(1108×60%) + 31（控制类）；D = **443** = 1139 − 696；L0 = **3,480** = 5×696；q = **1,000**/轮 × 9 轮 → 总预算 **12,480**（10 个评估点：3,480 + 1,000k）。
划分固化于 `configs/splits/B60_s0.json`（生成器 `scripts/make_splits.py`）；B50 / A60 为对照方案（未启用）。

## 3. 公共指标口径（代码级，两线共用）

1. **评测子集每轮重建**：`update_data_pool` 按"当前已提升类"重建 val/test 子集（`reinit_altered_propertysubset_set`）。
2. `Test Acc / F1` = id_test ∩ 已提升类 **子集上的微平均**（未发现类样本不进分母；子集逐轮扩大 ⇒ 跨轮波动正常）。F1 = weighted。
3. `Test Avg Acc` = **(已提升类数/1139) × bal_acc(子集)** ≈ 论文口径（"未发现类按 0 计"）—— **P1a/P1b 主读数**。
4. 每轮 Test 指标使用 **val 最优 checkpoint**（`Training Done` 后重载再测）；val = ood_val（域偏移）。
5. 随机参考：Test Acc ≈ 1/当前类数；Avg Acc 均匀随机 ≈ 1/1139。
6. `selection_precision` 在无 O 时恒 1.0（机制诊断量，**不得单独用于判定方法有效**）。
7. **离线补算**（全类严格口径 / 域偏移 / cell_type）：
   `python exp/rxrx1/common/eval_offline.py --exp <run目录> --out exp/rxrx1/exp1_osal/results/_offline`
   → `id_acc`（全类微平均）、`ood_acc`、`gen_gap = id − ood`、`worst_celltype`。
8. `stats_file.csv` 解析需 `csv.field_size_limit(10**9)`。

## 4. 环境与启动器（本机实测）

conda env `joda`（Py 3.10 / torch 2.7.1+cu128 / H100）；**batch ≤ 32**（/dev/shm 2.0 GB）。
统一启动器 `scripts/run.py`（写 `config.resolved.yml`、防重跑护栏、`PYTHONPATH=JODA/src`、cwd=`JODA/`）。
冒烟/收敛/全量历史 → notes §2.22 / §2.26 / §2.34 / §2.35。

## 5. 待决项归位

| 原编号 | 归位 | 状态 |
|---|---|---|
| B1–B4 | 已生效（B60 冻结：方案 B / 连续挑选 / 控制类不降采样 / json 固化）| ✅ |
| B6 | 已生效（预训练 on）| ✅ |
| B5（预算 28%→50%）| P1a 可选扩展 | 未决 |
| B7（严格版指标）| P1a §4 离线全类口径 | ✅ 生效 |
| B8（动态 t_e）| P1a A3（可选）| 未决 |
| O1–O4（O 难度/预注册/候选/MNIST）| → P1b §6 | 未决 |
| O5（预算范围）| 按 P1a/P1b 执行清单分别控制 | 部分生效 |
| O6（H1→H1′）| 已写入 P1b | ✅ 生效 |
| O7（主指标→acc_target）| 已写入各线读数口径 | ✅ 生效 |
| O8（E1-2 修复）| 已写入 P1b 臂表 | ✅ 生效 |
| §3.6 E1-3/E1-10 笔误 | 已在 P1b 校正（E1-3 = λoe 0 + 过滤关）| ✅ |

## 6. 变更摘要

- **v0.3（2026-10-11）**：解耦为 P1a / P1b 两条线；本文件瘦身为总览；补写公共指标口径（§3）；v0.2 全文存档 `protocols/archive_protocol_v0.2.md`；修正 E1-3/E1-10 笔误。
- v0.1 → v0.2 的 7 项变更（换 Resnet18FL、batch 64→32、E1-2 修复、H1→H1′、主指标 acc_target、far-OOD 难度轴、矩阵重推）→ 见存档 §8 与 notes §2.26。
