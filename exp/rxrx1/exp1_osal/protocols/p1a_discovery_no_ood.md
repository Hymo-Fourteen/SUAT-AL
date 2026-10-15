# P1a · 无 OOD 的类发现实验（RxRx1 · B60）

| 项 | 说明 |
|---|---|
| 版本 | v1.0（2026-10-11）|
| 上位文档 | [`../protocol.md`](../protocol.md)（总览 + 公共数据/口径）|
| 状态 | **进行中**：JODA 与 Random 已完成（首对比见 §6）；其余基线待排队 |
| 定位 | 原"实验一"解耦之一：**不掺 far-OOD**，只考察"发现机制"本身 |

## 1. 目的与假设

**问题**：在"未标注池 = 已知类 I + 待发现类 D（同模态）"的开放世界里，JODA 的发现机制（OE 表示 + 能量过滤 + SISOMe 覆盖度选样 + 类平衡）相比随机与主流 AL 方法，能否在**同等标注预算**下发现更多新类、把模型质量推得更高？

| 假设 | 内容 | 检验量 |
|---|---|---|
| **A1（方法对照）** | 固定预算下 JODA 的 `avg_acc`（论文口径）≥ Random / Ent / CoreSet / Badge / LfOSA | avg_acc-预算曲线；发现曲线 |
| A2（可选） | `acl_balancing` 有效（E1-4） | avg_acc / n_discovered |
| A3（可选，原 H3） | 固定 t_e=5 vs 3/10 vs 动态 | n_discovered |

> H1′（过滤张力）与 H2（域偏移 gen_gap）不属于本线：H1′ → [`p1b_filter_with_ood.md`](p1b_filter_with_ood.md)；H2 由离线脚本统一补算。

## 2. 数据与固定量（详见 [`../protocol.md`](../protocol.md) §2）

- 划分 `configs/splits/B60_s0.json`：I=696（31 控制类 + 665 treatment）、D=443；**无 far-OOD**
  （`far_spec: null` → 过滤自动跳过，日志出现 "OOD threshold omitted" 属预期）。
- L0=3,480（5×696）；q=1,000/轮 × 9 轮；总预算 12,480；id_test 评测、ood_val 早停、ood_test 离线补算。

## 3. 方法与臂

| 臂 | `--method` | 说明 |
|---|---|---|
| Joda（主） | `Joda` | λoe=0.5、过滤开（无 O 自动跳过）、平衡开 |
| Random | `Random` | 均匀随机选样 |
| Ent | `Ent` | LogitEntropy |
| CoreSet | `CoreSet` | k-center 覆盖率 |
| Badge | `Badge` | k-means++ 嵌入聚类 |
| LfOSA | `LfOSA` | 竞争性开放集 AL 方法（先确认集成可用）|

**固定超参（全臂一致）**：Resnet18FL（ImageNet 预训练）；256²、逐图实例标准化、90°旋转+翻转；Adam lr 1e-3 / wd 1e-5 / poly；batch 32；≤100 ep/轮、每 5 ep 评估、早停 val_acc patience 5；t_e=5；seed 0（第一波）。
**可选消融**：`--no-balancing`（E1-4）；`--expanding-th 3 / 10`（E1-8 简版）。

## 4. 读数口径（以 [`../protocol.md`](../protocol.md) §3 为准）

- **主读数**：`Test Avg Acc`（=(已提升类/1139)×bal_acc，"未发现类按 0 计")＋ `n_discovered` ＋ 发现曲线。
- **辅助**：`Test Acc/F1`（已提升类子集微平均，子集逐轮扩大 ⇒ 跨轮波动正常，**不单独下结论**）；`Recall(Lit)` / `inD share` / Gain-Mean 为机制诊断量。
- **离线补算**：`python exp/rxrx1/common/eval_offline.py --exp <run目录> --out exp/rxrx1/exp1_osal/results/_offline` → `id_acc`（全类微平均）、`ood_acc`、`gen_gap`、`worst_celltype`。
- 随机参考：Test Acc ≈ 1/当前类数；Avg Acc 均匀随机 ≈ 1/1139。

## 5. 运行命名

`exp1_<method>_b60_s<run-seed>`（run.py 默认 tag；`s0` 是**运行 seed**，与划分文件的 `B60_s0` 含义不同）。

## 6. 执行清单与结果登记

| # | run 目录 | 状态 | 完成日 | Test Avg Acc | Test Acc | 发现类（累计/443） | 备注 |
|---|---|---|---|---|---|---|---|
| 1 | `exp1_joda_b60_s0_done` | ✅ | 2026-10-10 | **0.02236** | 0.02808 | **387（87.4%）** | 3h07m；Precision 恒 1.0；Recall(Lit) 0.321 |
| 2 | `exp1_random_b60_s0` | ✅ | 2026-10-11 | 0.01576 | 0.02083 | 414（93.5%） | ≈2h53m；Precision 恒 1.0；Recall(Lit) 0.315 |
| 3 | `exp1_ent_b60_s0` | ⬜ | — | — | — | — | |
| 4 | `exp1_coreset_b60_s0` | ⬜ | — | — | — | — | |
| 5 | `exp1_badge_b60_s0` | ⬜ | — | — | — | — | |
| 6 | `exp1_lfosa_b60_s0` | ⬜ | — | — | — | — | 先确认集成可用 |
| 7+ | seeds 1 / 2 | ⬜ | — | — | — | — | 6 臂跑齐后补 |

单 run ≈ 2.5–3.2 h（H100 实测）；6 臂 × 1 seed ≈ 16–19 h（串行）。

> **首对比要点（JODA vs Random，2026-10-11，同预算 12,480）**：cycle 0 逐位一致 → 差异全部来自选样器；
> 质量 final：avg **0.02236 vs 0.01576（+41.8%）**、acc **0.02808 vs 0.02083（+34.8%）**、f1 **0.02356 vs 0.01878（+25.5%）**；
> bal_acc（全已知类）**0.02351 vs 0.01617（+45.4%）**、提升类平均召回 **0.0171 vs 0.0102**（共有类上 +54%）→ JODA“类少但学得更深”；发现数 **387 vs 414**（广度 Random 胜）。
> → A1 拆分：质量 ✅ / 广度 ❌；单 seed，定论待 seeds 1/2。对比图 `results/_figs/compare_JODA_vs_Random.png`（`scripts/plot_compare.py`）。

## 7. 坑点与证据

- JODA 选样打分已向量化；对拍脚本 `common/diagnostics/check_joda_greedy_equiv.py`。
- 无 O 时 OE 项恒为 0（等价纯 CE）；**已标注但未提升的 D 类样本对损失零贡献**（OE 掩码，见 notes §2.26.3）。
- 全量记录 / 口径证据 → [`../notes.md`](../notes.md) §2.26、§2.34、§2.35、§2.36（Random 完成 + 首对比）。
