# RxRx1 baseline · 指标规范 v1.0

> **本文件是 `exp/rxrx1/baseline/` 下所有实验报告与脚本的唯一指标口径来源。**
> 报告里出现的指标名必须能在本文件查到；查不到的名字视为不规范。
>
> 定稿：2026-12-13　｜　适用：01_probing 之后的全部实验（含 02 的重跑）

---

## 0. 一句话

指标名 = **在哪个 split 上、用哪种度量、怎么聚合、在哪个类别空间**，四段全写、不许省略。

```
{split}/{measure}_{agg}_{class_space}
```

例：`test/recall_macro_ind`
读作「在 14 个留出 experiment 的测试集上，对 696 个 InD 类逐类求召回再平均」。

**为什么必须四段**：历史上出过三次实际误读——裸 `acc`（不知 top-1 还是 top-5）、
`acc_avg` 一名两义（既指样本微平均又指实验平均）、`Test Acc` 子集口径（分母剔除未发现类）
被当成全量准确率。三次都源于"某一段被省略"。

---

## 1. 四个维度

### 1.1 `split` — 数据切分

| split | 定义 | 图像 | 类数 | InD 696 | D 443 | experiment | 备注 |
|---|---|---:|---:|---:|---:|---|---|
| `train_site1` | WILDS `train` ∧ `site==1` | 40,612 | 1,139 | 26,018 | 14,594 | 33（已见） | AL 的池 |
| `train_site2` | WILDS `train` ∧ `site==2` | 40,612 | 1,139 | 26,018 | 14,594 | 33（**同一批**） | ⚠️ 与 `train_site1` 共享 40,612 个 well |
| `val` | WILDS `val`（两 site 都在） | 9,854 | 1,139 | 6,310 | 3,544 | 4（未见） | 早停/模型选择 |
| `test` | WILDS `test`（两 site 都在） | 34,432 | 1,139 | 22,064 | 12,368 | 14（未见） | **主评测** |
| `train_all` | WILDS `train` 全量（两 site） | 81,224 | 1,139 | 52,036 | 29,188 | 33（已见） | 全量训练用 |
| `train` | 本次运行**实际用于训练**的样本 | 视实验 | 视实验 | — | — | — | 特殊：只用于 `train/top1_micro_train`（过/欠拟合判断） |

**两条硬约束**

1. `train_site1` 与 `train_site2` 的 **well_id 集合完全相同**（已核验），配对后 `sirna_id` 一致率 100%。
   二者是**同一个孔的两个相邻视野**，共享染色批次、细胞密度、板位置。
   → `train_site2` **不是独立测试集**，只能作"seen-well 上界探针"，且**必须标注泄漏**。
2. 一旦用 `train_all` 训练，`train_site2` 就完全泄漏，必须停用。

**`test` 不是类别 OOD。** WILDS 的 `val`/`test` 与 `train` 的 experiment 零重叠，但
**类别空间完全相同（都是 1,139 类）**，属于 closed-set domain shift（批次偏移）。
三个被混用过的概念，本规范强制区分：

| 概念 | 定义 | 本项目状态 |
|---|---|---|
| **near-OOD** | D 类 443 个（与 InD 同模态、可发现） | ✅ 存在于 `train_site1` 与 `val`/`test` |
| **far-OOD** | 外域数据集（CIFAR / Places365 等注入） | ❌ **不存在**（协议 `far_classes: [-1]`） |
| `val` / `test` | 留出 experiment 的切分 | ✅ 存在，**类别相同** |

### 1.2 `class_space` — 类别空间（决定分母与宏平均范围）

| class_space | 类数 | 分母的样本 | 宏平均遍历的类 | 用在哪 |
|---|---:|---|---|---|
| `all` | 1,139 | 该 split 全部样本 | 全部 1,139 类 | 验证实验主指标、OSDAL 主指标 |
| `ind` | 696 | 真值 ∈ InD 696 的样本 | 696 个 InD 类 | 只关心任务相关类 |
| `disc` | 443 | 真值 ∈ D 443 的样本 | 443 个待发现类 | 发现质量诊断 |
| `known` | 动态 | 真值 ∈ 当前已提升类集的样本 | 当前已知类 | ⚠️ 仅兼容旧报告，不作主指标 |

**规则**：预测值总在"模型输出空间"内；`class_space` 决定**分母取哪些样本**。
定下类别空间后，分母的样本过滤与宏平均的类集合**同时确定**。

> **宏平均的分母固定为 $\lvert C_{\mathcal S}\rvert$**（all=1139 / ind=696 / disc=443 /
> known=输出空间类数）。某类在该评估集里**没有样本时召回记 0**（$0/0\equiv0$）。
> 这样 `recall_macro_all` 与 OSDAL 的 $\text{Avg Acc}=\frac{C_{\text{known}}}{1139}\times\text{macro\_recall}$
> **严格等价**，即使在只含 InD 的子集上评估也不会退化。
>
> 反例（已修复的旧实现）：分母取"有样本的类"，则在 InD-only 子集上
> `recall_macro_all` 会等于 `recall_macro_ind`（8.19%），虚高 63%。

> `_known` 把"未发现的类"整批从分母剔除，会让数字系统性偏高，
> 不得作为主指标，也不得与 `all` 相减。

### 1.3 `agg` — 聚合方式（谁一票）

| agg | 谁一票 | 适用 measure | 说明 |
|---|---|---|---|
| `micro` | 每个**样本**一票 | 全部 | rank / nll / ece 的 `micro` = 对样本取平均 |
| `macro` | 每个**类**一票 | recall / f1 / rank / nll | 先逐类算再对类平均 |
| `exp_mean` | 每个 **experiment** 一票 | top1 / top5 / recall / f1 | 先分组算 micro，再对实验取算术平均 |
| `exp_worst` | — | 同上 | 上述分组结果的最小值 |
| `exp_std` | — | 同上 | 上述分组结果的标准差 |
| `ct_<NAME>` | 每个 **cell_type** 一票 | top1 / top5 / recall / f1 | `HUVEC` / `HEPG2` / `RPE` / `U2OS` |
| `size_<tier>` | 档内每类一票 | recall / f1 | 按类在 `train_site1` 的样本数等分三档，`t1` 最少 → `t3` 最多 |

> ⚠️ `exp_mean` **不是** `micro`。二者数值不同，且只有 `exp_mean` 回答"跨批次是否均衡"。
> 历史事故正是把 `exp_mean` 写成 `acc_avg` 后被当作 pooled 微平均。

### 1.4 `measure` — 度量

| measure | 全称 | 输出 | 公式 | 方向 |
|---|---|---|---|---|
| `top1` | top-1 accuracy | $[0,1]$ | E1 | 越大越好 |
| `top5` | top-5 accuracy | $[0,1]$ | E2 | 越大越好 |
| `recall` | 召回（配 macro 即 balanced accuracy） | $[0,1]$ | E3 | 越大越好 |
| `f1` | F1 分数 | $[0,1]$ | E4 | 越大越好 |
| `rank` | 真值类在 logit 排序中的平均名次 | $[1,1139]$ | E5 | 越小越好 |
| `nll` | 负对数似然 | $[0,\infty)$ | E6 | 越小越好 |
| `ece` | 期望校准误差（15 bin） | $[0,1]$ | E7 | 越小越好 |
| `knn1` | 免训练的 1-近邻命中率 | $[0,1]$ | E8 | 越大越好 |
| `knn5` | 免训练的 5-近邻命中率 | $[0,1]$ | E8 | 越大越好 |

> **例外**：`aniso`（特征各向异性）不遵循本骨架——它不涉及预测，也没有 `agg` 与 `split`。
> 写法固定为 `aniso`（对某个特征集算），见 E9。

---

## 2. 指标总表

> 下表"指标名"列以 `split=test` 为例。换 split 只替换第一段，其余不变。
> 公式编号见第 3 节。

### 2.1 主指标（**决定结论，只有两个**）

| # | 指标名 | measure | agg | class_space | 回答的科学问题 | 公式 |
|---:|---|---|---|---|---|---|
| P1 | `test/top1_micro_all` | top1 | micro | all | 全部 1,139 类里，猜对的比例是多少？能否对标 WILDS 文献（≈30%）？ | E1 |
| P2 | `test/recall_macro_all` | recall | macro | all | 平均每个类认出多少？（未发现类记 0 → 等价 OSDAL `Avg Acc`） | E3 |

### 2.2 必报辅指标

| # | 指标名 | measure | agg | class_space | 回答的科学问题 | 公式 |
|---:|---|---|---|---|---|---|
| S1 | `test/top5_micro_all` | top5 | micro | all | 是"完全没学到"还是"学到了但排不进第一"？ | E2 |
| S2 | `test/f1_macro_all` | f1 | macro | all | 误报有多严重？（与 P2 的差距即误报代价） | E4 |
| S3 | `test/rank_micro_all` | rank | micro | all | 连续性排序质量——top-1 相同时谁真的更好？ | E5 |
| S4 | `test/top1_micro_ind` | top1 | micro | ind | 只看 696 个任务相关类，认出多少？ | E1 |
| S5 | `test/recall_macro_ind` | recall | macro | ind | 696 类的均衡表现（老指标 `bal_acc_ind`） | E3 |
| S6 | `test/recall_macro_disc` | recall | macro | disc | 443 个"发现"的类到底学会没有？ | E3 |
| S7 | `test/top1_exp_mean_all` | top1 | exp_mean | all | 每个 experiment 一票，跨批次平均表现？ | E10 |
| S8 | `test/top1_exp_worst_all` | top1 | exp_worst | all | 最差批次有多差？（生物学应用的关键） | E10 |
| S9 | `test/top1_exp_std_all` | top1 | exp_std | all | 批次间波动多大？ | E10 |
| S10 | `test/top1_ct_HUVEC_all` | top1 | ct_HUVEC | all | 四种细胞系分别表现如何（另 3 个：`ct_HEPG2` / `ct_RPE` / `ct_U2OS`） | E11 |
| S11 | `test/recall_macro_size_t1_all` | recall | size_t1 | all | 样本最少的 1/3 类表现如何（另 2 个：`size_t2` / `size_t3`） | E12 |
| S12 | `test/nll_micro_all` | nll | micro | all | 概率质量如何？energy 依赖 logit，NLL 是能量排序可信度的前提 | E6 |
| S13 | `test/ece_micro_all` | ece | micro | all | 概率与真实频率是否对齐？校准差 → energy 排序不可信 → 选择器失效 | E7 |

### 2.3 诊断指标（不参与结论）

| # | 指标名 | measure | agg | class_space | 回答的科学问题 | 公式 |
|---:|---|---|---|---|---|---|
| D1 | `test/knn1_micro_ind` | knn1 | micro | ind | **不训练**的特征质量：backbone 本身有判别力吗？ | E8 |
| D2 | `test/knn5_micro_ind` | knn5 | micro | ind | 同上，容忍前 5 | E8 |
| D3 | `train/top1_micro_all` | top1 | micro | all | 训练集自身准确率（判断欠拟合 / 过拟合） | E1 |
| D4 | `aniso` | — | — | — | 特征各向异性 → 建支持域前是否必须去均值 | E9 |
| D5 | `gap` | — | — | — | `train/top1_micro_all − test/top1_micro_all`（跨两行计算，不随行存储） | — |

> **D1/D2 的判别规则**：kNN 已明显高于线性头 → 是训练/正则问题；
> kNN 也接近随机 → 是特征问题。这是把"backbone 弱"与"头没训好"分开的唯一手段。

### 2.4 AL 过程量（非准确率，随 cycle 记录）

| # | 指标名 | 计算 | 意义 |
|---:|---|---|---|
| A1 | `al_n_known` | $696+\#\{\text{已提升 D 类}\}$ | 分类头输出维度 |
| A2 | `al_n_discovered` | 累计标注 ≥ `t_e` 的 D 类数 | 发现能力 |
| A3 | `al_n_train` | 进入训练集的样本数（InD + 已提升类） | 有效训练量 |
| A4 | `al_budget` | $3480+1000\times\{\text{已完成查询轮数}\}$ | 标注预算（按查询次数计） |
| A5 | `al_sel_precision` | 本轮选中样本中真值 ∈ InD 的占比（参照：池内 InD 占 **64.1%**） | 选择器是否筛掉了 D |
| A6 | `al_sel_energy_mean` / `al_sel_energy_std` | 校准集上 $E(x)=-\log\sum_k e^{z_k}$ 的均值 / 标准差 | 能量尺度（跨轮漂移需监控） |
| A7 | `al_sel_threshold` | Youden-J 最优能量阈值（正类 = D 类） | 过滤器工作点 |
| A8 | `al_sel_kept` | 过滤后候选数 $\#\{x:E(x)<\tau\}$ | 过滤强度；不足配额时需补足 |
| A9 | `al_retrain_epoch` | 早停选中的 epoch | 训练充分度 |

---

## 3. 公式

记号：$y_i$ 真值类，$\hat y_i$ 预测类，$p_{i,c}$ 类 $c$ 的概率，$n_c=\#\{i:y_i=c\}$；
$\mathcal S$ = 该 `class_space` 下的样本集合，$C_\mathcal S$ = 该 class_space 的类集合。

### E1 · top-1 微平均准确率

$$\text{top1}=\frac{1}{\lvert\mathcal S\rvert}\sum_{i\in\mathcal S}\mathbb 1\big[\hat y_i=y_i\big]$$

### E2 · top-5 微平均准确率

$$\text{top5}=\frac{1}{\lvert\mathcal S\rvert}\sum_{i\in\mathcal S}\mathbb 1\big[y_i\in\text{Top-}5(p_{i,\cdot})\big]$$

### E3 · 宏平均召回（配 `macro` 时即 balanced accuracy）

$$\text{recall}=\frac{1}{\lvert C_\mathcal S\rvert}\sum_{c\in C_\mathcal S}\frac{\#\{i\in\mathcal S:y_i=c\wedge\hat y_i=c\}}{n_c},\qquad \frac{0}{0}\equiv 0$$

- 分母是 **$|C_\mathcal S|$（固定）**，不是"有样本的类数"
- 类 $c$ 在 $\mathcal S$ 中无样本时，该项直接贡献 0

**可加性**（用于分解 P2）：

$$\text{recall\_macro\_all}=\frac{696\times\text{recall\_macro\_ind}+443\times\text{recall\_macro\_disc}}{1139}$$

### E4 · 宏平均 F1

$$P_c=\frac{TP_c}{TP_c+FP_c},\quad R_c=\frac{TP_c}{TP_c+FN_c},\quad F1_c=\frac{2P_cR_c}{P_c+R_c};\qquad \text{f1}=\frac{1}{\lvert C_\mathcal S\rvert}\sum_{c\in C_\mathcal S} F1_c$$

> 分母同样**固定为 $|C_\mathcal S|$**；无支撑或无预测的类 $F1\equiv 0$，不剔除。

### E5 · 真值类平均名次

$$\text{rank}=\frac{1}{\lvert\mathcal S\rvert}\sum_{i\in\mathcal S}\Big(1+\#\{j:p_{i,j}>p_{i,y_i}\}\Big)$$

### E6 · 负对数似然

$$\text{nll}=-\frac{1}{\lvert\mathcal S\rvert}\sum_{i\in\mathcal S}\log p_{i,y_i}$$

### E7 · 期望校准误差（15 个等宽置信区间）

$$\text{ece}=\sum_{b=1}^{15}\frac{\lvert B_b\rvert}{\lvert\mathcal S\rvert}\Big\lvert \mathrm{acc}(B_b)-\mathrm{conf}(B_b)\Big\rvert$$

### E8 · 免训练 kNN 命中率

$$g(q)=\text{top-}k\ \text{的最近邻（cosine，特征 L2 归一化后）};\qquad \text{knn}k=\frac{1}{\lvert Q\rvert}\sum_{q\in Q}\mathbb 1\Big[y_{g(q)}=y_q\Big]$$

gallery = `train_site1` 的冻结特征，query = 目标 split。

### E9 · 各向异性

$$\text{aniso}=\frac{\lVert \bar x\rVert}{\frac{1}{N}\sum_i\lVert x_i\rVert}\in[0,1]$$

### E10 · 按 experiment 分组（`exp_mean` / `exp_worst` / `exp_std`）

$$\text{top1}_e=\frac{1}{N_e}\sum_{i\in e}\mathbb 1[\hat y_i=y_i];\qquad
\text{exp\_mean}=\frac{1}{\lvert E\rvert}\sum_{e\in E}\text{top1}_e,\quad
\text{exp\_worst}=\min_e\text{top1}_e,\quad
\text{exp\_std}=\mathrm{std}_e(\text{top1}_e)$$

### E11 · 按 cell_type 分组

同 E10，分组键换成 `cell_type`，4 个值各自成一个指标。

### E12 · 按类规模分档

把 $C_\mathcal S$ 按其在 `train_site1` 中的样本数升序排序，等分三档各 ≈380 类；
档内套用 E3（分母 = 档内类数，固定）。

---

## 4. 参照阶梯

| 参照点 | `top1_micro_all` | `recall_macro_all` | 说明 |
|---|---:|---:|---|
| 随机猜 | 0.0878% | 0.0878% | $1/1139$ |
| 随机 top-5 | 0.4390% | — | $5/1139$ |
| 全猜最常见类 | 0.447%（`test`）/ 0.377%（`train_site2`） | ≈0.09% | 最大类 154 / 153 张 |
| DINOv3 冻结 + 投影头，`train_site1` 全量 InD 标注（26,018） | 11.74%（`ind`）/ 8.19%（`ind`） | 8.19% | CPU 口径；GPU 为 12.88% |
| ResNet18FL 全微调 AL final（12,480 标注，2026-10-11） | —（子集口径 2.81%） | 2.24% | 旧报告 `Test Avg Acc` |
| **WILDS 官方 ResNet50 全微调 90 ep** | **≈30%** | — | 文献基准 |
| **进入文献量级的门槛** | **≥25%** | **≥20%** | 低于此，方法对比只是噪声 |

对照基线（`_ind` 空间）：随机 $1/696=0.1437$%。

---

## 5. 指标分级与报告要求

| 级别 | 指标 | 报告要求 |
|---|---|---|
| 主 | P1、P2 | **每次都报**，主结论只用这两个 |
| 辅 | S1–S13 | 每次都报，只用于解释"差在哪"，不得单独作为结论 |
| 诊断 | D1–D5 | 至少报 D1、D3、D5；D4 在建支持域时必须报 |
| 过程 | A1–A9 | 仅 AL 实验，逐 cycle 报 |

**报告必须给出**：`mean ± std`（N seeds）、N、**每个 seed 的原始值**、`device`、可训练参数量、wallclock。

---

## 6. 判定规则（预注册，事后不得修改）

1. **主判定**：在对比的两组之间，`test/top1_micro_all` 的**相对提升 ≥ 20%**，
   且**同 seed 配对差值 ≥ 2/3 同向** → 判"有效"。
2. 相对提升 < 20%，或方向在不同 seed 间不一致 → 判"**不可区分**"。
   不得用"中途某轮更高"或"某个辅指标更高"来主张有效性。
3. 主判定通过后，才允许展开讨论辅指标。
4. 任何跨 `split` / 跨 `device` / 跨归一化 / 跨 `class_space` 的数字**不得**直接相减或比较。
5. 跨越"未发现类"与"已发现类"的比较，必须指定 `class_space`（`all` vs `known`），并注明口径差异。

> **为什么用相对提升而不是绝对百分点**：2026-12 的教训——用"1.0 个百分点"作阈值，
> 在 13% 的基数上等于 7.7% 相对提升，在 2% 的基数上等于 50% 相对提升，
> 同一规则在不同基数下严苛程度差 6 倍。相对提升与基数无关。

---

## 7. 旧名 → 新名 迁移表

| 旧名 | 新名 | 备注 |
|---|---|---|
| `acc`（裸） | **禁止使用** | 必须补全 agg / class_space |
| `acc_ind` | `*/top1_micro_ind` | |
| `acc_all` | `*/top1_micro_all` | |
| `balanced_acc` / `bal_acc` | `*/recall_macro_{class_space}` | 必须补 class_space |
| `bal_acc_ind` | `*/recall_macro_ind` | |
| `avg_acc_full` | `*/recall_macro_all` | **公式相同**（未发现类记 0） |
| `Test Avg Acc`（2026-10 旧报告） | `*/recall_macro_all` | 口径一致，可对齐 |
| `Test Acc`（2026-10 旧报告） | `*/top1_micro_known` | 子集口径，**不可**与 `top1_micro_all` 混用 |
| `f1_macro` | `*/f1_macro_all` | |
| `Test F1`（旧报告） | **无直接对应** | 那是 weighted-F1，不是 macro |
| `acc_avg` / `acc_avg_exp` | `*/top1_exp_mean_{class_space}` | **不是** micro |
| `acc_worst` / `acc_worst_exp` | `*/top1_exp_worst_{class_space}` | |
| `proj_knn1` | `*/knn1_micro_ind` | |
| `proj_aniso` | `aniso` | |
| `train_acc` | `train/top1_micro_all` | |
| `selection_precision` | `al_sel_precision` | |
| `n_discovered` / `n_known` | `al_n_discovered` / `al_n_known` | |
| `budget_used` | `al_budget` | |
| split `pool` | `train_site1` | |
| split `id_test` | `train_site2` | ⚠️ 与 `train_site1` 同孔，泄漏 |
| split `ood_val` | `val` | 4 个留出 experiment |
| split `ood_test` | `test` | 14 个留出 experiment |

---

## 8. 产物格式

### 8.1 主表（长表）

一行 = 一个 `(exp_id, variant, seed, split)`。
**`split` 是一个独立列，因此指标列名不再带 split 前缀**（`train` 也只是 split 的一个取值）。

```
exp_id, variant, seed, split, n_eval, n_params_trainable, device, wallclock_min,
top1_micro_all, top5_micro_all, recall_macro_all, f1_macro_all,
rank_micro_all, nll_micro_all, ece_micro_all,
top1_micro_ind, recall_macro_ind, recall_macro_disc,
top1_exp_mean_all, top1_exp_worst_all, top1_exp_std_all,
top1_ct_HUVEC_all, top1_ct_HEPG2_all, top1_ct_RPE_all, top1_ct_U2OS_all,
recall_macro_size_t1_all, recall_macro_size_t2_all, recall_macro_size_t3_all,
knn1_micro_ind, knn5_micro_ind
```

- `train` 作为 `split` 的一个取值出现时，只填 `top1_micro_all`（其余列留空）
- `gap` = 同一 `(exp_id, variant, seed)` 下 `train` 行与 `test` 行之差，**跨行计算**，不随行存储
- `aniso` 与 split 无关，单独写在 `features_meta.json`（每个特征缓存一份）

### 8.2 AL 实验的附加列

在 8.1 基础上增一列 `cycle`，并追加：`al_n_known, al_n_discovered, al_n_train, al_budget, al_sel_precision, al_sel_energy_mean, al_sel_energy_std, al_sel_threshold, al_sel_kept, al_retrain_epoch`。

---

## 9. 禁止事项

| # | 禁止 | 原因 |
|---:|---|---|
| 1 | 出现裸 `acc` | 一名多义 |
| 2 | 用 `exp_mean` 简称为 `acc` | 与 micro 数值不同 |
| 3 | 拿 `Test Acc`（子集口径）与 `top1_micro_all` 比较 | 分母不同 |
| 4 | 拿 `train_site2` 结果主张泛化 | 与 `train_site1` 同孔，泄漏 |
| 5 | 把 `test` 称作"类别 OOD 测试集" | 类别空间完全相同，只是批次不同 |
| 6 | 跨设备（CPU/GPU）直接比数字 | 已实测：同代码同超参 12.88% vs 11.74% |
| 7 | 跨归一化直接比数字 | 输入分布不同 |
| 8 | 用绝对百分点做阈值而不看基数 | 基数 2% → 30% 时严苛度差 6 倍 |
| 9 | 只报均值不报每个 seed | 无法判断配对方向 |
| 10 | 在 `train_all` 上训练后仍用 `train_site2` 评测 | 完全泄漏 |
| 11 | 把 weighted-F1 与 macro-F1 混用 | 两种聚合方式，差数倍 |

---

## 10. 待补（本版未覆盖）

| 项 | 状态 |
|---|---|
| `auc` 类指标（检测 near-OOD / far-OOD 的 AUROC） | 未定义；当前 `far_classes: [-1]`，只有 near-OOD 可用 |
| 发现曲线的聚合量（如 `discovery_AUC`） | 目前只有 `al_n_discovered` 逐 cycle 记录 |
| 分 experiment 的校准误差 | 目前只有整体 ECE |
| 特征空间支持域类指标（P/N 支持域的体积、覆盖） | 待 03 阶段定义 |
