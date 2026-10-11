# 实验一 · 远 OOD（far-OOD）讨论记录

> **本文件性质**：实验一中关于 **far-OOD 的选型、难度判定与构造方案**的**讨论留痕与决策台账**。
> 后续所有相关讨论都必须追加到本文件（见末尾「讨论留痕」），不要在别处另开。
>
> **与其他文件的分工**：
> - `protocol.md` —— 给人看的**规范协议**（正式结论）
> - `notes.md` —— AI 维护的**全量实现记录 / 坑点**
> - **本文件** —— far-OOD 这一个议题的**讨论过程与决策依据**（含被否决的方案）
>
> **结论标记约定**（本文件全部使用）：
> - 【实测】= 有命令与原始输出支撑
> - 【读码】= 从源码直接读出的事实（附 `文件:行号`）
> - 【预判】= 尚未验证的推断，**不得当作结论使用**
> - 【待决】= 需要人拍板

---

## 0. 为什么 far-OOD 值得单独立一份文件

实验一的 H1 是「联合过滤机制是否稳定优越」。**池里 far-OOD 的"难度"直接决定 H1 能不能被检验**——
如果 O 太容易分，过滤被"送分"，则 `E1-2 (No OE)`、`E1-3 (No Filter)` 与主实验**结果无差别**，H1 变成空命题。

因此这不是"加个噪声凑数"的工程细节，而是**实验设计的前置条件**。

---

## 1. JODA 过滤到底在做什么（先把口径钉死）

【读码】`JODA/src/joda_al/Selection_Methods/Coverage_Based_Methods/Joda_logic.py`

### 1.1 打分

```python
# :1431-1432
def get_energy_score(logits):
    return -torch.logsumexp(logits, dim=1)
```

> ⚠️ 注意符号：这是**常见的 energy 取负**。本文后面说的"energy 越大"= **越像 far-OOD**。

### 1.2 标签映射（三类样本的归属）

```python
# :152
ood_stats = (true_labels_batch < 0) * 2 + (true_labels_batch >= self.num_class)
```

| 样本类型 | `label` | `ood_stats` | 在阈值估计中的角色 |
|---|---|---|---|
| **far-OOD (O)** | `-1` | **2** | **正类** |
| Discovery / near-OOD (D) | `>= num_class` | **1** | **目标侧（必须保留）** |
| InD (I) | `0 .. num_class-1` | 0 | 目标侧 |

**关键设计意图**：**D 类被刻意放在"目标侧"，不是正类**——因为 D 是"待发现的对象"，绝不能被过滤掉。

### 1.3 阈值估计（Youden J）

```python
# :169-183
def estimate_ood_threshold(self, all_statistics, mean_stats, std_stats):
    metric = self.get_separation_metric(all_statistics, mean_stats, std_stats)
    if self.scenario == "osal":
        ood_stats = (all_statistics[:, 6] == 1).float()      # ← 正类 = D
    else:
        ood_stats = (all_statistics[:, 6] == 2).float()      # ← 正类 = far-OOD
    if torch.unique(ood_stats).numel() < 2:
        self.optimal_threshold = None
        gl_info("OOD threshold omitted: labeled pool does not contain both InD and far-OOD samples")
        return
    fpr, tpr, thresholds = roc_curve(ood_stats, metric)
    youden_j = tpr - fpr
    self.optimal_threshold = thresholds[youden_j.argmax()]
```

- `data_scenario="osal"` 时正类变成 **D**；实验一用 **`osal-extending`** → `scenario == "osal"` 为假 → 走 `else` → **正类 = far-OOD** ✔
- **这就是"必须同时有 InD 与 far-OOD 才能估阈值"的来源**；否则 `optimal_threshold = None`

### 1.4 应用

```python
# :210-217
def get_ind_candidate_mask(self, statistics):
    if (not self.apply_ood_filter or self.seperator != "metric"
            or self.optimal_threshold is None):
        return torch.ones(len(statistics), dtype=torch.bool)   # 全通过
    metric = self.get_separation_metric(statistics)
    return metric < self.optimal_threshold                      # 小于阈值 → 保留
```

`sep_metric="energy"`（实验一配置）→ `metric = statistics[:, 3]` = energy。

### 1.5 小结：过滤的"难度"有精确对应物

> **难度 ≡ `J_max = max_τ (TPR − FPR)`**，O 为正类。
> 这正好是 JODA 自己优化的量，因此用它做预检判据是**口径一致**的。

---

## 2. 为什么"越难越好"是错的

| `J_max` | 含义 | 对 H1 的后果 |
|---|---|---|
| **≈ 1.0** | 平凡可分 | 过滤"送分" → E1-2 / E1-3 与主实验无差别 → **不合格** |
| **0.70 – 0.95** | 可分辨，但必须靠训练 | ← **理想区间**【待决】 |
| ~ 0.5 / J ≈ 0 | 完全不可分 | 过滤必然失效；结论是"任务病态"而非"方法缺陷" |
| 明显 < 0 | 方向反了（O 的 energy 反而更低） | 通常是**归一化口径不一致**的信号 |

---

## 3. 已有实测：噪声（F2）确实是"送分"

【实测】冒烟 `smoke_joda_rxrx1`（I=6, D=4, L0=12, q=200, cycles=2, O=F2 噪声 200 张）

### 3.1 数字链（逐项自洽）

| 位置 | 数量 | 说明 |
|---|---|---|
| 池总量 | 530 | = 330 真实图 + **200 噪声** |
| cycle 0 标注 200 张 | 真实 **29** + 噪声 **171** | precision 0.145 → `200 × 0.145 ≈ 29` |
| cycle 1 未标注池 | 518 − 200 = **318** | = 真实 289 + **噪声 29**（`200 − 171`）|
| cycle 1 过滤后候选 | **289 / 318** | **恰好滤掉 29 张** |
| cycle 1 选择精度 | **1.0** | 零误伤 |

### 3.2 结论

> **过滤把 29 张剩余噪声一张不差地全滤掉、零误伤、precision 一步到 1.0。**
> 说明噪声与荧光显微图在 energy 上是**平凡可分**的 → **F2 不能进主实验**。

### 3.3 过滤在冒烟中的完整生命周期（实证）

```
cycle 0: OOD threshold omitted: labeled pool does not contain both InD and far-OOD samples
         → 过滤被跳过（与论文「第 0 轮不过滤」一致）
         → Joda candidates after OOD filtering: 518/518        （全通过）
         → Selection Precision: 0.145                          （噪声被大量选中）
cycle 1: Optimal threshold: -2.0831151008605957
         → Joda candidates after OOD filtering: 289/318        （滤掉 29）
         → Selection Precision: 1.0
```

**这三年一组的对照，就是"O 决定过滤开关"的直接证据。**

### 3.4 F2（噪声）的合法用途

零依赖、秒级、可离线生成 → 适合做：
1. **链路冒烟**：验证 `label == -1` 通路、阈值估计代码、跳过守卫、OE 的 `triplet_mode` 方向
2. **难度判据的"已知平凡"锚点**（见 §5）

**不适合**：主实验（会把 H1 变成平凡问题）。

---

## 4. 核心指标：为什么是 `O vs D` 而不是 `O vs ID`

【读码 + 推理】

D 类虽然也是"模型没见过"的，但**它们在 cycle k 时同样未见**（这正是"待发现"的含义），
所以 **D 的 energy 分布会向 O 那一侧偏移**。

于是过滤器面对的真实困境不是"能否分开 O 和 ID"，而是：

> **能否在"energy 都偏高"的一堆样本里，区分"该丢的 O"和"该留的 D"？**

若某 O 的 `O vs D` 分布高度重叠，过滤器必然二选一：

- 阈值取高 → O 漏进来 → precision 掉、标注集被污染、**误导类提升**
- 阈值取低 → **D 被误删** → `n_discovered` 崩

**因此 `J_max(O vs D)` / `AUC(O vs D)` 是本预检的核心指标**，而不是 `O vs ID`。
噪声的 `AUC(O vs D)` 会是 1.0（D 与噪声毫无关系）→ 它在核心指标上立刻暴露"送分"。

> 📌 **公平性说明**：本预检需要用到"哪些类属于 D"的真值标签，这在实验流程内是未知的。
> 但预检**只用于离线选数据集**，不进入任何 run、不影响任何方法的可比性。
> 前提是：本文件 `notes.md` 中明确记录"预检使用了真值标签、仅用于数据集选择"。

---

## 5. 四层判据（从便宜到贵）

### L1 · 静态检查（秒级，零训练）

| 检查项 | 怎么算 | 红灯信号 |
|---|---|---|
| 归一化口径一致性 | O 与 I/D 是否走**同一** `EVAL_TRANSFORM`（`InstanceStandardize`）| 不一致 → energy 假性可分（`protocol.md` §3.3 已警告）|
| **跨通道变异** | 逐图算 `std_c(mean_hw(x_c))` | 见 §7 的 MNIST 隐忧 |
| 通道语义 | 单通道灰度 vs 真三通道 | O 是灰度复制 → 上一条爆表 |
| 分辨率 / 位深 | 与 256×256×3 的差异 | 差异越大越可能被"尺寸统计"分开 |

### L2 · 零微调 energy 检查（分钟级）

用 **ImageNet 预训练、未做任何 AL 微调**的模型直接算 energy，输出 `AUC / J_max (O vs I+D)`。

**判据**：若**未微调**的模型就能 `J_max ≳ 0.95` → 该 O 与任务无关地可分 → 不合格。

> 价值：把"难度"与"模型是否学到了东西"**解耦**。

### L3 · 训练后检查（需 cycle-0 模型，约 20 min）

用 B60 的真实 L0（3,480 张 / 696 类）按实验一超参训一个 cycle-0 模型，复刻 JODA 判据：

| 输出量 | 定义 | 为什么看它 |
|---|---|---|
| `τ*` | `roc_curve` + Youden J 最大化（**与 JODA 同一逻辑**）| 口径一致 |
| `J_max(O vs ID)` | O 为正类的 Youden J | 基础可分辨性 |
| **`J_max(O vs D)` / `AUC(O vs D)`** | D 为"未见过的近 OOD" | ← **核心**（§4）|
| **D 误删率** | 被 `metric ≥ τ*` 剔除的 D 样本比例 | OSDAL 最致命的失效模式 |
| **阈值敏感性** | τ 在 `τ* × (1±10%, 1±25%)` 扰动时 precision / O 剔除率的退化曲线 | 平凡 O 的 `J(τ)` 是**宽平台**；有意义 O 是**窄峰** |

### L4 · 消融敏感性（最贵，最决定性）

同一 O，跑「开过滤」vs「`apply_ood_filter: false`（= `protocol.md` E1-3）」。

- 若曲线**相同** → 过滤没起作用 → 该 O 对本实验无意义
- **建议只对最终选中的 O 做**（每个候选 O 都要一次完整 run）

---

## 6. 必须加"已知平凡"对照组（判据刻度标定）

判据的读数需要锚点。**预检必须同时对 F2 噪声算全套指标。**

这样得到的是一张**相对刻度**表，而不是孤立数字：

| 候选 O | `J_max(O vs ID)` | **`J_max(O vs D)`** | D 误删率 | 阈值敏感性 | 判定 |
|---|---|---|---|---|---|
| **F2 噪声**（锚点，已知平凡）| ≈1.00 | ≈1.00 | 0% | 宽平台 | 平凡（参照）|
| MNIST→PNG | 待测 | 待测 | 待测 | 待测 | 待测 |
| CIFAR-10→PNG | 待测 | 待测 | 待测 | 待测 | 待测 |
| Places365 子集 | 待测 | 待测 | 待测 | 待测 | 待测 |

**自检**：如果连噪声都没被判成"平凡" → 说明判据实现有问题，而非数据有问题。

---

## 7. 【预判】MNIST 的"通道捷径"隐忧（**尚未验证，勿当结论**）

MNIST 是**单通道灰度**图。转 RGB 时若把灰度值**复制三份**（`PIL.convert("RGB")` 或 `np.stack([a]*3, -1)`），则：

```
标准化前： R ≡ G ≡ B
InstanceStandardize 是逐通道归一化，通道内均值/标准差相同
标准化后： R ≡ G ≡ B  （仍然成立）
⇒ 跨通道变异 std_c(mean_hw(x_c)) ≡ 0
```

而 RxRx1 是真正的三通道（三个通道代表不同荧光标记），跨通道变异非零。

**后果（两端都是坏的）**：

1. 模型可以学到一条**与任务无关的捷径**："通道间方差为 0 → OOD" → 过滤又变成送分
2. **更糟**：RxRx1 中接近全背景、跨通道变异也很小的真实样本会被误判为 O 剔除 → **D/ID 假阳性**

**处置选项**【待决】：
- (a) 换**天然彩色**的 O（CIFAR / Places365 / ImageNet 子集）→ 无此捷径
- (b) 保留 MNIST，但在本文件量化这条捷径的强度并在论文中承认

> 本预判必须在 L1 上**实测确认或推翻**，不得直接引用为结论。

---

## 8. 实现方案

| 项 | 内容 |
|---|---|
| 脚本 | `exp/rxrx1/exp1_osal/scripts/check_ood_difficulty.py`（纳入仓库，可复现）|
| 输入 | 候选 O 目录（可多个对照）+ 划分 json + 模型配置 |
| 复用 | `exp/rxrx1/common/transforms.py::EVAL_TRANSFORM`；`exp/rxrx1/common/rxrx1_dataset.py::split_records`；`exp/rxrx1/common/eval_offline.py::build_model`（已能从 `arg_config.json` 读回模型名重建）|
| 输出 | 判据表（csv）+ energy 分布图 → `exp/rxrx1/exp1_osal/results/ood_screen/` |

**成本**：

| 层 | 成本 |
|---|---|
| L1 | 秒级 |
| L2 | 分钟级（一次推理，多个候选 O 可复用）|
| L3 | ~20 min 训 cycle-0 模型（**所有候选共用同一个模型**）+ 每个候选 O 几分钟推理 |
| L4 | 每个候选 O 一次完整 run（只对最终选中的做）|

**关键设计**：L2/L3 只跑一次模型，多个候选 O 共享 → 增加一个候选 O 的**边际成本只有几分钟**。

---

## 9. 待决问题

| # | 问题 | 建议 |
|---|---|---|
| **O1** | 判据区间定在哪 | `J_max(O vs D) ∈ [0.70, 0.95]` 且 D 误删率 < 5% |
| **O2** | 是否"预注册"（先定判据再看读数，再选数据）| **是**。否则"跑完发现某个 O 让 JODA 好看"就是事后挑数据（p-hacking）|
| **O3** | 候选 O 清单 | 噪声（锚点）+ MNIST + CIFAR-10 + 指定项 |
| **O4** | MNIST 通道捷径（§7）若被证实 | 换彩色 O，或承认并量化 |
| **O5** | 实验一的范围：全量 H1+H2+H3 / 缩到 H2+H3 / 折中（见 §11.7）| **折中（方案 C）**：H2+H3 为主，H1 降为 2-run 消融 |
| **O6** | H1 是否重写为 §12.7 的 H1′（含难度扫描 + 边界条件）| **是** |
| **O7** | 主指标是否由 `selection_precision` 换为 `acc_target`（固定预算）| **是**；precision 降为机制诊断量 |
| **O8** | 协议 E1-2 的 `loss_func: CrossEntropy` 会崩，改用 `OutlierExposure + lambda_oe: 0.0`（见 §13.3）| **改用已验证的替代写法** |

---

## 10. 预检之后**还**要确认的（流程校验，勿与难度校验混淆）

`protocol.md` §3.3 的 **InD : O 比例**（主设定 1:1，消融 5:1 / 1:2）只改变**池内构成**，不改变 O 的难度。
但以下两点需单独确认：

1. **O 从哪一轮开始进入标注池**（冒烟已实证：cycle 0 不含 O → 跳过过滤）
2. **`over_selection: 2.0` 是否改变 O 的混入比例**

---

## 11. 为什么不能“去掉 O，让 JODA 退化为闭集主动学习”

### 11.1 先把问题拆开

“退化为闭集 AL”落到具体设计上只有两种读法，而**两种都已存在**：

| 读法 | 池构成 | 实际等于 |
|---|---|---|
| **Q-A** 去掉 O，保留 D | I + D | **正好是 `protocol.md` 的 E1-3（No Filter）消融** |
| **Q-B** 去掉 O 和 D | 纯 I | **就是实验二**（`exp2_domain_shift`，Random 基线已跑通）|

所以“让 JODA 退化为闭集 AL”不是一个新实验，而是**已有实验的一个端点**。

### 11.2 代码级：去掉 O 会同时关掉三样东西

**① OE 损失项自动归零**（`JODA/src/joda_al/models/loss_functions.py:319-339`）

```python
inD_indices = (labels >= 0) & (labels < self.num_classes)
loss = self.classification_criterion(outputs[inD_indices], labels[inD_indices])
loss_oe = torch.tensor(0.0).to(self.device)
if self.triplet_mode == "triplet":
    ood_indices = (labels < 0).nonzero(as_tuple=True)[0]      # ← far-OOD
if len(ood_indices) > 0:                                      # ← 无 O 时不进这个分支
    loss_oe = -(outputs[ood_indices].mean(1) - logsumexp(outputs[ood_indices], dim=1)).mean()
    loss += self.lambda_oe * loss_oe                          # ← 整个 OE 项消失
```

`triplet_mode="triplet"` 时 OE 只作用于 `label < 0`。**没有 O ⇒ `ood_indices` 为空 ⇒
`lambda_oe` 设多大都不起作用。**

顺带一个易被忽略的事实：`inD_indices` 排除了 `label >= num_classes` 的样本
⇒ **已标注但尚未被提升的 D 类样本，对训练损失零贡献**（既不进 CE 也不进 OE）。
这是设计意图（“还不是已知类”），但意味着去掉 O 之后训练信号进一步变薄。

**② 过滤阈值恒为 `None`**（`Joda_logic.py:169-177`）

`ood_stats == 2` 恒为空 → `torch.unique().numel() < 2` → `optimal_threshold = None`
→ `get_ind_candidate_mask` 恒返回全 True。（这一点冒烟已实测：cycle 0 就是它。）

**③ `selection_precision` 在定义上无法失败**（`Selection_Methods/sample_selection.py:56`）

```python
precision = (len(inDindices) + nD) / query_size      # = (I + D) / (I + D + O)
```

无 O ⇒ `fD = 0` ⇒ **恒等于 1.0**。而且该指标仅在 `osal`/`osal_extending` 场景下才计算。

### 11.3 结论：那不是“简化版的 JODA”，是“另一个方法”

三样同时关掉后剩下：**SISOMe 选样 + Eq.4 类平衡 + 纯 CE 训练**。

- 它是个**合理且不平凡的**覆盖度型 AL 方法
- 但它**不是 JODA**：论文三个阶段里的前两个（OE 训练、过滤）都没了
- 后果：方法对照表里的 `Joda` 这一行**名不副实**；读者会误以为 JODA 的机制被验证过
- 且 `E1-2 (No OE)`、`E1-3 (No Filter)` 两个消融**自动作废**（它们与“主实验”成为同一件事）

### 11.4 诚实的账本：三个假设哪个还活着

| 假设 | 依赖 | 去掉 O 后 |
|---|---|---|
| **H1** 联合过滤机制是否稳定优越 | **O** | **直接死** |
| **H2** 发现机制在域偏移下是否可靠 | D | **存活** |
| **H3** 动态 t_e 是否优于固定 t_e | D | **存活** |

⇒ H2/H3 **不依赖 O**。这是“缩小实验一”这个想法**真正成立的部分**。

### 11.5 反对构造 O 的理由（公平起见，这些是真的）

1. **O 是人造的** → 引入作者自由度（researcher degree of freedom），可能被质疑为挑数据
2. **O 的数据源 / 许可 / 版本** 增加不可复现风险
3. **InD:O = 1:1 是任意的**，RxRx1 没有自然依据
4. **成本**：额外下载、预处理、预检

**但要注意**：这四条里，1 和 3 的解法是**透明化（预注册 + 量化难度 + 如实报告消融）**，
而不是删除。而且——**“选择不构造 O”本身也是一个作者自由度**：你相当于把实验调到了
一个 H1 必然为真的端点。删除并不能消除这个问题，只是把它藏起来。

### 11.6 最关键的洞察：真正的变量不是“要不要 O”，而是“O 有多难”

把三种情形并排看：

| 情形 | `selection_precision` | H1 |
|---|---|---|
| **无 O** | 恒 1.0 | 空命题 |
| **O = 噪声** | 实测一步到 1.0（§3）| 空命题 |
| **O 合适** | 需靠模型才能到 1.0 | **可检验** |

**“去掉 O”与“O 太简单”是同一种病**：都让 H1 失去检验力。

⇒ 正确动作不是二选一，而是：

> **把 O 的难度调到一个让 H1 有检验力的位置，并把这个难度公开度量出来。**

这正是本文件 §5 那套预检的目的。

### 11.7 三个可选方案【待决 O5】

| 方案 | 内容 | 成本 | 代价 |
|---|---|---|---|
| **A · 全量** | H1+H2+H3，用预检选出的 O | 72 runs，48–72 h | 最贵 |
| **B · 缩到发现** | 只做 H2+H3，**明确去掉 O** | 便宜 | **不再是 JODA**；须改名改指标；E1-2/E1-3 作废 |
| **C · 折中（推荐）** | 主实验做 H2+H3；**H1 降级为小规模消融**：`Joda` vs `Joda-NoFilter`，1 方案 × 1 个 O × 1 seed = **2 runs** | 便宜 | 无 —— 用最小成本保住与论文的对话能力 |

**方案 C 的逻辑**：H1 需要的其实只是“过滤有没有用”这一个对照。这个对照**不需要 72 runs**，
只需要配对的两个 run。而 H2/H3 才是 RxRx1 场景下的原创贡献。

---

## 12. 根本性问题：H1 把 OOD 纳入考量的意义究竟是什么

### 12.1 协议里 H1 的表述混淆了三种含义

原文：*“联合过滤机制在‘类多、样本稀疏、需自造 OOD’的真实场景下是否稳定优越”*。
拆开看其实是三个不同强度的主张：

| 编号 | 内容 | 强度 |
|---|---|---|
| **H1a** | 过滤器能有效剔除 O（precision 上升） | **接近恒真** —— 只要有过滤器且 O 可分，precision 必然上升 |
| **H1b** | 上一条的 precision 增益**真的转化为下游价值**（同等预算下 `acc_target` 更高）| ← **唯一有科学含量的一条** |
| **H1c** | 增益来自 **OE 表示学习**，而不是“挡掉噪声”这个平凡效果 | 需要与“事后启发式过滤”对照才能分离 |

### 12.2 根本问题一：H1 的可证伪性 —— 「O 的难度」是 H1 的**自变量**，不是干扰项

| O 的难度 | 各路方法的 `selection_precision` | H1 是否可证伪 |
|---|---|---|
| **平凡可分**（噪声）| 全部 ≈ 1.0 ⇒ 比较由**发现机制**决定 | **否**（过滤无法体现差异）|
| **中间带**（与 D 有重叠）| 分化；过滤器的阈值选择真的决定成败 | **是** ← **靶心** |
| **完全不可分** | 过滤要么什么都不过、要么把 D 一起误删 | **是**（但结论偏向“不要过滤”）|

⇒ **单个 O 只给你曲线上的一个点。** 只报“JODA 在某一个 O 上胜出”，证据是很脆弱的。

### 12.3 根本问题二（最根本）：O 的真正角色是“探针”，不是“靶子”

**D 本身就是 OOD-like** —— 它们是模型没见过的类。因此过滤器天然会误伤 D：

| 过滤器的两类错误 | 后果 |
|---|---|
| **漏掉 O**（阈值取高）| 标注预算浪费、标注集被污染、误导类提升 |
| **误删 D**（阈值取低）| `n_discovered` 崩、发现变慢 |

**O 在实验里的根本作用，不是“给过滤器一个去过滤的对象”，
而是“提供一个与 D 难以区分的对照物”，把「过滤 ↔ 发现」的内在张力暴露出来。**

⇒ 没有 O，这个张力永远不会被暴露；过滤器永远处于“不会犯错”的状态。
⇒ 这也正好解释了为什么核心指标必须是 `O vs D`（§4）——
**O 的难度实质上是在调「O 与 D 的混淆程度」，而不是在调“过滤器难不难”。**

### 12.4 根本问题三：主指标用错了

`selection_precision` 是**机制指标**（描述过滤器在做什么），不是**假设指标**。
H1 讲的是“省标注预算”，所以主指标应是：

- 固定预算下的 `acc_target`，或
- “达到某个目标精度所需的标注量”（budget-to-target）

`selection_precision` 降为**解释增益来源的诊断量**。

### 12.5 根本问题四：H1 最有价值的结果是**边界条件**，不是“过滤有效”

决策相关的问题不是“过滤有没有用”（几乎总是有用），而是：

> **什么时候不该过滤？**

所以 H1 的理想产出是一条**交叉点**：

> 在 O–D 混淆程度超过某个阈值 θ 后，过滤由净收益转为**净损失**（因为误删 D 的代价
> 超过了滤掉 O 的收益）。

这与 §2「越难越好是错的」一致，但更进一步：**中间带是靶心，越过它会变成负贡献。**

### 12.6 设计解法：把「O 的难度」做成一个**可控旋钮**

与其“在外部数据集里二选一”，不如让难度连续可调：

| 旋钮 | 做法 | 效果 |
|---|---|---|
| **高斯模糊 σ** | 对 O 图像施加越来越大的 blur | 破坏高频线索 → 越来越难分 |
| **下采样倍率** | 先降到 32/16 再升回 256 | 同上，且可量化 |
| **O–D 混合比** | 把真 D 图按比例掺进 O | 直接、可控地制造混淆 |
| ~~灰度化~~ | **避免** | 会引入通道捷径（见 §7）|

配 §5 的预检（L3 的 `AUC(O vs D)`）标定每一档，再选 2–3 档进 matrix。
**这样“O 的难度”就从作者的任意选择变成了可测量的实验轴。**

### 12.7 重写后的 H1′（建议）

> **H1′**：当 O 与 D 的混淆程度（以 `AUC(O vs D)` 度量）跨越一个区间时，
> JODA 的「OE 表示 + Youden 阈值过滤」在**同等标注预算**下
> 是否比「不处理」与「事后启发式过滤」得到更高的 `acc_target`，
> 并且其增益是否随混淆程度单调下降、在某个 θ 处**反号**。
>
> → 主指标：`acc_target`（固定预算）/ budget-to-target
> → 机制诊断：`selection_precision`、`D 误删率`、`n_discovered`
> → 自变量：混淆程度（用 §12.6 的旋钮扫 3 档）

### 12.8 一个诚实的替代结论

如果研究目标真的只关心 H2/H3（发现机制），那么正确的动作是：

| 做法 | 是否合法 |
|---|---|
| **正式删掉 H1**，在协议里明确声明“本实验不检验过滤组件” | ✅ 合法（明确划分范围）|
| 以“无 O”的退化方式**继续称为验 H1** | ❌ 不合法（名不副实 + E1-2/E1-3 消融作废）|

**删假设是合法的；退化地跑不是。** 这是 §11 与本节共同的落脚点。

---

## 13. 对照臂的定义：“不处理”与“事后启发式过滤”

（本节回答：H1′ 里那两个对照臂到底指什么、怎么实现、协议里有没有）

### 13.1 两者是什么

| 臂 | 含义 | 配置 |
|---|---|---|
| **不处理** | **完全不做 OOD 过滤**。选样只看 SISOMe + 类平衡，池里的 O 被当作普通候选一起参与排序 | `apply_ood_filter: false` |
| **事后启发式过滤** | **训练时不用 O 的监督信号**（无 OE）；训练完成后再用能量分 + Youden 阈值过滤。即“过滤”发生了，但**表示空间没有被 O 塑造过** | 无 OE + `apply_ood_filter: true` |

**关键区分不是“过不过滤”，而是“O 的监督信号进入的时机”：**

| 臂 | O 参与训练（OE）| 训练后定阈值过滤 |
|---|---|---|
| **JODA（主）** | ✔ 【事前】| ✔ |
| **事后启发式** | ✘ | ✔ |
| **不处理** | ✘ | ✘ |

“事前 / 事后”指的是：**O 是进入训练去塑造表示（事前），还是只在训练完成后用来定一个阈值（事后）。**

### 13.2 重要发现：这三条臂协议里**已经都有**，且构成一个 2×2

|  | 过滤 **开** | 过滤 **关** |
|---|---|---|
| **OE 开** | **E1-0**（JODA，主）| **← 缺失的一格**：OE 训练但不过滤 |
| **OE 关** | **E1-2**（事后启发式过滤）| **E1-3**（不处理）|

所以我的 H1′ 提案**不引入新机制**，只是把 E1-2 / E1-3 从“附带的消融”
提升为 **H1 的主对照**。

**缺失的第 4 格值得补上**，因为它能分离另一个问题：
**OE 训练本身（即使把过滤器丢掉）是否作为表示正则化就有用？**

### 13.3 ⚠️ 坑：协议里 E1-2 的写法会崩

**现象**：`loss_func: CrossEntropy` 在标注池含 far-OOD 后会报
`IndexError: Target -1 is out of bounds`。

**代码路径**（`JODA/src/joda_al/model_operations/pytorch/operations.py:30-33`）：

```python
if training_config["loss_func"] in ["OODCrossEntropy","OpenCrossEntropy","OutlierExposure","EnergyExposure"]:
    train_step = get_task_handler(task).train_step_OpenSet      # 4 元组契约，自带掩码
else:
    train_step = get_task_handler(task).train_step              # 原生 (scores, labels)
```

`CrossEntropy` 落到 `else` → `task_supports/pytorch/ClassificationHandler.py:182`
的 `target_loss = criterion(scores, labels)` → **没有任何对 `label == -1` 的掩码**
→ `nn.CrossEntropyLoss` 直接报 `IndexError: Target -1 is out of bounds` 【实测】。

而 `label == -1` 在标注池里**必然出现**（冒烟实测：cycle 0 就有 171 张 O 被选入）。

### 13.4 ✅ 替代实现（已实测验证）

用 **`loss_func: OutlierExposure` + `lambda_oe: 0.0`**：

```python
# loss_functions.py:338
loss += self.lambda_oe * loss_oe          # lambda_oe=0 → OE 项对 loss 贡献恒为 0
```

且它走 `train_step_OpenSet` 路径，**`-1` 样本被掩码剔除而非报错**。

**受控实测**（固定种子、同一模型、同一输入、标签 `[0,1,2,-1]`）：

```
手工纯 CE（InD 上）          = 2.566060
lambda_oe=0.0  ->  loss      = 2.566060     完全一致 ✔
lambda_oe=0.5  ->  loss      = 3.402969     差值 0.836909 = 0.5 x 1.673818 ✔
参与训练的标签                 = [0, 1, 2]     <- -1 已被掩码剔除
```

⇒ **`OutlierExposure + lambda_oe: 0.0` 严格等价于 InD 上的纯 CE，且不会崩。**
协议 E1-2 应改用这个写法。【待决 O8】

### 13.5 可选的更便宜一档：不需要任何有标注 O 的过滤

| 档 | 做法 | 它回答什么 |
|---|---|---|
| **连 O 的标注都不用** | 固定规则：能量分位数 / MSP < τ（如 0.9）/ 特征空间 kNN 距离 | JODA 的 **Youden-J 阈值拟合机制** 是否真的在挣工资 |

这一档的实用价值很高（现实中往往没有已标注的 O），但实现需额外写代码，
优先级低于 §13.2 的四格。【待决】

### 13.6 修正后的对照设计

| 编号 | 臂 | 配置 |
|---|---|---|
| **A（主）** | JODA | `OutlierExposure` + `lambda_oe: 0.5` + 过滤开 |
| **B** | 不处理 | 同上 + `apply_ood_filter: false` |
| **C** | 事后启发式过滤 | `OutlierExposure` + `lambda_oe: 0.0` + 过滤开 |
| **D** | OE 但不过滤（补的一格）| `lambda_oe: 0.5` + `apply_ood_filter: false` |

成本：4 runs（× 1 方案 × 1 个 O × 1 seed）。

---

## 14. 讨论留痕

### 2026-10-09 · 第一次讨论

**背景**：调研实验一时发现 `Resnet18T` 不收敛（另见 `notes.md`），顺势讨论了 far-OOD。

**发言 A（AI）**：提出"far-OOD 需要有难度"的三层理由（机制层 / 科学层 / 噪声送分的实证），
并建议加一个**难度预检脚本**。

**发言 B（用户）**：
> 「利用现有数据简单生成一下噪声，这个似乎没什么意义，也许只是单纯用来让链路能跑通？
> 你先不要做这部分，先回答做这件事的意义再继续，先做别的」

**发言 A（AI）回复要点**：
1. 确认用户直觉正确 —— **对主实验而言噪声确实没意义**
2. 给出机制层证据：`estimate_ood_threshold` 的守卫 + 冒烟三年的日志对照
3. 给出科学层证据：`selection_precision` 恒为 1.0 ⇒ `E1-2`/`E1-3` 消融失去信息量
4. 给出**量化证据**：冒烟中过滤"恰好滤掉 29 张噪声、零误伤"（§3.1）
5. 明确 F2 的合法用途 = 链路冒烟 + 难度锚点

**发言 B（用户）**：
> 「far-OOD 的难度检验部分你详细展开来说说」

**发言 A（AI）**：给出本文件 §1–§8 的完整设计，并新增两点此前未提出的内容：
- **核心指标应是 `O vs D`**（§4）——D 类未见，energy 同样偏高，混淆才是 OSDAL 的真难点
- **MNIST 的通道捷径隐忧**（§7）——灰度复制导致跨通道变异恒为 0，会制造与任务无关的捷径

**本轮产生的待决项**：O1–O4（§9）

### 2026-10-09 · 第二次讨论：为什么不能去掉 O

**发言 B（用户）**：
> 「为什么远OOD在实验1中有构建的必要？为什么不能就放着让JODA退化为闭集主动学习？」

**发言 A（AI）**：

这一问其实包含两个不同的问题，而**两种读法都已存在于现有设计中**（§11.1）：
- 去掉 O、保留 D → **就是 E1-3（No Filter）**
- 去掉 O 和 D → **就是实验二**

代码级结论（§11.2）：去掉 O 会**同时关掉三样东西**
1. OE 损失项自动归零（`loss_functions.py:319-339`，`if len(ood_indices) > 0` 不进入）
2. 过滤阈值恒为 `None`（`Joda_logic.py:169-177`）
3. `selection_precision` 恒为 1.0（`sample_selection.py:56`）

⇒ 那不是“简化版 JODA”，而是 **SISOMe + 类平衡 + 纯 CE** 这另一个方法。

同时承认用户直觉中**成立的部分**（§11.4、§11.5）：
- **H2/H3 不依赖 O**，所以“缩小实验一”是可行的
- O 的人为性 / 数据源风险 / 1:1 比例的任意性 / 成本 —— 都是真实代价

但指出：这些问题（§11.6）的解法是**透明化**，不是删除；而且
**“去掉 O”与“O 太简单”是同一种病**（H1 失去检验力）。

**本轮新增章节**：§11（含 §11.1–§11.7）
**本轮产生的新待决项**：**O5**（实验一的范围：全量 / 缩到发现 / 折中）

### 2026-10-09 · 第三次讨论：H1 纳入 OOD 的根本意义

**发言 B（用户）**：
> 「让我们更严格一点讨论：往根本了讲，实验假设 H1 把 OOD 纳入考量的意义究竟是什么」

**发言 A（AI）**：新增 §12，四个逐层加深的结论 + 一个设计解法：

1. **§12.1** H1 的原文表述混淆了三种强度不同的主张（H1a 近恒真 / H1b 有科学含量 / H1c 需分离出 OE 的贡献）
2. **§12.2** H1 只在 O–D 混淆的**中间带**才可证伪 ⇒ **「O 的难度」是 H1 的自变量**，不是干扰项；单个 O 只是曲线上的一个点
3. **§12.3（最根本）** O 的真正角色是**探针**而非靶子：因为 D 本身就是 OOD-like，过滤器天然会误伤 D；
   O 才能把「过滤 ↔ 发现」的张力暴露出来。**没有 O，过滤器永远不会犯错。**
4. **§12.4** 主指标用错：`selection_precision` 是机制指标；H1 讲的是省预算 ⇒ 主指标应为 `acc_target`（固定预算）
5. **§12.5** H1 最有价值的结果是**边界条件**（混淆超过 θ 后过滤转为净损失），而非“过滤有效”
6. **§12.6** 设计解法：把 O 的难度做成**可控旋钮**（模糊 σ / 下采样倍率 / O–D 混合比），
   用预检的 `AUC(O vs D)` 标定 ⇒ 难度从“作者任意选择”变成“可测量的实验轴”
7. **§12.7** 给出重写后的 **H1′**
8. **§12.8** 如果只关心 H2/H3：**正式删掉 H1** 是合法的；**退化地跑**不是

**本轮新增章节**：§12（含 §12.1–§12.8）
**本轮产生的新待决项**：**O6**（是否重写 H1 为 H1′）、**O7**（主指标是否换为 `acc_target`）

### 2026-10-09 · 第四次讨论：两个对照臂的定义

**发言 B（用户）**：
> 「「不处理」与「事后启发式过滤」，分别是什么意思？」

**发言 A（AI）**：新增 §13，四个要点：

1. **§13.1** 两个臂的定义：区分不是“过不过滤”，而是**“O 的监督信号进入的时机”**
   （事前：进训练塑造表示 / 事后：只在训练后定阈值）
2. **§13.2（重要）** 三条臂**协议里都有**（E1-0 / E1-2 / E1-3），且构成一个 2×2；
   **缺的那一格是“OE 训练但不过滤”**，它恰好能分离“OE 作为表示正则化本身有没有用”
3. **§13.3（新发现）** 协议 E1-2 的写法 `loss_func: CrossEntropy` **会崩**：
   `CrossEntropy` 走原生 `train_step`，其中 `criterion(scores, labels)` 不掩码 `-1`
   → `IndexError: Target -1 is out of bounds`【实测】
4. **§13.4** 替代写法 **`OutlierExposure` + `lambda_oe: 0.0`** 已受控实测：
   `loss = 2.566060` 与手工纯 CE **逐位相同**，且 `-1` 被正确掩码

**本轮新增章节**：§13（含 §13.1–§13.6）
**本轮产生的新待决项**：**O8**（E1-2 改用已验证的替代写法）

---

## 附：代码索引（便于复核）

| 内容 | 位置 |
|---|---|
| `energy = -logsumexp(logits)` | `JODA/src/joda_al/Selection_Methods/Coverage_Based_Methods/Joda_logic.py:1431-1432` |
| 标签映射 `ood_stats` | 同上 `:152` |
| `estimate_ood_threshold`（Youden J）| 同上 `:169-183` |
| `get_separation_metric`（`sep_metric="energy"` → `statistics[:,3]`）| 同上 `:~188-196` |
| `get_ind_candidate_mask`（`metric < τ` 保留）| 同上 `:210-217` |
| 硬编码 `layer_selection` | 同上 `:760` |
| `sig_alpha` 内置表（无 `rxrx1` 条目 → 必须显式给 `sigmoids`）| 同上 `:765-774` |
| far-OOD 构造（F1/F2）| `exp/rxrx1/common/splits.py::far_ood_spec` / `list_far_ood_images` |
| far-OOD 进池（`source=="dir"` → `(path, -1, ...)`）| `exp/rxrx1/common/rxrx1_dataset.py:252-266` |
| 划分生成 `--far-ood dir --far-root --far-n` | `exp/rxrx1/exp1_osal/scripts/make_splits.py:50-53, 66-83` |
| OSDAL 相关配置草稿 | `exp/rxrx1/exp1_osal/notes.md` §2.6 |
| far-OOD 三方案对比（F1/F2/F3）| `exp/rxrx1/exp1_osal/notes.md` §2.12 |
| **OE 损失项的作用范围**（`label < 0`，无 O 时自动归零）| `JODA/src/joda_al/models/loss_functions.py:319-339` |
| **`selection_precision` 定义**（`(I+D)/query_size`，无 O 时恒 1.0）| `JODA/src/joda_al/Selection_Methods/sample_selection.py:48-64` |
| `triplet_mode` 的两个分支（`off`→D 当 OOD；`triplet`→far-OOD）| `JODA/src/joda_al/models/loss_functions.py:329-332` |
| F2 冒烟结论（"F2 只适合冒烟"）| `exp/rxrx1/exp1_osal/notes.md` §2.22 |
