# 实验一 · AI 维护区（全量记录 / 坑点 / 可复用清单 / 口头设计）

> ⚠️ **本文件是「信息不丢失」文档（给 AI 与后续接手者），不是规范实验协议。**
>
> - 规范实验协议（背景 / 目的与假设 / 设计 / 指标）→ [`protocol.md`](protocol.md)
> - 本文件保留：全量探索事实、踩过的坑、实现方案与代码级细节、本仓库可复用清单、
>   预算估算、端到端步骤与验收断言、以及尚未落地的口头设计。
> - 共用背景见 [`../README.md`](../README.md)；实验二见 [`../exp2_domain_shift/design.md`](../exp2_domain_shift/design.md)。
>
> 下文小节编号沿用重建前的 `§2.x`，仅为与 `../README.md` 的交叉引用保持一致。



## 2.1 要回答的问题

1. JODA 的 **联合过滤 + 发现** 在「类别数 1139、且 near-OOD 与 InD 同模态」的显微图像上是否仍成立？
2. 在 **远 OOD 从自然的自然图像换成显微图像时**，过滤精度与发现速度如何变化？
3. RxRx1 池远小于 CIFAR 时，JODA 的 warmup / $t_e$ / 类平衡项是否仍稳健？或该如何优化？

## 2.2 协议设计


| 项目            | 设计                                                                                                            | 理由                                                                                                                                 |
| --------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 池 U            | `train`(site1) 40,612 张（全部 cell_type）                                                                      | 每类 33 张，是目前唯一规模够用的池                                                                                                   |
| InD 类 I        | 方案 A：id 0–682（683 类）；**方案 B（主）**：31 控制类 + **665** treatment = **696** 类（= round(1108×60%)） | A 与论文可直接对比；B 更符合生物学（控制类天然是先验已知的参照，EMPTY 不该被当作「待发现的新类」）。**比例选择的完整讨论见 §2.2.1** |
| 待发现类 D      | 其余类（自动）                                                                                                  | near-OOD，与 I 同模态 —— 与论文设定完全对应                                                                                        |
| 远 OOD O        | 见 §2.3 菜单                                                                                                   | far-OOD                                                                                                                              |
| 初始 labeled 池 | **5 张/InD 类**（方案 A：3,415；方案 B：**3,480**）                                                             | 论文 2000/60 类 ≈ 33/类，但 RxRx1 只有 33/类，故取 5/类，留出迭代空间（见 §2.2.1）                                                 |
| query q         | **1000 / 轮**（≈1.5 张/InD 类/轮）                                                                             | 池仅 4 万，论文的 2500 占比过大                                                                                                      |
| cycles          | **9**（cycle 0 初始 + 8 次查询）                                                                                | 最终 labeled ≈ 11.4k ≈ 池的 28%                                                                                                    |
| $t_e$           | **5**（消融 3 / 5 / 10）                                                                                        | 🔴 必须远小于论文的 50：D 类池内只有 ~33 张                                                                                          |
| 训练            | `strategy: retrain`（每轮从零重训）；ResNet18/`Resnet18T` @256；Adam 1e-3；实例标准化                           | 论文 200 epoch/轮；预算允许时对齐 200，否则 50–100                                                                                  |
| 评测            | val(4 OOD 实验) 选模型；**test(14 OOD 实验)** 报主指标；另报 **id_test** 分离「发现」与「域偏移」               | 论文是同分布 test；RxRx1 test 是留出实验，同时报 id_test 可拆分两种难度                                                              |

## 2.2.1 InD 比例为什么是 60%？—— 一个需要明确拍板的选择

**先回答字面问题**：方案 B 里的 `664`（正确四舍五入应为 **665**）来自
`1108 个 treatment × 60%`，而 60% 是**论文的默认 InD 比例**（论文附录 A：
"we initially designated **60% of the dataset classes as InD** data, while the remaining
classes were considered discoverable"）。**因为用的是 60% 而不是 50%，所以它超过了半数**；
再加上 31 个控制类固定进 InD，最终 InD = **696 类 = 全部 1139 类的 61.1%**。

池的精确构成（`train(site1)` 实测）：


| 成分                    | 类数  | 池内样本 | 每类                   |
| ----------------------- | ----- | -------- | ---------------------- |
| 31 控制类（固定进 InD） | 31    | 4,097    | 128–153（均值 132.2） |
| treatment（待按比例切） | 1,108 | 36,515   | 29–33（均值 33.0）    |
| 合计                    | 1,139 | 40,612   | —                     |

**不同 InD 比例下的规模（方案 B）**


| treatment InD 比例 | InD treatment | InD 类数 C | D 类数 K | InD 池     | D 池       | InD 类别占比 | 指标缩放$C/(C+K)$ |
| ------------------ | ------------- | ---------- | -------- | ---------- | ---------- | ------------ | ----------------- |
| 40%                | 443           | 474        | 665      | 18,697     | 21,915     | 41.6%        | 0.416             |
| **50%**            | 554           | **585**    | 554      | 22,359     | 18,253     | 51.4%        | 0.514             |
| **60%（论文）**    | **665**       | **696**    | **443**  | **26,018** | **14,594** | **61.1%**    | **0.611**         |
| 70%                | 776           | 807        | 332      | 29,678     | 10,934     | 70.9%        | 0.709             |
| 80%                | 886           | 917        | 222      | 33,304     | 7,308      | 80.5%        | 0.805             |

**一个关键观察：这个比例并不决定「D 类能否被发现」**

因为 treatment 类每类样本几乎恒定（~33），D 池大小 $\propto K$，所以在均匀选择下
**每个 D 类被抽到的期望样本数恒为**
$(q\times\text{cycles})\times 33/\text{len(pool)} = 8000\times 33/40{,}612 \approx 6.5$，**与比例无关**。
也就是说：只要 $t_e \le 5$，**任何比例下所有 D 类在理论上都可被提升**。

所以比例真正控制的是这四件事：

1. **InD 训练集规模**（→ 模型强度）：60% → 26,018 张；50% → 22,359 张；
2. **发现任务的规模与曲线分辨率**：D 类数 665（40%）→ 222（80%）；
3. **论文指标的缩放因子** $C/(C+K)$：注意 `avg_acc = C/(C+K) × bal_acc(InD)`，
   cycle 0 就带上了 0.611（60%）的系统性缩放。**若两条曲线用了不同比例，曲线不可直接比较**；
4. **选择器的难度**：D 在池中的占比（54% → 18%）越低，越容易被 InD 淹没。

**建议**

- **主设定：60%** —— 与论文可比，且 §2.5 的 40/60/80 消融正好对齐论文 Fig. 7；
- **并列主设定：50%** —— 理由：RxRx1 每类只有 33 张，60% 时 InD 初期是 696 类 × 5 张 = 3,480 张，
  非常吃紧；50% 把 D 提到 554 类，发现曲线更有区分度，且 $C/(C+K)=0.514$ 更接近「均衡 OSDAL」。
  论文没有 50% 这一点，属于针对 RxRx1 的**有意偏离**，必须在结果里单独标注；
- **消融**：40% / 50% / 60% / 80%（严格对齐论文时用 40/60/80）。

**待定子决策（需拍板）**


| #      | 子决策                 | 选项                                                                   | 建议                                                                         |
| ------ | ---------------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| **B1** | 主比例                 | 60% / 50% / 两者并列                                                   | **两者并列**；50% 作为 RxRx1 主设定并注明是对论文的偏离                      |
| **B2** | treatment 类的挑选方式 | ① 按`sirna_id` 连续（论文惯例）② 固定 seed 随机                      | **① 连续**（可比）；② 作为稳健性检查                                       |
| **B3** | 控制类是否降采样       | ① 全量（4,097，4× 过采样）② 截到 ~33/类（1,023，与 treatment 对齐） | **① 全量**（保留数据集自身的不平衡，让 Eq.(4) 有真实用武之地）；② 作为消融 |
| **B4** | 类别划分的落地形式     | 运行时现算 / 存成 json                                                 | **存 json**（`exp1_osal/configs/splits/*.json`），保证可复现且与 loader 解耦 |

> 附带一个解释性提醒：由于 `avg_acc` 带 $C/(C+K)$ 缩放，**cycle 0 的 `avg_acc` 上限**
> 就是 $C/(C+K)$（InD 全对、D 全 0）。看曲线时请同时看 `test_acc`（= InD 上的准确率，
> 已由代码单独输出），否则容易把「缩放因子的变化」误读成「模型变好/变差」。

## 2.3 远 OOD 菜单（**关键设计决策**）


| 编号                          | 来源                                                | 下载   | 难度                       | 用途                      |
| ----------------------------- | --------------------------------------------------- | ------ | -------------------------- | ------------------------- |
| O-noise                       | `randn`（`far_dataset: random`）                    | 不需要 | 极容易                     | 冒烟 / sanity，确保链路通 |
| O-mnist                       | MNIST（`far_dataset: mnist`，TorchVision 自动下载） | 小     | 容易                       | 论文 Fig.3 的中档对照     |
| O-places                      | Places365 / ImageNetC-800                           | 大     | 中（自然图像，视觉差异大） | 与论文直接对照            |
| **O-foreign-micro**（建议补） | 其他细胞系/其他显微成像模态的图（视作任务无关）     | 需自备 | **难**（同为显微图像）     | 真正能区分方法的 far-OOD  |

> ⚠️ **重要**：荧光显微图 vs 自然图像（MNIST/Places365）在像素统计上差异极大，
> 过滤会过于容易 —— 论文自己在 TinyImageNet+Places365 也承认接近 OSDAL 的「边界」。
> 若只用 MNIST/Places365，很可能**所有方法的 selection precision 都 ≈1.0，无法区分**。
> 因此建议：**主实验用 O-noise + O-mnist 跑通并给出论文可比点，同时追加 O-foreign-micro 作为难点**。

> ⚠️ **归一化必须一致**：代码里 far-OOD 走 `get_default_preprocessor(base_dataset)` 的**固定 mean/std**，
> 而 RxRx1 主分支必须用 **逐图实例标准化**（见探索结论）。若两者不一致，
> energy 分数会因预处理差异而「假性可分」，过滤指标失去意义。
> **必须让 far-OOD 也走同一套实例标准化**（需在 `default_preprocessing_dict` 增加 `rxrx1` 条目或
> 为 RxRx1 增加专用 OOD 分支）。

## 2.4 指标


| 指标                     | 定义                                     | 论文对应           |
| ------------------------ | ---------------------------------------- | ------------------ |
| `acc_target` ⭐          | 目标类 C+K 上的准确率（未发现类按 0 计） | 论文主指标；(a)    |
| `selection_precision` ⭐ | (I+D)/(I+D+O)，按每个 query 批次统计     | 论文 (b)           |
| `selection_recall`       | 已标注 InD / 池内 InD                    | 代码额外提供       |
| `n_discovered` ⭐        | 被提升的 D 类数（`len(ind_classes)-C`）  | 论文 (c)           |
| `acc_idtest`             | 同分布 id_test 上（分离域偏移）          | 论文无，RxRx1 特有 |
| `acc_worst_celltype`     | cell_type 最差组                         | WILDS 标准         |

## 2.5 对照与消融


| 编号     | 对照                                           | 目的                                  |
| -------- | ---------------------------------------------- | ------------------------------------- |
| **E1-0** | JODA（主）                                     | —                                    |
| E1-1     | Joda**No OE**（`loss_func: CrossEntropy`）     | 验证 OE 损失的作用（论文 Fig.5 对应） |
| E1-2     | Joda**No Filter**（`apply_ood_filter: false`） | 验证过滤的作用                        |
| E1-3     | Joda**No balancing**（`acl_balancing: false`） | 验证 Eq.(4)                           |
| E1-4     | `lambda_oe` 0.25 / 1.0                         | 论文 Fig.5 超参鲁棒性                 |
| E1-5     | 初始类比例 40/60/80%                           | 论文 Fig.7 对应                       |
| E1-6     | O = noise / mnist / places / foreign-micro     | 论文 Fig.3 对应 + RxRx1 特有难点      |
| E1-7     | Random / Ent / LLoss / Badge / LfOSA           | 论文 Fig.3 的对照方法                 |

> 原仓库已自带消融配置：`JODA/config_standalone/ablation_no_oe*.json`、`ablation_no_filter*.json`、
> `ablation_lambda*.json`（来自另一方的修改），可直接改造。

## 2.6 配置草稿（方案 B + O-mnist）

```yaml
experiment_config:
  method_type: Joda
  query_scenario: Pool
  data_scenario: osal-extending
  dataset: rxrx1
  dataset_path: ./data/wilds
  static_configuration: ta
  ind_classes: [0, 1, ..., 694]  # ★ 必须是重编号后的 list(range(C))；真实 sirna_id 放 data_config
  near_classes: []               # 留空：apply_open_set_modifications 自动填 [C .. C+K-1]
  far_classes: [-1]              # ★ 远 OOD 的标签（AlteredDataset 需要它才会映射到 -1）
  far_dataset: "None"            # ★ 远 OOD 由 loader 内部构造，不走 stock OOD 分支（见 §2.12）
  expanding_th: 5                # ★ 不是论文的 50（池内每类只有 ~33 张）
  opensetmode: All
  cycles: 9
  query_size: 1000
  over_selection: 2.0
  is_percent: false
  task: classification
  engine: pytorch
  seed: 0
  data_config:
    image_root: ./data/wilds/rxrx1_v1.0     # 含 metadata.csv 与 images/
    pool_split: train_site1                  # WILDS: dataset==train & site==1
    ind_original_class_ids: [ ... ]          # 真实 sirna_id：31 控制类(1108-1138) + treatment 0..664
    discovery_original_class_ids: [ ... ]    # 真实 sirna_id：treatment 665..1107
    initial_labeled_per_class: 5
    image_size: 256
    far_data_config:                         # 可选：外部远 OOD 图像目录
      image_root: ./data/wilds/ood/<name>
      max_samples_per_class: 200
training_config:
  loss_func: OutlierExposure
  lambda_oe: 0.5
  triplet_mode: triplet     # ★ 必须：让 OE 用 label<0 的远 OOD（off 会用 >=num_classes 的近 OOD，方向相反）
  model: Resnet18T          # 256×256 必须用 stride-2 stem 版本
  pretrained: true
  num_epochs: 100           # 预算充足时对齐论文的 200
  batch_size: 64
  optimizer: Adam
  lr: 0.001
  wdcay: 0.00001
  num_workers: 8
  coverage_al: incremental
  surprise_strategy: surprise
  gain_mode: energy
  seperator: metric
  sep_metric: energy
  apply_ood_filter: true
  acl_balancing: true
  sigmoids: { "AdaptiveAvgPool2d-1": 100, "Sequential-3": 1000, "Sequential-2": 0.001, "Sequential-1": 0.001 }
```

## 2.7 实现路径总览：**实验一 ≈ 把 `plankton_dataloader.py` 的范式套到 RxRx1 上**

> 🎯 关键发现：合并进来的 fork-B 代码 `data_loaders/classification/plankton_dataloader.py`
> **已经实现了一个完整的、不依赖论文式「连续类 id」约定的 OSDAL 池构造**：
> 它按显式原始类 id 建池、自己把 far-OOD 追加到池尾并打标 `-1`、
> 返回的 `ind_classes` 恰好是 `list(range(C))`，从而让后续的
> `apply_open_set_modifications` / `AlteredDataset` 只需做一次「恒等重映射」。
> **RxRx1 要做的核心工作，就是把它的「读 `splits.json` + 拼图片路径」换成
> 「读 `metadata.csv` + 拼 `images/<exp>/Plate<plate>/<well>_s<site>.png`」。**


| 环节                                                   | 复用？      | 复用对象                                                |
| ------------------------------------------------------ | ----------- | ------------------------------------------------------- |
| 池构造（初始 InD / 未标注 I+D / far-OOD 混入并打`-1`） | ✅ 范式复用 | `plankton_dataloader.load_plankton_pool`                |
| InD/D/O 标签重映射 + val/test 过滤 + near 类推导       | ✅ 完全复用 | `apply_open_set_modifications` + `AlteredDataset`       |
| 新类提升（$t_e$）                                      | ✅ 完全复用 | `OpenDataSetHandler.update_data_pool()`                 |
| OOD 过滤（energy+ROC+Youden）+ SISOMe 选择 + 类平衡    | ✅ 完全复用 | `JodaQuery` / `JodaLogic`                               |
| OE 训练损失                                            | ✅ 完全复用 | `OutlierExposure`（`loss_functions.py:305`）            |
| 指标（extending acc / selection precision / recall）   | ✅ 完全复用 | `ClassificationHandler` + `sample_selection.filter_osr` |
| 消融配置模板                                           | ✅ 复用     | `config_standalone/ablation_*.json`                     |
| 元数据解析 + 图像路径 + 划分                           | ❌ 新写     | `rxrx1_data_loader.py`                                  |
| 变换（实例标准化 / 90° 旋转）                         | ❌ 新增     | 两个`trans_map` + 2 个自定义 transform 类               |
| 注册                                                   | ❌ 3 处小改 | factory / train&eval trans_map /`ALL_DATASETS`          |

---

## 2.8 可复用代码清单（已逐处核对）


| #  | 文件 / 符号                                                              | 作用                                                                            | 复用方式                                                      |
| -- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| 1  | `plankton_dataloader.py::PlanktonImageListDataset`                       | 真实图片 list 数据集：`samples/targets/transform`、`get_class_counts()`         | 抄结构 →`RxRx1ImageListDataset`                              |
| 2  | `plankton_dataloader.py::load_plankton_pool`                             | 显式类 id 建池、far-OOD 追加、`dataset_config` 组装、7 元组返回                 | 抄结构 →`load_rxrx1`                                         |
| 3  | `ood_detection_datasets.py::AlteredDataset`                              | InD→`0..C-1`、D→`C..C+K-1`、O→`-1`；`set_map()` 支持提升后重映射             | **直接复用，零改动**                                          |
| 4  | `load_classification_dataset.py::apply_open_set_modifications`           | 过滤 val/test 到 InD、推导`near_classes`、设 `all_classes`、包 `AlteredDataset` | **直接复用**（前提：loader 已重编号且 `far_dataset: "None"`） |
| 5  | `data_handler.py::OpenDataSetHandler.update_data_pool`                   | 用`expanding_th` 提升新类、更新 map/`num_classes`、重建 val/test                | **直接复用**                                                  |
| 6  | `Joda_logic.py` / `active_coverage_learning.py::JodaQuery`               | 过滤阈值 + SISOMe + Eq.(4)                                                      | **直接复用**（`data_scenario: osal-extending` 即触发）        |
| 7  | `loss_functions.py::OutlierExposure`                                     | OE 损失                                                                         | **直接复用**（需 `triplet_mode: triplet`）                    |
| 8  | `ClassificationHandler`（`avg_acc` 分支）/ `sample_selection.filter_osr` | 论文三指标的现成实现                                                            | **直接复用**                                                  |
| 9  | `config_standalone/ablation_*.json`                                      | No-OE / No-Filter / λ 消融                                                     | 改字段即可                                                    |
| 10 | `scripts/download_rxrx1.py` + 软链接                                     | 数据就位                                                                        | ✅ 已完成                                                     |

**结论：实验一 ~80% 的机制是现成的，真正要写的只有「RxRx1 元数据 → 样本列表」这一段。**

---

## 2.9 需要新写的代码规格：`rxrx1_data_loader.py`

文件：`JODA/src/joda_al/data_loaders/classification/rxrx1_data_loader.py`

#### 2.9.1 图像路径模板（已实测 400/400 命中）

```
{image_root}/images/{experiment}/Plate{plate}/{well}_s{site}.png
# 例：data/wilds/rxrx1_v1.0/images/HUVEC-01/Plate1/M23_s2.png
```

#### 2.9.2 划分规则（`metadata.csv`，125,510 行）


| 角色      | 过滤条件                           | 样本数 |
| --------- | ---------------------------------- | ------ |
| `pool`    | `dataset=="train" & site==1`       | 40,612 |
| `id_test` | `dataset=="train" & site==2`       | 40,612 |
| `val`     | `dataset=="val"`（4 个留出实验）   | 9,854  |
| `test`    | `dataset=="test"`（14 个留出实验） | 34,432 |

> ⚠️ `metadata.csv` 的 `dataset` 列**只有 train/val/test**，没有 `id_test`；
> 必须按 `dataset==train & site==2` 现拆（Random 基线方案 §2.6-坑 6）。

#### 2.9.3 类结构与契约

```python
class RxRx1ImageListDataset(Dataset):
    """把 (path, target) 列表包成 JODA 要求的接口。"""
    def __init__(self, samples):                 # samples: Sequence[Tuple[str, int]]
        self.samples = [(str(p), int(t)) for p, t in samples]
        self.targets = [t for _, t in self.samples]   # ★ JODA 多处按 list 索引
        self.transform = None                        # ★ 不做变换，交给 JODA 的变换链

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, target = self.samples[i]
        with Image.open(path) as im:
            im = im.convert("RGB")      # ★ 返回 PIL，不是 tensor
        if self.transform is not None:
            im = self.transform(im)
        return im, target

    def get_class_counts(self, indices):         # ★ 契约要求
        v, c = np.unique(np.asarray(self.targets)[indices], return_counts=True)
        return dict(zip(v.tolist(), c.tolist()))
```

#### 2.9.4 `load_rxrx1(dataset, config, order=1)` 逻辑骨架

```python
def load_rxrx1(dataset, config, order=1):
    data_config = config.get("data_config", {})
    root        = Path(data_config.get("image_root", dataset["path"]))
    meta        = _read_metadata(root)                       # 读一次并缓存
    ind_ids     = [int(v) for v in data_config["ind_original_class_ids"]]
    disc_ids    = [int(v) for v in data_config["discovery_original_class_ids"]]
    initial_pc  = int(data_config["initial_labeled_per_class"])

    # 1) 原始 id -> 重编号：InD=0..C-1, D=C..C+K-1
    target_ids = ind_ids + disc_ids
    target_map = {orig: new for new, orig in enumerate(target_ids)}
    # ★ apply_open_set_modifications 依赖这个恒等前提
    assert list(config["ind_classes"]) == list(range(len(ind_ids)))

    # 2) 池：初始标注(每个 InD 类前 initial_pc 张) + 其余目标 + far-OOD(-1)
    pool_df  = _split_frame(meta, "train_site1")
    init_samples, rest_samples = [], []
    for orig in ind_ids:
        paths = _class_paths(root, pool_df, orig)            # 稳定排序后切片
        init_samples += [(p, target_map[orig]) for p in paths[:initial_pc]]
        rest_samples += [(p, target_map[orig]) for p in paths[initial_pc:]]
    for orig in disc_ids:
        rest_samples += [(p, target_map[orig]) for p in _class_paths(root, pool_df, orig)]
    far_samples = _build_far_ood(root, data_config, meta)     # [(path|-1)] 见 §2.12

    training_pool = RxRx1ImageListDataset(init_samples + rest_samples + far_samples)
    label_idx     = list(range(len(init_samples)))
    unlabeled_idx = list(range(len(init_samples), len(init_samples) + len(rest_samples) + len(far_samples)))

    # 3) val/test：只含目标类（InD+D），供 apply_open_set_modifications 再过滤到 InD
    validation_set = RxRx1ImageListDataset(_target_samples(root, meta, "val",  target_ids, target_map))
    test_set       = RxRx1ImageListDataset(_target_samples(root, meta, "test", target_ids, target_map))

    feature_sizes = set_feature_size([64, 32, 16, 8], [64, 32, 16, 8], [64, 32, 16, 8])
    dataset_config = {
        "num_classes": len(target_ids),        # = C+K；随后被改成 C
        "all_classes": len(target_ids),        # ★ osal-extending 的 extending acc 分母
        "feature_sizes": feature_sizes,
        "encoding_dimension": 512,
        "sample_size": (256, 256),
        "ind_original_class_ids": ind_ids,
        "discovery_original_class_ids": disc_ids,
        "far_original_class_ids": far_ids,
        "class_names": [...],
    }
    return (training_pool, label_idx, [unlabeled_idx],
            validation_set, test_set, dataset_config, DatasetScenarioConverter())
```

**边界校验（必须显式报错，不要静默）**


| 校验                                      | 原因                                                     |
| ----------------------------------------- | -------------------------------------------------------- |
| `ind_ids ∩ disc_ids == ∅`               | 角色冲突                                                 |
| 每个 InD 类在池内样本数`>= initial_pc`    | 避免`initial_labeled_per_class` 抽不满                   |
| 每个 D 类在池内样本数`> 0`                | 避免空类                                                 |
| `set(target_ids) ⊆ metadata.sirna_id`    | 防拼错 id                                                |
| 图片文件存在性抽样/全量检查               | 防路径模板错                                             |
| `config["ind_classes"] == list(range(C))` | `apply_open_set_modifications` 的隐含前提                |
| 池内类不均匀度                            | 已知：treatment 31–33，control 131–153，记录到日志即可 |

---

## 2.10 三处注册点（照 plankton 抄）

以现有 `SYKE-*` 为例（`load_classification_dataset.py`）：

```python
# ① 顶部 import（现有第 18 行附近）
from joda_al.data_loaders.classification.rxrx1_data_loader import load_rxrx1

# ② dataset_factory（现有第 120-121 行附近）
dataset_factory = {
    ...
    "SYKE-ZooScan": load_plankton_pool,
    "SYKE-IFCB": load_plankton_pool,
    "rxrx1": load_rxrx1,          # ★ 新增；匹配 dataset_comb_name.startswith(key)
    "GTAVS": load_gtavs,
    ...
}

# ③ get_training_transformations_classification / get_eval_transformations_classification 的 trans_map
#    注意：查找键是 f'{dataset_config["name"]}-{dataset_config["dataset_scenario"]}'
#    _lookup_dataset_transform 用「最长前缀」匹配，所以用 "rxrx1-ta" 可同时覆盖 "rxrx1-ta-ta"
trans_map = { ..., "rxrx1-ta": rxrx1_train_transform }      # train
trans_map = { ..., "rxrx1-ta": rxrx1_eval_transform }       # eval
```

```python
# ④ dataset_registry.py
ALL_DATASETS = [ ..., "rxrx1", "rxrx1-ta", "rxrx1-test" ] + ...
```

> `config.experiment_config["dataset"]` 建议用 `rxrx1-ta`：
> 于是 `dataset["name"]="rxrx1-ta"`、`dataset_scenario="ta"` →
> `dataset_comb_name="rxrx1-ta-ta"`（factory 前缀命中 `rxrx1`）、
> 变换键 `"rxrx1-ta-ta"`（trans_map 前缀命中 `rxrx1-ta`）。与 SYKE 完全一致。

---

## 2.11 变换设计（代码级，**有一个坑必须避开**）

#### 2.11.1 变换施加位置（已核实）


| 位置                   | 代码                                                                                                                     | 施加的变换                      |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------- |
| **池**（含 far-OOD） | `get_train_loader` → `TransformSubset(pool, idx, **get_training_transformations(...))`                                  | `transform`（单参，作用于 img） |
| **池 + val + test**    | `load_classification_dataset` 里的白名单分支 → `TransformDataset(..., **get_eval_transformations_classification(name))` | `transform`（单参）             |
| **val / test**         | `get_val_loader` / `get_test_loader`                                                                                     | **不再施加任何变换**            |

#### 2.11.2 ⚠️ 坑：非白名单数据集的池会被套两次变换

`load_classification_dataset` 中：

```python
if dataset["name"] not in ["cifar10", ..., "cifar100", "svhn"]:
    training_pool = TransformDataset(training_pool, **get_eval_transformations_classification(dataset["name"]))
    validation_set = TransformDataset(validation_set, **get_eval_transformations_classification(dataset["name"]))
    test_set      = TransformDataset(test_set,      **get_eval_transformations_classification(dataset["name"]))
```

即**非白名单数据集的 pool 会先被套「eval 变换」，再在 `get_train_loader` 里套「train 变换」**。
`plankton` 就是靠「train 变换里不放 `ToTensor`」来绕过这个坑的。

两种可行方案：

**方案 T1（零改动，靠算子可交换性）**

- eval 变换（作用于 pool+val+test）：`Compose([ToTensor(), InstanceStandardize()])`
- train 变换（再叠加于 pool）：`Compose([RandomRotate90_tensor(), RandomHorizontalFlip()])`
- ✅ 成立的理由：**90° 旋转与水平翻转都是像素置换**，与「逐图 per-channel 均值/方差标准化」可交换，
  先标准化再旋转 ≡ 先旋转再标准化。所以顺序虽然反了，结果是对的。
- ⚠️ 限制：**train 变换必须是 tensor-safe 且不含 `ToTensor`/`Normalize`**；
  一旦以后想加 `RandomResizedCrop`/`ColorJitter` 这类非置换算子，这个方案就不成立。

**方案 T2（推荐，改 ~6 行，语义干净）**

在 `load_classification_dataset` 里给 rxrx1 单独分支：

```python
if str(dataset["name"]).startswith("rxrx1"):
    # pool 保持原始 PIL：由 get_train_loader 施加训练增强
    validation_set = TransformDataset(validation_set, **get_eval_transformations_classification(dataset["name"]))
    test_set       = TransformDataset(test_set,       **get_eval_transformations_classification(dataset["name"]))
elif dataset["name"] not in ["cifar10", ..., "svhn"]:
    ... 原逻辑 ...
```

于是：

```python
class Rotate90:                      # 作用于 PIL，k ∈ {0,1,2,3} 均匀采样
    def __call__(self, image):
        return image.rotate(90 * random.randint(0, 3), expand=False)

class InstanceStandardize:           # 作用于 CHW tensor
    def __call__(self, x):
        return (x - x.mean(dim=(1, 2), keepdim=True)) / x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)

rxrx1_train_transform = T.Compose([
    Rotate90(), T.RandomHorizontalFlip(), T.ToTensor(), InstanceStandardize(),
])   # 作用于 PIL
rxrx1_eval_transform = T.Compose([
    T.ToTensor(), InstanceStandardize(),
])                                              # 作用于 PIL
```

> ✅ `InstanceStandardize` 是**唯一正确的归一化**（见 §1 / Random 基线方案 §2.4）：
> 图像全局均值仅 ~0.02–0.06，用 ImageNet 归一化会得到几乎全负的输入。

---

## 2.12 far-OOD 实现方案（3 选 1）

> 📌 **本节后续的深化与决策已移到 [`远OOD讨论记录.md`](远OOD讨论记录.md)**：
> 那里定义了「O 的难度」的可计算判据（四层预检 L1–L4）、为什么核心指标是
> `O vs D`、以及 MNIST 的“通道捷径”隐忧。**新的 far-OOD 讨论请写进那份文件**，
> 本节的 F1/F2/F3 三方案对比保留作为背景。


| 方案                                         | 做法                                                                                                          | 归一化一致性                                                                                          | 需要下载                                         | 评价                                                             |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------- |
| **F1 推荐**：loader 内构造（读外部图片目录） | `data_config.far_data_config.image_root` 指向一个 `ImageFolder` 式目录，loader 把它作为 `(path, -1)` 追加进池 | ✅ 与 InD 共用同一变换链                                                                              | 自备（MNIST→PNG、Places365 子集、或显微域外集） | 与 plankton 完全同构；**唯一能保证实例标准化一致的方式**         |
| F2：loader 内构造 random noise               | 在 loader 里用`torch.randn` 生成，或复用 `NoiseDataset`，写成池内 `-1` 样本                                   | ✅（但无意义，噪声无需标准化）                                                                        | 不需要                                           | **冒烟首选**：零依赖、秒级、可先跑通全链路                       |
| F3：走 stock 分支                            | `far_dataset: mnist / places365F / random`                                                                    | ❌ 走`get_default_preprocessor()` 的**固定 mean/std**，与 RxRx1 的实例标准化不一致 → energy 假性可分 | MNIST 小、Places365 大                           | 仅作交叉验证；需先给`default_preprocessing_dict` 加 `rxrx1` 条目 |

**建议执行顺序**：`F2`（冒烟）→ `F1`（主实验，MNIST-as-PNG + 显微域外集）→ `F3`（可选，与论文数值对拍）。

> 📌 顺带解决了一个此前的顾虑：由于 far-OOD 直接进 `training_pool`，
> `AlteredDataset` 把它标成 `-1`，`JodaLogic.estimate_ood_threshold()` 用 `ood_stats==2` 拿到它 ——
> **过滤链路无需任何改动即可工作**；且当初始 labeled 池还没有 far-OOD 时，
> B 版加的守卫 `if torch.unique(ood_stats).numel() < 2: optimal_threshold=None`
> 会自动跳过过滤，正好对应论文「第 0 轮不过滤」。

---

## 2.13 端到端跑通步骤（含验收检查点）


| 阶段 | 动作                                                                                                                  | 验收信号                                                                                                                                                             |
| ---- | --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0   | 写`rxrx1_data_loader.py`（F2 far-OOD = random）                                                                       | `python -c "import joda_al..."` 可导入                                                                                                                               |
| P0   | 注册 factory / trans_map /`ALL_DATASETS`                                                                              | `ALL_DATASETS` 含 rxrx1；`check_existence("Joda")` 仍 True                                                                                                           |
| P0   | 写`run_configs/rxrx1_osal_smoke.yml`：`cycles: 2`、`query_size: 200`、`num_epochs: 1`、`initial_labeled_per_class: 2` | —                                                                                                                                                                   |
| P1   | 跑 smoke                                                                                                              | 日志出现`Dataset: rxrx1-ta` / `Method type:Joda` / `New classes: [...]` / `Joda candidates after OOD filtering: X/Y`；`stats_file.csv` 有 `test_acc`、`test_avg_acc` |
| P1   | **变换断言**（最容易错的地方）                                                                                        | 取一个 batch 打印`x.mean()`/`x.std()`：应 ≈ 0 / ≈ 1（                                                                                                              |
| P1   | **映射断言**                                                                                                          | 打印`train_pool.targets` 的直方图：应出现 `0..C-1`（InD）、`C..C+K-1`（D）、`-1`（far）三类                                                                          |
| P1   | 池完整性                                                                                                              | `len(train_pool) == 40612 + len(far_samples)`；`len(label_idx) == C*initial_pc`                                                                                      |
| P2   | 单 cycle 指标 sanity                                                                                                  | `test_acc` 显著高于 `1/C`；`test_avg_acc ≈ (C/(C+K))·bal_acc`                                                                                                      |
| P2   | 类提升 sanity                                                                                                         | 第 2 轮起`New classes` 非空（若 `expanding_th` 太大则为空 → 调小）                                                                                                  |
| P3   | 跑完 9 cycle × 1 seed                                                                                                | 曲线：`test_avg_acc` 单调上升；`Selection/Precision` 稳定                                                                                                            |
| P4   | 补 seed 1/2 + 消融                                                                                                    | —                                                                                                                                                                   |

**冒烟配置要点**：远 OOD 用 F2(random)、`initial_labeled_per_class: 2`、`query_size: 200`、
`expanding_th: 2`、`num_epochs: 1`，全程 CPU 也能在几分钟内结束。

---

## 2.14 预算估算（H100，单 seed，9 cycle，q=1000，696 InD 类）


| 项           | 计算                                                                               | 用时                                                     |
| ------------ | ---------------------------------------------------------------------------------- | -------------------------------------------------------- |
| 初始 labeled | 696 × 5 = 3,480                                                                   | —                                                       |
| 每轮训练     | labeled 从 3.5k → 11.5k，bs64 → 55→180 iter/epoch；日志报 r18@256 ≈ 18 ms/iter | 100 epoch/轮 × 9 轮 ≈**27 min**                        |
| 每轮评估     | val(InD 子集) + test(34,432) + id_test(40,612)                                     | 取决于 I/O（见下）                                       |
| **I/O**      | 单进程 PNG 解码 22 img/s；8 workers ≈ 176 img/s；memmap ≈ 10k img/s              | 一次 test 全量评估：22→26 min，8w→3.3 min，memmap→3 s |
| 合计/seed    | memmap +`num_workers=8`                                                            | **≈ 40–60 min**                                        |
| 合计/seed    | 直读 PNG +`num_workers=8`                                                          | **≈ 2–3 h**                                            |

**结论**：先做 memmap 缓存（125,510×256×256×3 = 24.7 GB，一次写入），
否则 I/O 会成为主要成本。

---

## 2.15 风险与对策（实验一）


| 风险                                        | 可能性 | 影响                                          | 对策                                                  |
| ------------------------------------------- | ------ | --------------------------------------------- | ----------------------------------------------------- |
| 用了 ImageNet 归一化而非实例标准化          | 中     | 准确率崩塌，误判「方法无效」                  | §2.13 的 batch mean/std 断言                         |
| 非白名单导致池被套两次变换                  | 高     | 若 train 变换含`ToTensor` 会直接报错          | 采用 T1（不含 ToTensor）或 T2（单独分支）             |
| far-OOD 与 InD 归一化不一致                 | 中     | energy 假性可分、precision 虚高               | 用 F1/F2 让 O 走同一变换链                            |
| `triplet_mode: off` 导致 OE 作用在近 OOD 上 | 中     | 与论文方向相反，D 被压成低 energy → 发现失败 | 配置强制`triplet_mode: triplet`                       |
| `ind_classes` 未重编号                      | 中     | plankton loader 直接`ValueError`              | 真实 id 放`data_config`，`ind_classes=list(range(C))` |
| `expanding_th` 过大                         | 中     | 「发现类数」恒为 0                            | 5（消融 3/10）；看`New classes` 日志                  |
| 1139 类 head + 256×256 显存                | 低     | OOM                                           | 用`Resnet18T`（stride-2 stem + maxpool）              |
| 单 seed 结论                                | 中     | 方差被误读                                    | ≥3 seeds + 阴影带                                    |
| val(4 实验) 与 test(14 实验) 分布差异       | 中     | 早停选的模型非 test 最优                      | 同时记 test 曲线；试`early_stopping: none` 消融       |

---
## 2.16 与论文基准的「小样本」对比（预算口径对齐）

### 2.16.1 澄清口径：102 是「全量」的数字，可用池只有 ~33

| 口径 | 样本 | 每类（全体）min/中位/均值/max | 每类（treatment） |
|---|---|---|---|
| 全量（所有 split） | 125,510 | 94 / **102** / 110.2 / 492 | 94–102（均值 101.8） |
| train（两 site） | 81,224 | 58 / 66 / 71.3 / 306 | 58–66（均值 65.9） |
| **train site1 = AL 池** | 40,612 | 29 / **33** / 35.7 / 153 | **29–33（均值 33.0）** |
| train site2 = id_test | 40,612 | 29 / 33 / 35.7 / 153 | 29–33 |
| val | 9,854 | 6 / 8 / 8.7 / 32 | 6–8（均值 8.0） |
| test | 34,432 | 24 / 28 / 30.2 / 154 | 24–28（均值 27.9） |
| （控制类） | — | 31 类，全量 408/492 | 池内 4,097 张，128–153/类（均值 132.2） |

> ⚠️ **常见误读**：`102` 是全量数据集的中位数。实验一真正能用的池（`train` site1）
> 里 treatment 类**只有 ~33 张/类**，是全量的 1/3。

### 2.16.2 与论文基准对比

| 数据集/口径 | 池样本 | 类数 | 每类均值 | 相对 CIFAR-100 |
|---|---|---|---|---|
| **RxRx1 AL 池** | 40,612 | **1,139** | **33.0** | **0.066×** |
| RxRx1 池 + id_test | 81,224 | 1,139 | 66.0 | 0.13× |
| RxRx1 全量 | 125,510 | 1,139 | 110.2 | 0.22× |
| CIFAR-10（论文基准） | 50,000 | 10 | 5,000 | 10× |
| CIFAR-100（论文基准） | 50,000 | 100 | 500 | 1× |
| TinyImageNet（论文基准） | 100,000 | 200 | 500 | 1× |

一句话：**类数多 11 倍、每类样本少 15 倍**（wide-and-shallow）。

### 2.16.3 最尖锐的一条：论文的「起点」≈ 我们的「终点」

论文 CIFAR-100 的**初始**标注量 = 2000 / 60 个 InD 类 = **33.3 张/类**；
而 RxRx1 整个池每类**一共只有 33 张**。
即：**RxRx1 上每类的绝对监督量上限，就是论文的起跑线**（论文只用掉每类 6.6% 的池，
我们要用掉 100%）。

### 2.16.4 与论文对齐的三个口径

| 对齐项 | 论文 CIFAR-100 | 当前设计 | 等比例换算 | 建议 |
|---|---|---|---|---|
| 初始标注 / 池 | 4%（2000/50000） | 8.6%（3,480/40,612） | 1,624 | 主实验改成 **~1,600（4%）** |
| 总标注 / 池 | 50%（25,000/50,000） | 28%（11,480/40,612） | **20,306** | 主实验改成 **~20,300（50%）**（如 `q=2000`×9 轮 + 1,600） |
| $t_e$ / 每类池样本 | 10%（50/500） | 15%（5/33） | **3.3** | 保留 5 可接受（偏严），但需在文中说明；或用 3 |

### 2.16.5 三点实质影响（已在协议 §3.5 / §4.3 体现）

1. **训练协议必须偏离论文**：论文 ResNet18 从零训 200 epoch；RxRx1 每类 33 张做不到。
   WILDS 官方本身对 RxRx1 用 ImageNet 预训练 ResNet50 → 主设定 `pretrained: true`，
   「从零训」降级为消融（用于量化预训练的必要性）。
2. **1139 类 head 严重过参数化**：512×1139 ≈ 583k 参数 vs 池 40,612 张 →
   正则化与 **Eq.(4) 类平衡**的作用被放大（正是 JODA 的用武之地）。
3. **`avg_acc` 偏乐观**：$t_e=5$ 时「被发现」的类只有 5 张标注，真实测试精度不会好，
   而论文口径假设「发现即可正确分类」→ 需补严格版副指标。

**正面价值**：RxRx1 比 CIFAR 更贴近论文声称的真实场景（知识不完整 + 标注昂贵），
"1139 类 × 33 张/类 × 批次域偏移"本身就是一个值得单独提出的 **harder OSDAL benchmark**。

### 2.16.6 连带影响：基线可行性

- **Badge** 在 1139 类上可能 OOM（论文在 TinyImageNet 上就已 OOM）；可能需要降维/近似。
- **LLoss** 需要额外训练 loss 模块，在 5 张/类下可能不稳。
- **CoreSet** 特征上 O(n²) 可行，但需要先定特征维度。
- → 基线集合可能需要按可行性裁剪，并在文中说明。

---

## 2.17 口头设计 / 待验证想法（未落地，勿当结论）

> 这一节记录"想做但还没定"的想法，避免丢失。落地前需在 `protocol.md` 中冻结为正式设计。

**(a) 动态 $t_e$（对应假设 H3）** —— 候选规则：

| 规则 | 定义 | 直觉 |
|---|---|---|
| ① 按轮回衰减 | $t_e(t)=\max(t_{\min}, \lceil t_e^{(0)}/(1+t)\rceil)$ | 越往后模型越可信，可降低提升门槛 |
| ② 按标注量比例 | $t_e(t)=\max(t_{\min}, \lceil \alpha \cdot (q/\lvert D_{\text{剩余}}\rvert)\rceil)$ | 保证"每轮平均能推 1 个类" |
| ③ 按类计数分位数 | $t_e(t)=\text{quantile}(\{\text{count}(c)\}_{c\in D}, \rho)$ | 自适应到当前标注分布 |
| ④ 按选择精度反馈 | 若上轮 `selection_precision` 低于阈值 → 提高 $t_e$；反之降低 | 精度低说明 D 掺入 O，需更保守 |
| ⑤ 按"能量/距离密度" | 结合 near-OOD 的能量分布估计"是否已形成簇" | 需要额外统计量，成本较高 |

> 建议先实现 ①②④（廉价、可解释），作为 E1-8 的对照。**注意**：动态 $t_e$ 会改变 `num_classes`
> 增长轨迹，必须与固定 $t_e$ 用**同一评测口径**（同比例、同 seed）比较。

**(b) 严格版 `acc_target`**：只在"已发现类"上计算真实准确率，避免论文口径的乐观假设。
实现上可在离线评测脚本里补（`common/eval_offline.py`）。

**(c) 预算口径对齐**：把初始/总标注比例对齐论文的 4% / 50%（见 §2.16.4），
否则曲线形状与论文不可比。

**(d) `initial_per_class` 扫描**：$\{2, 5, 10\}$。5 张/类对 696 类可能太少，
这一项可能比 InD 比例更影响成败。

**(e) 控制类降采样消融**：把 31 个控制类截到 ~33/类（1,023 张），与 treatment 对齐，
用来分离"数据集自身不平衡"与"JODA 类平衡机制"的贡献。

**(f) 域感知类平衡（为实验三预留）**：Eq.(4) 目前只平衡**类**；RxRx1 的 batch effect 提示
可以把 "class share" 扩展为 "domain/batch share"，做一个 `apply_domain_balance` 并列函数。

**(g) 两阶段标注 / triage 叙事**：论文的 $t_e$ 本质是"标注员甄别新类是否任务相关"的模拟；
RxRx1 上可以考虑显式建模（如先只给"是否新类"，再给细类），但会改变标注成本模型，需谨慎。

---

## 2.18 决策记录

**已定（写入 `protocol.md`）**

| 事项 | 决定 | 依据 |
|---|---|---|
| 场景 | OSDAL（`data_scenario: osal-extending`） | 论文核心场景 |
| 类别方案 | **方案 B**：31 控制类 + treatment 60% → InD 696 / D 443 | 控制类先验已知；EMPTY 不应算"待发现" |
| InD 比例 | 60% 为主，**50% 并列主设定** | 60% 对齐论文；50% 针对 RxRx1 每类仅 33 张 |
| $t_e$ | 固定 **5**（消融 3/10） | 每类池样本的 15%；论文 10% 等比例 ≈3.3 |
| 归一化 | **逐图实例标准化**（I/D/O 一致） | 图像极暗（全局均值 ~0.02–0.06），且要避免 energy 假性可分 |
| 主干 | **ImageNet 预训练** ResNet18 | 33 张/类无法从零训 |
| 训练策略 | `retrain` | AL 公平比较标准 |
| OE | `loss_func: OutlierExposure` + **`triplet_mode: triplet`** | 让 OE 作用于 label<0 的 far-OOD |

**待拍板**

| # | 事项 | 建议 | 记录位置 |
|---|---|---|---|
| B1 | 主比例 60% / 50% / 并列 | 并列 | `protocol.md` §7 |
| B2 | treatment 类挑选：连续 / 随机 | 连续为主 | §7 |
| B3 | 控制类是否降采样 | 否（作消融） | §7 |
| B4 | 划分落地：现算 / json | json | §7 |
| B5 | 总标注量 28% / 50% | 50% | §7 |
| B7 | 是否加严格版 `acc_target` | 是 | §7 |
| B8 | 动态 $t_e$ 具体规则 | 见 §2.17(a) | §7 |

---

## 2.19 环境验证结果（2026-10-04）

自检脚本：`scripts/check_env.py`（环境+数据+GPU）、`scripts/check_data.py`（数据链路）。

### 2.19.1 `joda-cuda` 环境本身正常

| 项 | 结果 |
|---|---|
| Python | 3.10.22（`/data/yuxuan/miniconda3/envs/joda-cuda`） |
| torch / torchvision | **2.7.1+cu128 / 0.22.1+cu128** ✔ 这是 Blackwell(sm_120) 需要的正确构建 |
| 核心依赖 | numpy 1.24.4 / pandas 1.5.3 / PIL 10.4.0 |
| JODA 运行时依赖 | yaml / sklearn / tqdm / mlflow / segmentation_models_pytorch / torchmetrics 齐全 |
| `pyro` | 导入失败（`pyro-ppl==1.8.1` 内部断言 `torch.__version__.startswith("1.")`）。**但全仓 `grep -r "import pyro" JODA/src` 零命中 → 僵尸依赖，不影响实验**，可直接卸载或忽略 |
| RxRx1 数据 | `data/wilds/rxrx1_v1.0` 可访问，125,510 行 metadata，51 个实验目录 |

对比：旧的 `joda` 环境是 torch 1.13.1+cu117，**cu117 没有 sm_120 的 kernel**，在 5090/Blackwell 上永远拿不到 GPU。

### 2.19.2 但宿主机 GPU 目前不可用（**与环境无关**）

```
nvidia-smi       -> GPU0: 0000:16:00.0  Unknown Error   ← 掉卡
cuInit(0)        -> 999  (CUDA_ERROR_UNKNOWN)
cuDeviceGetCount -> 3    (CUDA_ERROR_NOT_INITIALIZED，因 cuInit 已失败)
nvmlInit_v2()    -> 0    (NVML 正常 ← 所以 nvidia-smi 能用)
驱动模块版本      -> nvidia / nvidia_uvm 均为 580.105.08，与用户态一致
容器/占用进程     -> 无（不是 docker，/dev/nvidia* 无进程持有）
GPU1             -> RTX PRO 6000 Blackwell, 97,887 MiB，硬件健康（仅 gnome-shell 占 47 MiB）
```

关键区分：**NVML 能工作但 CUDA 内核态初始化失败**。`CUDA_VISIBLE_DEVICES=1` 或指定 UUID 都救不回来，因为 `cuInit` 在驱动层枚举设备，GPU0 卡死会拖垮整个初始化。

**这不是 `joda`/`joda-cuda` 的差别，任何 conda 环境都跑不了 GPU。** 需要 root 修（按顺序试）：

1. `sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm` — 重载 UVM，最轻量
2. `sudo nvidia-smi --gpu-reset -i 0` — 重置卡死的 GPU0
3. `sudo reboot` — 掉卡最可靠的解法
4. 修好后 `sudo dmesg | grep -i xid`：若见 `Xid 79 (GPU has fallen off the bus)` 则是硬件/供电问题，需报修

附带：`CUDA_VISIBLE_DEVICES` 曾被设成**空字符串**（历史遗留），会让 torch 报 "CUDA unknown error"，排查时先确认它不是空的。

### 2.19.3 预训练权重落地位置（需要 gitignore）

`torchResnet._resnet` 用 `load_state_dict_from_url(url, model_dir="../Model_Weights")`，该路径**相对运行时 CWD**。从 `JODA/` 启动会在**仓库根**生成 `Model_Weights/resnet18-f37072fd.pth`（45 MB）。已在 `.gitignore` 加入 `Model_Weights/`。

---

## 2.20 JODA 实际接入改动清单（最终版）

共 **5 个已跟踪文件 +44/−5**，外加 1 个新增适配器。其中 3 处是**独立的 JODA bug 修复**（不是注册点）。

| # | 文件 | 改动 | 为什么 |
|---|---|---|---|
| 1 | `data_loaders/classification/rxrx1_data_loader.py` | **新增**：薄适配器 | JODA 要求可调用对象能在 `joda_al...classification` 里 import；实验真实代码全在 `exp/rxrx1/common/`，这里只做 sys.path + 注入 `DatasetScenarioConverter` + 暴露两个变换实例 |
| 2 | `load_classification_dataset.py` 顶部 | +import | 同上 |
| 3 | `dataset_factory` | +`"rxrx1": load_rxrx1` | `dataset_comb_name="rxrx1-ta-ta"` 靠 `startswith("rxrx1")` 命中 |
| 4 | 训练 `trans_map` | +`"rxrx1-ta"` | train loader 会查 `f'{name}-{scenario}'` = `"rxrx1-ta-ta"` |
| 5 | 评测 `trans_map` | +`"rxrx1-ta"` | 池/val/test 会被包上 eval 变换，查的是 `dataset["name"]` = `"rxrx1-ta"` |
| 6 | `dataset_registry.ALL_DATASETS` | +`"rxrx1-ta"` | `parser_io` 有 `assert experiment_config["dataset"] in ALL_DATASETS` |
| 7 | `active_coverage_learning.py` ×2、`LfOSA.py` ×1 | **bug 修复**：`num_classes` 由 `list(models["task"].children())[-1].out_features` 改为 `int(dataset_handler.dataset_config["num_classes"])` | `Resnet18T` 的最后一层是自定义 `ClassificationHead`（MLP），**没有 `out_features`** → `AttributeError`。两者语义相同（模型本来就是用 `dataset_config["num_classes"]` 构造的，且每轮 `update_data_pool` 同步它），改后不再假设头结构 |
| 8 | `Joda_logic.iterate_module` | **bug 修复**：递归调用补上 `mode` 参数 | 见下 |

### 2.20.1 bug #8 的完整因果链（**最关键的一条**）

```python
# 修复前：递归时漏了 mode，默认值 mode="cov" 静默生效
name_list, module_list = iterate_module(child_name, child_module, name_list, module_list)
# 修复后：
name_list, module_list = iterate_module(child_name, child_module, name_list, module_list, mode)
```

而 `is_valid` 里 `mode="cov"` 只认 Conv/Linear，`mode="nac"` 才认 `Sequential`/`AdaptiveAvgPool2d`：

| 模型 | 直系子模块 | 修复前 `get_model_layers(nac)` 键 | 后果 |
|---|---|---|---|
| `custom_models.ResNet18`（JODA 自带） | 含 `layer1..4`(Sequential)、`avgpool` | `Sequential-1..4`、`AdaptiveAvgPool2d-1`、`Linear-1` | 第一层就命中，正常 |
| `torchResnet.ResNet18`（= `Resnet18T`） | 只有 `resnet`/`clsmodel` | 只剩 `Conv2d-1..20`、`Linear-1..4` | **崩** |

崩溃路径：`get_layer_output_nac` 的 `layer_selection` 是**硬编码**的
`["AdaptiveAvgPool2d-1", "Sequential-3", "Sequential-2", "Sequential-1", "Linear-1"]`（L760，且无条件覆盖传入的 `layer_selection`）
→ 与 `Resnet18T` 的键只对得上 `Linear-1`
→ `build_database` 里 `if "Linear" in layer_name and self.use_nac: continue` 把它跳过
→ `SA_batch = []` → `torch.cat([], 1)` → `RuntimeError: expected a non-empty list of Tensors`。

**已验证无回归**：修复后 `custom_models.ResNet18` 的 nac 键名与修复前完全一致
（`['Sequential-1', 'Sequential-2', 'Sequential-3', 'Sequential-4', 'AdaptiveAvgPool2d-1', 'Linear-1']`），
因为它的 `layer1..4`/`avgpool` 本来就在第一层命中，不会进入这条递归；`mode="cov"` 路径下递归本来就该传 `"cov"`，也等同。

> 结论：这两处 bug 是 fork A（`Resnet18T` 预训练分支）与 fork B（`num_classes` 推导 / `iterate_module`）
> 各自引入、但**从未一起运行过**的组合缺陷。任何"用 `Resnet18T` 跑 JODA"的配置都会撞上，与 RxRx1 无关。

### 2.20.2 「必须显式覆盖」的危险默认值

| 键 | 默认值 | 不覆盖的后果 |
|---|---|---|
| `data_scenario` | `"standard"` | 不会走 OSDAL 改造，得不到 D 类/far-OOD |
| `far_dataset` | `"random"` | 会走 stock 噪声分支，往池里塞约 0.611×池大小的噪声 |
| `expanding_th` | `100` | RxRx1 每类约 33 张，永远没有类被提升 |
| `near_classes` | `[6,7,8,9]` | 会被 `apply_open_set_modifications` 覆盖，但显式写 `[]` 更清楚 |
| `far_classes` | `[]` | loader 会校验必须是 `[-1]` |
| `sigmoids` | 全 1 | 见 §2.23(4) |

---

## 2.21 **重要修正**：原 §2.11 的「T2 分支」方案是错的

原计划写的是「加一个 rxrx1 专属分支，**只**把 val/test 包上 eval 变换，池不包」。**这会让能源评分崩溃**：

* `get_unlabeled_pool_loader` 与 `labeled_loader` 都直接吃 `self.train_pool`（Raw），
  JODA 的池**必须**被 eval 变换包住才能产出 tensor；不包就只能拿到 PIL 图。
* 实际设计本来就是对的：池包 eval 变换（提供 `ToTensor`+标准化），已标注子集再叠训练变换。

**真正的约束只有一条**：训练变换必须 tensor-safe 且**不能含 `ToTensor`**（因为它拿到的是已标准化张量）。
90° 旋转与水平翻转都是纯像素置换，先标准化再增强 ≡ 先增强再标准化，因此这个顺序在语义上安全。
已按此实现：`TRAIN_TRANSFORM = Compose([Rotate90(), RandomHorizontalFlip()])`，`EVAL_TRANSFORM = Compose([InstanceStandardize()])`。

顺带用真实代码核实的两条语义（此前只是推测）：

* `ood_stats = (label < 0)*2 + (label >= num_class)`：**D 类算「目标侧」**（值为 1，不是正类），只有 `label == -1` 才是正类。
  所以 labeled 池里没有 far-OOD 时 `optimal_threshold=None`（cycle 0 跳过过滤，与论文一致）。
* `avg_acc = num_classes/all_classes × balanced_acc(InD 测试集)`。`apply_open_set_modifications` 会把
  `dataset_config["num_classes"]` **改写**成 `len(ind_classes)`、而 `all_classes` 保留 I+D —— 这正是缩放因子的来源。
  loader 里 `num_classes` 必须填 **I+D**（I 会被覆盖掉）。

---

## 2.22 冒烟执行记录（2026-10-04，CPU，**EXIT=0**）

* 配置 `configs/exp1_smoke.yml`；方案 `smoke`（I=6, D=4）；far-OOD=F2 噪声 200 张；
  `cycles=2, query_size=200, num_epochs=1, batch_size=8, num_workers=0`
* 日志 `results/logs/smoke_run4.log`（**0 个 ERROR**）；产物 `results/smoke_joda_rxrx1/`
  （`checkpoint.model`/`scenario_state.json`/`scenario_log.json`/`stats_file.csv`）
* 耗时：cycle 0 训练 2.7 s；cycle 1 训练 32 s（412 标注样本）；全程约 95 s

### 逐步断言对照

| 阶段 | 日志/状态观察 | 验证了什么 |
|---|---|---|
| c0 | `Test Acc 0.17677`，`Test Avg Acc 0.10606` = 0.6 × 0.17677 | 缩放因子 $I/(I+D) = 6/10$ 精确成立 |
| c0 | `OOD threshold omitted: labeled pool does not contain both InD and far-OOD samples` | **与论文「cycle 0 跳过过滤」一致**；阈值需要 labeled 池里同时有 InD 与 label<0 |
| c0 | `Selection Precision: 0.04`，`New classes: [7]`，counts 里 `-1: 192` | $t_e=2$ 提升机制生效；无过滤时噪声被大量选中 |
| c1 | `Optimal threshold: -1.7719` | labeled 池有 far-OOD 后，energy+Youden-J 阈值可估 |
| c1 | `Selection Precision: 1.0` | 过滤真正生效，200 个全为真实目标 |
| c1 | `Test Avg Acc 0.09999` = 0.7 × 0.142857 | 提升后缩放因子变为 $I_t/(I+D) = 7/10$，头部扩容链打通 |
| c2 | `New classes: [8, 9, 6]`，`remaining Near classes: []` | D 类**全部被发现** |
| c2 | `Test Avg Acc 0.10303` = 1.0 × 0.10303 | 全部 10 类进入 InD，缩放因子到 1 |
| 终态 | `num_classes 7`、`all_classes 10`、`ind_classes [0,1,2,3,4,5,7]`、labeled 412 = 12+200+200、far-OOD 标注 192 = 200×(1−0.04) | 状态完全自洽，数字逐项对得上 |

### 顺带**实证**了协议 §3.3 对 F2 的判断

纯噪声 far-OOD 在无过滤时会**被优先选中**（precision 0.04，192/200 是噪声），
且噪声本身与真实图为天然可分（阈值一开就到 precision 1.0）。
→ **F2 只适合冒烟；主实验必须用 F1（MNIST→PNG）**，否则过滤这一环被"送分"。
这印证了协议里把 F1 设为主设定、F2 只做链路验证的选择。

---

## 2.23 本轮新踩的坑（通用，后续复用）

1. **`batch_size > L0` + `drop_last=True` → 0 个 batch** → `train_epoch` 里
   `sum(mean_loss)/len(mean_loss)` 触发 `ZeroDivisionError`。
   冒烟里 `L0 = I × initial_per_class = 12`，所以 batch 必须 ≤ 12。主实验 L0=3480/batch 64 无此问题。
2. **崩溃时的次生报错会误导**：`mark_as_failed` 会把实验目录改名成 `-failed`，
   而 TensorBoard 写线程还在跑 → 抛 `FileNotFoundError: .../events.out.tfevents...`。
   **排查时永远先找第一个异常**。
3. `sigmoids` **必须显式给出**：`get_layer_output_nac` 里 `dataset` 只对
   `cifar10`/`cifar100`/`imagenet` 有内置 `sig_alpha`，名字是别的（如 `rxrx1-ta`）会
   `UnboundLocalError`（除非传入的 `sigmoids` 为真值）。
4. **layer 键名 = `类名-序号`**，序号按 `named_children()` 遍历顺序计；`layer_selection` 是硬编码的
   `Sequential-1/2/3 + AdaptiveAvgPool2d-1 (+Linear-1)`。换主干模型时必须先核对这套键名。
5. **dataset 名必须写成 `rxrx1-ta`**（带 `-ta`）。工厂用 `startswith`、变换表用最长前缀，
   两者都依赖这个拼接后的名字。

---

## 2.24 新增待办 / 待调超参

| # | 事项 | 说明 |
|---|---|---|
| N1 | **`sigmoids` 未调优** | 现用 cifar100 那套 `{AdaptiveAvgPool2d-1: 50, Sequential-3: 10, Sequential-2: 1, Sequential-1: 0.005}`。它是 `get_layer_output_nac` 里对层层输出做 `sigmoid(·, sig_alpha)` 的缩放系数，直接影响 SA 特征与 SISOMe 排序。建议在消融里加一档（或先小规模扫一次） |
| N2 | **GPU 未修复前只能 CPU** | 冒烟规模下 CPU 完全够用；主实验 72 run 必须等 §2.19.2 修好 |
| N3 | Stage 1：F1 far-OOD | MNIST→PNG（或其它外部目录），用 `make_splits.py --far-ood dir --far-root <路径> --far-n <数量>` 重新生成 B/A 族划分 |
| N4 | ✅ memmap 已接入（2026-10-09） | loader `use_memmap`（§2.29）；吞吐 memmap≈1960 vs PNG≈1154 img/s（8w,batch32，温热） |
| N5 | `SisomQuery.query` 里 `input_size` 硬编码 `(1,3,32,32)` | 非 Joda 路径；若以后用 SISOM 基线需改 |
| N6 | 主实验 matrix + `run_matrix.py` | 见 `protocol.md` §5（6 方法 × 2 方案 × 2 OOD × 3 seeds） |
| N7 | `common/eval_offline.py` | 算严格版 `acc_target`（未发现类按 0 计）、`gen_gap`、`acc_worst_celltype` |

---

## 2.25 当前代码落点（供后续接手）

```
exp/rxrx1/
├── README.md                     伞文档
├── common/
│   ├── memmap.py                 预解码缓存构建/校验 + 读取 API（find_cache/MemmapCache）
│   ├── splits.py                 类别角色 + WILDS 切分 + 冻结 JSON（不依赖 joda_al）
│   ├── transforms.py             InstanceStandardize / Rotate90 / TRAIN_TRANSFORM / EVAL_TRANSFORM
│   ├── rxrx1_dataset.py          RxRx1ImageListDataset（memmap 接入）+ build_pool_and_splits + load_rxrx1
│   ├── eval_offline.py           离线补算 ood_test / gen_gap / worst_celltype（memmap + 头部维度推断）
│   ├── benchmark.py / explore.py 性能基准 / 数据探索（已修 ROOT 路径）
│   ├── diagnostics/             诊断脚本（含 check_joda_greedy_equiv.py：选样打分向量化对拍，§2.33）
│   └── __init__.py
└── exp1_osal/
    ├── protocol.md               规范协议（给人看）
    ├── notes.md                  本文件（给 AI / 保全信息）
    ├── configs/
    │   ├── README.md             配置目录说明（无 yml，见 §2.28）
    │   └── splits/               smoke_s0 / B60_s0 / B50_s0 / A60_s0（已冻结）
    ├── scripts/
    │   ├── run.py                ★ 统一启动（程序化配置，见 §2.28）
    │   ├── check_env.py          环境+GPU+数据自检
    │   ├── check_data.py         数据链路自检（20 项断言 + memmap 段）
    │   └── make_splits.py        生成/冻结划分
    └── results/                  被 .gitignore 忽略（保留 .gitkeep）

JODA/src/joda_al/data_loaders/classification/rxrx1_data_loader.py   薄适配器（新增）
```

已冻结划分的实际数字（`make_splits.py` 输出，与 `protocol.md` §3.1 一致）：

| 划分 | I | D | 池 | 池内 InD / D | L0 | id_test(本实验类别) |
|---|---|---|---|---|---|---|
| `smoke_s0` | 6 | 4 | 330 | 198 / 132 | 12 | 330 |
| `B60_s0` | 696 | 443 | 40,612 | 26,018 / 14,594 | 3,480 | 40,612 |
| `B50_s0` | 585 | 554 | 40,612 | 22,359 / 18,253 | 2,925 | 40,612 |
| `A60_s0` | 683 | 456 | 40,612 | 22,515 / 18,097 | 3,415 | 40,612 |

（B/A 族目前 `far_ood: null`，等 F1 就绪后重跑 `make_splits.py --far-ood dir ...` 填入。）

---

## 2.26 v0.2 协议修订的技术依据（2026-10-09）

> 本节存放**从 `protocol.md` 撤出的证据与论证**（协议只保留结论）。
> far-OOD 专题的论证在 [`远OOD讨论记录.md`](远OOD讨论记录.md)，不在此重复。

### 2.26.1 换模型：`Resnet18T` → `Resnet18FL`【实测】

用 B60 的真实初始标注集（**3,480 张 / 696 类**，纯 CE，无增强，batch 32）：

| epoch | `Resnet18T` loss | train_acc | `Resnet18FL` loss | train_acc |
|---|---|---|---|---|
| 1 | 6.5964 | 0.0012 | 7.1125 | 0.0006 |
| 4 | 6.5518 | 0.0006 | 6.4764 | 0.0012 |
| 8 | 6.5499 | 0.0009 | 6.2739 | 0.0023 |
| 12 | **6.5483** | 0.0012 | **5.9490** | 0.0032 |

均匀分布为 $\ln 696 = 6.5453$ ⇒ **`Resnet18T` 的 loss 在 1,308 次迭代后纹丝不动**，
train_acc 恒等于 $1/696$。`Resnet18FL` 则单调下降。

**根因**（`torchResnet.py:257-266`）：

```python
outf = torch.flatten(self.avgpool(out4), 1)          # 512 维特征
x = self.fc(outf) if not self.only_features else outf
return x, outf, [out1, out2, out3, out4]             # ← 头部拿的是 x
```

| 模型 | 头部输入 | 头部结构 |
|---|---|---|
| `Resnet18T` | **1000 维 ImageNet logits** | `ClassificationHead(1000)`：1000→256→128→C，**dropout(0.3) × 3** |
| `Resnet18FL` | **512 维 avgpool 特征** | `LinearHead(512)`：512→C（单层线性） |

**为什么换头是安全的**（用 JODA 自己的 `get_model_layers(mode="nac")` 核实）：

```
Resnet18T  nac = [Sequential-1..4, AdaptiveAvgPool2d-1, Linear-1..4]
Resnet18FL nac = [Sequential-1..4, AdaptiveAvgPool2d-1, Linear-1..2]
两者均完整命中硬编码 layer_selection (Joda_logic.py:760) 的全部 5 项 ✔
```

唯一差别是头部 `Linear` 的个数，而 `Linear-*` 在 `use_nac=True` 时被 `build_database` 跳过
⇒ **SISOMe / energy / NAC 机制不受任何影响。**

> 另：`torchResnet.py` 里的这套 ResNet 类**不在原 JODA 仓库中**（用户确认是当时为跑通 JODA 所写），
> 因此可改；换头不构成对 JODA 的偏离。
>
> 附：`ResNet18M` / `ResNet34M` 里参数名写成 `skip_max_poo`（漏了 `l`），
> 实测 `TypeError: unexpected keyword argument 'skip_max_poo'` ⇒ **这两个函数是死代码**。

### 2.26.2 batch size 64 → 32（容器硬约束）

本机 **`/dev/shm` 仅 2.0 GB**，DataLoader worker 靠它把 batch 传给主进程。
RxRx1 样本 786 KB；`workers=8` + `batch=64` 时单 loader 786 MB，
「训练 + 验证」两个 loader 峰值 ≈1.6 GB → 几轮后耗尽 → worker 被 **`Bus error`** 杀死。

弯路（已撤销）：改用 torch 的 `file_system` 共享策略**更糟** —— 它把共享张量写成
**根目录**下的 `/torch_<pid>_*`，而容器里 `/` **不可写**（`Permission denied`）。
（另一个坑：本机 torch 用 `memfd_create`，扫 `/dev/shm` 目录**测不到**占用。）

### 2.26.3 E1-2 的 bug 与修复【实测】

**问题**：`loss_func: CrossEntropy` 在标注池含 far-OOD 后报
`IndexError: Target -1 is out of bounds`。

**原因**（`model_operations/pytorch/operations.py:30-33` 的派发）：

```python
if loss_func in ["OODCrossEntropy","OpenCrossEntropy","OutlierExposure","EnergyExposure"]:
    train_step = ...train_step_OpenSet      # 4 元组契约，自带掩码
else:
    train_step = ...train_step              # 原生 (scores, labels)
```

`CrossEntropy` 落到 `else` → `ClassificationHandler.py:182` 的 `criterion(scores, labels)`
**不掩码 `label == -1`**。而 `label == -1` 在标注池里**必然出现**
（冒烟实测：cycle 0 就有 171 张 O 被选入）。

**修复**：`loss_func: OutlierExposure` + **`lambda_oe: 0.0`**
（`loss_functions.py:338` 的 `loss += lambda_oe * loss_oe` 自然归零），
且它走 `train_step_OpenSet` 路径，掩码正确。

**受控实测**（固定种子、同一模型/输入，标签 `[0,1,2,-1]`）：

```
手工纯 CE（InD 上）        = 2.566060
lambda_oe=0.0  ->  loss    = 2.566060    逐位一致 ✔
lambda_oe=0.5  ->  loss    = 3.402969    差值 0.836909 = 0.5 × 1.673818 ✔
参与训练的标签              = [0, 1, 2]    <- -1 已被掩码剔除，不报错
```

> 另：`OutlierExposure.forward` 的 `inD_indices = (labels >= 0) & (labels < num_classes)`
> 排除了 `label >= num_classes` ⇒ **已被标注但尚未提升的 D 类样本对训练损失零贡献**
> （既不进 CE 也不进 OE）。这是设计意图，但意味着训练信号比表面看起来更薄。

### 2.26.4 H1 → H1′ 的论证

见 [`远OOD讨论记录.md`](远OOD讨论记录.md) §11（为什么不能去掉 O）与 §12（H1 纳入 OOD 的根本意义）。

### 2.26.5 本机环境实测结果

| 项 | 结果 |
|---|---|
| conda env | `joda`（Python 3.10.20） |
| torch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| GPU | NVIDIA H100 80GB HBM3，`sm_90`，matmul 通过 |
| `check_env.py` | 16 通过 / 1 警告 / 1 失败 —— `torchmetrics`、`pyro` 在 JODA 源码**零引用**（僵尸依赖，可忽略） |
| `check_data.py` | **20/20 断言全过** |
| 冒烟 | **EXIT=0，4m34s，0 ERROR / 0 Traceback**；OSDAL 机制全部成立（c0 跳过过滤、c1 阈值 -2.083、precision 0.145→1.0、类提升链、缩放因子 $I/(I+D)$ 精确） |

> ⚠️ §2.19.2 记的 GPU 掉卡问题是**另一台机器**的；本机 H100 健康。

---

## 2.27 前置阶段①：修模型（Resnet18T → Resnet18FL）+ 冒烟重跑（2026-10-09）

**清点**：
- `Resnet18FL` 本体与注册点（`model_utils.py:157`、`load_classification_dataset.py:685`）此前已就绪（exp2 工作已并入）。
- 旧配置 `configs/exp1_smoke.yml` 写的是 `Resnet18T` + `/home/yuxuan/...` 路径（本机无此目录）→ 已废弃（§2.28）。
- `rxrx1_dataset.feature_sizes()` 缺 `"Resnet18FL"` 键（将来跑 lloss 会 KeyError）→ **已补**。
- ⚠️ 历史真相：`results/smoke_joda_rxrx1/`（2026-10-09 04:37）其实已用 Resnet18FL 跑过，但**中途被中断**（无 stats 行、无 scenario 文件，日志停在 “Finding top coverage samples..”），仅作留档。

**冒烟重跑**（`exp1_joda_smoke_s0`；GPU；全程 ≈5 min 46 s；`exit=0`）：

| | c0（12 标注） | c1（212，含 198 噪声） | c2（412，10 类全 InD） |
|---|---|---|---|
| train loss（float 行） | 1.944 → 0.299 | 3.604 → 2.045 | 3.941 → 3.355 |
| val loss（tensor 行，含 D 类未掩码） | 2.361 → 7.381 | 184 → 627（头部未覆盖 D，见下） | — |
| test_acc（InD） | **0.19697** | 0.17677 | 0.16970 |
| test_avg_acc | 0.11818 = 0.6×0.19697 ✔ | 0.10606 = 0.6×0.17677 ✔ | 0.16970 = 1.0× ✔ |

> 日志两行 loss 的**真实含义**（读码 `operations.py:309-315`）：`gl_info(loss)` 打**训练**
> loss（float），`gl_info(val_loss)` 打**验证** loss（tensor，且重复打两遍）。
> val loss 很大且上升是因为 **val 集含未覆盖的 D 类（label≥num_classes）而 loss 无掩码**——
> 不是模型坏了的信号；判断模型看 train loss 与 val_acc 曲线。

机制日志（与 10-04 冒烟一致）：
- c0 `OOD threshold omitted`（labeled 池无 far-OOD）→ 过滤按论文跳过 ✔
- c0 `Selection Precision: 0.01`（纯噪声被大量选中）；c1 `Optimal threshold: -4.9336`、
  `candidates 316/318`、`Selection Precision: 1.0` ✔
- c1 末 `New classes: [9, 8, 6, 7]`、`remaining Near classes: []`（4 个 D 类全部提升）✔

**验收①解读**：train loss 从 ln(6)=1.792 降到 0.299（c0 已能记住 12 张标注样本），
头部不再卡在均匀分布；但冒烟规模太小，`test_acc` 0.197 vs 随机 0.167 只小幅超出 →
**真正的收敛判据用前置阶段③（B60 全量）**。

## 2.28 前置阶段②：可复现启动 `run.py`（2026-10-09）

| 文件 | 动作 |
|---|---|
| `exp/rxrx1/exp1_osal/scripts/run.py` | 🆕 程序化构建完整 JODA 配置（smoke / B60 / B50 / A60），CLI 覆盖，`--dry-run`，防重跑护栏 |
| `configs/exp1_smoke.yml` | ❌ `git rm` 移除（理由同 exp2：`ind_classes` 必须从划分文件派生；路径必须仓库相对；危险默认值集中显式覆盖） |
| `configs/README.md` | 🆕 用法 / 划分字段 / 命令示例 |

```bash
# 冒烟（≈6 min GPU）
python exp/rxrx1/exp1_osal/scripts/run.py --smoke --method Joda

# 正式（B60；far-OOD 由划分文件决定）
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --seed 0

# 2×2 对照臂开关
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --no-filter
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --lambda-oe 0.0
```

**设计要点**：
- 路径仓库根相对；解析后写 `results/<tag>/config.resolved.yml`（含 `_meta`：划分 / far-OOD / 开关）与 `config.for_joda.yml`（去掉 `_meta` 后交给 JODA）；
- `ind_classes` 从 `splits/*.json` 派生并与 `meta.counts.I` 交叉校验；
- `method_type` 同时写两张表（防默认值 `lloss` 遮蔽记录，exp2 §5.1）；
- 预检护栏：`batch_size ≤ L0`、已有真实产物时中止（`--force` 改名备份）；仅 dry-run 留下的配置不算“跑过”；
- `--memmap auto|on|off` → `data_config.use_memmap`；2×2 开关：`--lambda-oe` / `--no-filter` / `--no-balancing`。

**验收**：两次 dry-run（smoke/B60）打印与落盘正常；真实冒烟 `exit=0`（§2.27）。

**顺带发现（待拍板）**：`protocol.md` §3.6 表里 **E1-3 / E1-10 两行配置写法疑似笔误**
（两行都写作 `lambda_oe: 0.5 + apply_ood_filter: false`）。按 [`远OOD讨论记录.md`] §13.1 的 2×2 语义：
**E1-3（不处理）= `lambda_oe: 0.0` + 过滤关**；E1-10（OE 但不过滤）= `lambda_oe: 0.5` + 过滤关。
run.py 已按 §13 语义提供开关，protocol 待拍板后同步修改。

## 2.29 memmap 接入 loader（前置阶段③的 I/O 准备，2026-10-09）

**背景**：24.7 GB 缓存早已建好（2026-09-29，125,510×256×256×3 uint8，构建期与 WILDS 索引逐条对齐），
但 loader 一直直读 PNG。

**改动**：
- `common/memmap.py`：新增读取侧 API `find_cache / MemmapCache / try_open_cache`；
  `build_file_list` 拆出 `metadata_rel_paths`；`check` 改走 `find_cache`；**修 ROOT 路径 bug**
  （搬迁到 `common/` 后仍是 `parents[1]` → 指向不存在的 `exp/rxrx1/data/...`，改 `parents[3]`）。
- `common/rxrx1_dataset.py::RxRx1ImageListDataset`：新增 `use_memmap`（`"auto"`/`"on"`/`"off"`，默认 auto）。
  记录路径（`str(image_root / rel)`）反切相对路径查表（行号 == metadata.csv 行序）；
  命中 → `Image.fromarray(np.array(mmap[j]))`；未命中 → 回退 PNG。
  - auto：无缓存静默回退（打一行）；on：无缓存/零命中直接报错；off：A/B 对照。
  - 只对 `sample_size==256` 且路径在 `image_root` 下的文件记录生效（far-OOD 外部目录自动回退）。
- `load_rxrx1` 从 `data_config.use_memmap` 透传给池/val/test；`dataset_config` 记录该值。
- `eval_offline.py` 同样透传；`check_data.py` 新增段 [5]（命中率/逐像素/吞吐，参数 `--memmap/--memmap-samples/--memmap-bench`）。

**验收（全部实测）**：

| 检查 | 结果 |
|---|---|
| `memmap.py --check-only` | 200/200 抽查逐像素一致；路径序与 WILDS 一致 ✔ |
| `check_data --split smoke_s0 --memmap auto` | 330/330 命中；4/4 逐像素一致 ✔ |
| `check_data --split B60_s0 --memmap on` | 40612/40612 命中；4/4 一致 ✔ |
| JODA 真实管线（冒烟日志） | `[rxrx1] memmap：命中 330/330、80/80、330/330` ✔ |

**吞吐**（8 workers，含 EVAL_TRANSFORM，batch=32；温热缓存，两次测量取稳定组）：

| 读法 | batch=32 | batch=8 |
|---|---|---|
| memmap | **1960 img/s** | 2043 img/s |
| 直读 PNG | 1154 img/s | 1148 img/s |

→ 温热缓存下 ≈1.7×；**冷缓存/磁盘受限时差距大得多**（历史单进程冷缓存 22 img/s）。
（注：单进程小样本对比曾出现 0.5–1.3× 的噪声结果——样本太小且 page cache 命中，不作结论；
`batch_size=None` 的逐条 IPC 对比会把两者压到瓶颈同值 ~800 img/s，也不作数。）

## 2.30 离线评测修复（eval_offline，2026-10-09）

三个问题与修复（均在本轮发现）：

| # | 问题 | 修复 |
|---|---|---|
| 1 | 惰性 `import joda_al` 需要手动 `PYTHONPATH`，文档里的调用方式直接失败 | `build_model` 里自动把 `<repo>/JODA/src` 加入 `sys.path` |
| 2 | **头部维度逐轮增长**（OSDAL 提升新类，冒烟实测 6→10），固定用初始类数建模型 → 最后一轮 `size mismatch` | 新增 `_infer_num_classes(sd)`：从 checkpoint 的 `clsmodel.*` 权重推断输出维度（LinearHead 单权重 / ClassificationHead 取 `linear3`） |
| 3 | 离线评测未走 memmap | `RxRx1ImageListDataset(..., use_memmap=data_config.get("use_memmap", "auto"))` |

**验收**（对冒烟 3 个 checkpoint）：
- c0/c1 的 `id_test acc` = **0.11818 / 0.10606**，与 JODA 的 `test_avg_acc` **逐位一致**（交叉校验通过）；
- c2 自动推断 `6 -> 10` 后加载成功；`id_test acc=0.1485`（plain acc）与 JODA `0.1697`（balanced）
  **不相等是口径差异**（plain 计权 vs 逐类平均），不是 bug；
- ood_test / gen_gap / worst_celltype 正常输出（`results/_offline/`）。

## 2.31 本轮踩坑汇总（复用清单）

1. **搬迁后 ROOT 路径失配**：`memmap/benchmark/explore.py` 从 `scripts/` 搬到 `exp/rxrx1/common/` 后
   仍是 `parents[1]`，指向不存在的 `exp/rxrx1/data/...`。搬脚本时必须连路径断言一起改。
2. **eval_offline 的头部增长问题**（§2.30 #2）任何 OSDAL 逐轮 checkpoint 都会撞上。
3. **conda run + python - <<EOF（heredoc）** 回显不正常/丢输出 → 写成 `/tmp/*.py` 再跑。
4. JODA 日志中 float 行 = **train loss**，tensor 行 = val loss（且重复打印）；
   val loss 含未掩码的 D 类 → 大且上升属正常。
5. `results/` 里 dry-run 只留配置文件不算“已跑”；run.py 护栏按 stats/checkpoint/scenario 判断。

## 2.32 前置阶段③：B60 全量收敛验证（`exp1_joda_B60_conv30_s0`，2026-10-09）

**配置**：`run.py --scheme B60 --cycles 1 --num-epochs 30 --eval-frequency 5`；
L0=3,480（696 类 × 5）；batch 32 / workers 8；memmap auto；无 far-OOD（B60 划分 `far_ood: null`，
本阶段只验证“模型 + 数据管线在真实规模下收敛”，不涉及过滤）。

**train loss 轨迹**（float 行；$\ln 696 = 6.5453$）：

| 评估点 | ep≈0 | ep≈5 | ep≈10 | ep≈15 | ep≈20 | ep≈25 |
|---|---|---|---|---|---|---|
| train loss | 7.147 | 6.389 | 6.168 | 5.935 | 5.692 | **5.368** |

**cycle-0 最终测试**（test_set = id_test，指标口径见 §4.3）：

| 指标 | 值 | 对照 |
|---|---|---|
| `Test Acc`（InD balanced） | **0.007149** | 1/696 = 0.001437 ⇒ **≈4.97× 随机** |
| `Test Avg Acc` | 0.004628 | 带缩放（§4.3 口径） |
| `Val Avg Acc` | 0.003292 | ≈2.3× 随机 |

**结论**：阶段③两项验收判据都过 —— ① train loss 明显低于 $\ln 696$（末次 5.37，低 1.18）；
② test_acc 明显高于 1/696（5×）。

时间轴（GPU）：18:59:34 开始训练 → 19:04:29 `Training Done`（30 epoch + 6 次全量评估 ≈ 5 min）
→ 19:04:54 cycle-0 指标 → 进入全量规模选择阶段（37k 候选）。
**旧进程已于 2026-10-09 21:12 停止**：未优化的 top-k 跑了 >1.5 h 仍未完成，其唯一用途
（“旧总时长”）被 §2.33 的向量化实测数据取代；同配置的优化版已完成全流程（见 §2.33）。

---

## 2.33 JODA 选样打分向量化（性能优化，2026-10-09）

**问题**（前置阶段③的产物暴露的）：`JodaLogic.calculate_greedy` 是"逐样本 × 逐类"的
Python 循环，每轮 assess / top-k 需要数百万次微算子（含反复 numpy→GPU→numpy 搬运）。实测：
- `assess`（3,480 标注样本）：**36 min**（19:04:56 → 19:40:55，旧代码）；与冒烟数据拟合
  出 **O(n²)** 增长（3480² 与 212² 的比值精确吻合）；
- 该阶段 GPU 利用率在 2%–99% 间抖动（微操作 + 同步主导，不是算力瓶颈）；
- 外推：9 轮全量仅 assess ≈ 28 h + 每轮 top-k（37k 候选）→ 正式实验无法开跑。

**改动**（只改执行方式，算法语义不变）：
- 文件：`JODA/src/joda_al/Selection_Methods/Coverage_Based_Methods/Joda_logic.py` 的
  `JodaLogic.calculate_greedy`（L669 生效版，+109/−42）。类里 L522 有一份**被覆盖的历史
  死代码副本，保持原样不动**；SisomLogic 的同名函数不受影响。
- 实现：类库拼成一个大矩阵常驻显存；dist_a 按类分组、dist_b 一次批量距离矩阵
  （逐元素同式 `||a_i − b_j||`）；分块（单块 ≤ 2^26 元素）控制显存；仅末段标量循环保留。
- **逐项保留的语义**：`weight[1]==0` 时 dist_a 取第 2 近（自匹配行排除）；dist_b 以
  "同类最近邻"为原点（不是样本自身）；`use_shapley` 逐元素加权；NaN/Inf 守卫、
  `coverage_set` 更新、异常行为（缺类→KeyError、类样本<2→RuntimeError、
  无"其他类"→RuntimeError）与旧版一一对应。

**验证**（三层，全部通过）：
1. **对拍单测** `exp/rxrx1/common/diagnostics/check_joda_greedy_equiv.py`（内嵌旧实现
   golden reference）：6 组数值用例 max|Δ| ≤ 9.5e-7（多数为 0）；2 组异常场景异常类型一致；
   改造前先自检"内嵌拷贝 vs 磁盘旧代码逐位一致"（0.00e+00）。
2. **冒烟回归** `exp1_joda_smoke_vec_s0` vs 旧基准 `exp1_joda_smoke_s0`：**逐位一致** ——
   阈值 `-4.933589458465576`、precision 0.01/1.0、类提升名单与计数、三行 stats、test 指标
   全同（唯一条日志 `Gain-Mean` 相差第 7 位有效数字 ≈1e-7）。
3. **全量规模回归** `exp1_joda_B60_conv30vec_s0` vs 旧 `exp1_joda_B60_conv30_s0`（B60，
   30 epoch）：train loss 序列 6 个值**逐位一致**（7.1474…→5.368）；
   `Test Acc = 0.007148896917518641` **逐位一致**；
   `Gain-Mean: 4.127330780029297 / Gain-Std: 2.2803242206573486` **逐位一致**；
   **assess 段 13.5 s（20:42:50.877 → 20:43:04.372）vs 旧 36 min → ≈160×**；
   **top-k 段 5 min 18 s（20:43:04.637 → 20:48:22.242）**，拆开看：
   * `build_greedy`（37k 张 SA 特征提取 + 逐批累积，**未优化**）：4 min 43 s（1161 批）
   * 新打分循环（291 批 × 128）：**≈ 33 s**（旧实现同段按 assess 的单样本成本外推 ≈ 5–6.5 h）
   候选 `37132/37132`、filtering 16 s、`Selection Precision: 1.0`、`New classes: [753]`（t_e=5）；
   随后最终 retrain（30 ep，3 min 27 s）→ `Test Acc 0.006218571264058961`；
   **整轮总时长 ≈ 12 min 35 s**（旧的未优化版：仅 assess+top-k 两项已 >100 min 且未跑完）。

**基准**（合成数据，真实形状 696 类 × 5 = 3480 行、batch 128、dim 2168）：新实现 ≈230 ms/批
→ assess(3480) ≈ 6.4 s vs 旧实测 2160 s → **≈335×**；小切片（100 类、batch 16）89×。

**已知剩余可优化点**（暂不做，留待需要时）：
- `build_greedy` 的 CPU 侧 `torch.cat` 逐批累积是 O(n²) 拷贝（37k 候选时 ≈6 TB 内存流量）
  + 每批 NAC 特征提取开销：实测 **4 min 43 s**，是 top-k 段现在的剩余大头（打分已只需 33 s）；
  改法：列表 append + 最终一次 `cat`（逐位等价、低风险），预计可省 5–10 min/轮；
- dist_a 的"每类分组"循环在批内类很分散时 ≈128 次小算子/批，可改"按类 gather+padding 一次算完"。

**文件与产物**：
- 新测试脚本：`exp/rxrx1/common/diagnostics/check_joda_greedy_equiv.py`
  （用法：`conda run -n joda python exp/rxrx1/common/diagnostics/check_joda_greedy_equiv.py [--bench]`）
- 回归产物：`results/exp1_joda_smoke_vec_s0/`、`results/exp1_joda_B60_conv30vec_s0/`
- 旧 `exp1_joda_B60_conv30_s0`（未优化）已于 21:12 **被主动停止**（其"旧总时长"参考价值已被本节数据取代，见 §2.34）。

---

## 2.34 正式实验首跑启动：`exp1_joda_b60_s0`（无-O JODA 全量，2026-10-09）

**决策**：按用户指示，首跑"不额外构建 far-OOD"的 JODA 全量 —— 直接使用 B60 划分
（`far_ood: null`，池内只有 I=696 ∪ D=443），其余参数取协议主臂默认：
I=696 / D=443 / L0=3,480，cycles=9，query=1,000，epochs=100，batch=32，workers=8，
t_e=5，eval_freq=5，λ_oe=0.5 + OOD 过滤开（主臂）；test_set=`id_test`（`ood_test` 离线补算）。

**启动前处置**：
- 旧 `exp1_joda_B60_conv30_s0`（未优化代码）**已停止**（SIGTERM；进程三件套
  3720698/3720725/3720726）；停止后 GPU 上仅剩他用户进程（61 GB），本实验预计仅需数 GB。
- dry-run 复核解析配置 ✔（写入 `results/exp1_joda_b60_s0/config.resolved.yml`）。

**启动命令**（21:13 发起，GPU，memmap auto）：

```bash
cd /workspace/user/yuxuan/my_project/SUAT-AL
conda run --no-capture-output -n joda python exp/rxrx1/exp1_osal/scripts/run.py \
    --scheme B60 --seed 0 --tag exp1_joda_b60_s0 --device auto \
    2>&1 | tee exp/rxrx1/exp1_osal/results/exp1_joda_b60_s0/console.log
```

**监控入口**：`results/exp1_joda_b60_s0/log.txt`（JODA 主日志）、`console.log`（终端全量落盘）、
`stats_file.csv`（每 cycle 一行）、`checkpoint*.model`（每轮模型）。
**预期时长**：基于 §2.33 实测外推 —— 单 cycle（100 ep 训练 + 选择开销）在标注量 3.5k→12.5k
递增下，全 9 cycle 预计 **~3–5 h** 量级（等日志出来后回填真实节奏）。

**启动时状态**：2026-10-09 21:13，PID 3735558（`start_active_learning.py`），
`/dev/shm` 空闲 2.0 GB，显存空闲 ≈20 GB。

**运行记录（中途快照，2026-10-09 晚）**：
- **Cycle 0**（21:14:44 → 21:31:39，≈17 min）：100 ep 全程无早停；train loss 7.147 → 0.0962；
  `Test Acc 0.006264893535244831`；assess 10 s；top-k 4m43s + 打分 30 s；候选 37132/37132
  （无 O → 无过滤损失，日志 `OOD threshold omitted`）；`Selection Precision 1.0`、
  `Recall(Lit) 0.172`；选择构成 inD 58.7% / nearOOD 41.3%；**New classes: [891]**。
- **Cycle 1**（21:31:40 → 21:43:25，≈11m45s）：**早停生效** —— val_acc patience 5 走满
  （P:5/5），训练在 ~ep41 停止，仅 5m41s（val acc 峰值 ep15=0.008230 后回落）；
  `Test Acc 0.006755978657249242`；覆盖增益量级明显变大（Gain-Mean 9.79）；
  top-k 4m43s / 候选 36132/36132 / `Precision 1.0`、`Recall(Lit) 0.195`、inD 59.9%；
  **发现新类 17 个**：`[978, 957, 912, 826, 973, 753, 763, 887, 841, 892, 1001,
  1082, 803, 950, 870, 1025, 902]`（→ cycle 2 起 InD 达 714 类）。
- **Cycle 2**（21:43:26 → 21:54:23，≈11 min）：训练 ~5m25s 再次早停（P:5/5，~ep35）；
  `Test Acc 0.007778445813918533`（714 类）；top-k 4m10s / 候选 35132/35132；
  `Precision 1.0`、`Recall(Lit) 0.216`、inD 63.4%；**发现新类 49 个**（累计 67，InD → 763 类）。
  新类名单见 log.txt（21:54:23 行）：`1133, 1075, 831, 820, 1120, 901, 860, 847, 959, 722,
  846, 760, 794, 1043, 834, 858, 726, 737, 872, 752, 852, 970, 1057, 1113, 1014, 790,
  1026, 885, 865, 1008, 1018, 993, 881, 929, 814, 714, 981, 809, 1098, 1052, 1047, 926,
  921, 1105, 800, 729, 725, 1131, 941`。
- **Cycle 3**（21:54:25 → 22:07:59，≈13m34s）：训练 7m54s（~ep40 早停）；
  `Test Acc 0.012044778234377215`（763 类，≈9.2× 随机）；top-k 4m12s / 候选 34132/34132；
  `Precision 1.0`、`Recall(Lit) 0.236`、inD 68.2%；**新类 46 个**（累计 113，InD → 809）：
  `883, 806, 1051, 1065, 1070, 791, 839, 768, 1006, 720, 890, 1019, 782, 751, 935, 897,
  1027, 730, 1037, 702, 1136, 894, 1009, 1046, 788, 823, 735, 1003, 1032, 1078, 849, 962,
  844, 789, 739, 703, 761, 1130, 1044, 1010, 910, 1050, 697, 786, 1053, 1040`。
- **Cycle 4**（22:07:59 → 22:22:25，≈14m26s）：训练 8m51s（~ep40 早停）；
  `Test Acc 0.010220548682087143`（809 类）；top-k 3m56s / 候选 33132/33132；
  `Precision 1.0`、`Recall(Lit) 0.2545`、inD 69.3%；**新类 78 个**（累计 191，InD → 887，约占 443 的 43%）：
  `919, 848, 1083, 949, 718, 750, 937, 969, 1000, 796, 930, 1080, 878, 967, 740, 980, 1004,
  1077, 873, 732, 1101, 859, 776, 850, 704, 769, 745, 754, 999, 1106, 874, 1069, 721, 1033,
  961, 811, 871, 1116, 1076, 869, 994, 1132, 1067, 819, 908, 1114, 1034, 716, 711, 780, 1035,
  851, 898, 773, 770, 698, 1095, 956, 816, 931, 813, 1111, 928, 792, 886, 939, 1110, 772,
  1049, 893, 866, 700, 900, 1123, 944, 899, 828, 707`。
- **Cycle 5**（22:22:25 → 22:37:13，≈14m48s）：训练 9m23s（~ep40 早停，epoch 12–17s，
  GPU 竞争期偏慢）；`Test Acc 0.011542984464937798`（887 类）；top-k 3m47s（1005 候选）；
  候选 32132/32132；`Precision 1.0`、`Recall(Lit) 0.2688`、**inD 77.3%（新高）**；
  max/min cov-gain = 2.16 / −7.69；**新类 74 个**（累计 265，InD → 961，约占 443 的 59.8%）：
  `1063, 830, 1087, 755, 877, 1020, 1134, 1137, 1012, 1081, 1124, 1039, 705, 895, 1028, 1108,
  960, 862, 713, 774, 1054, 867, 795, 799, 715, 880, 1109, 922, 1088, 749, 1058, 853, 938,
  775, 1073, 889, 1079, 987, 954, 1084, 1015, 1122, 825, 884, 857, 1128, 787, 1090, 958, 991,
  1092, 845, 924, 1068, 864, 1030, 802, 1062, 1061, 882, 1023, 757, 983, 876, 1021, 1102,
  1071, 875, 1029, 911, 992, 932, 1096, 724`。
- **Cycle 6**（22:37:14 → 22:50:45，≈13m31s）：训练 8m（~ep35 早停）；
  `Test Acc 0.009350903441132466`（961 类）；top-k 3m44s（973 候选）/ 候选 31132/31132；
  `Precision 1.0`、`Recall(Lit) 0.2832`、**inD 86.7%（新高）**；max/min cov-gain = 6.52 / −29.11；
  **新类 48 个**（累计 313，InD → 1009，约占 443 的 70.7%）：
  `743, 762, 953, 906, 699, 696, 971, 982, 734, 1093, 868, 1064, 1094, 801, 1117, 827, 996, 966, 925, 1103, 1125,
  829, 986, 916, 709, 947, 706, 784, 1011, 1074, 977, 1038, 1121, 712, 1002, 767, 979, 1042, 736, 985, 905, 903,
  838, 863, 1100, 817, 710, 923`。
- **Cycle 7**（22:50:48 → 23:19:01，≈28m13s）：**长训练轮**——val acc 在 ep35 (0.00976) 与 ep55 (0.01010)
  两次创新高、patience 反复重置，**ep85 才早停**（训练 22m35s，往常 2.5 倍）；
  `Test Acc 0.013896915160020914`、**`Test F1 0.012724`（较历轮 ~0.0015 提升一个数量级）**、
  `Test Avg Acc 0.010551`（1009 类）；top-k 3m36s（942 候选）/ 候选 30132/30132；
  `Precision 1.0`、**`Recall(Lit) 0.3016`（破 0.30）**、**inD 88.7%**；
  Gain-Mean 1.085（Std 0.354，骤降）；max/min cov-gain = 6.51 / +1.89；**新类 38 个**（累计 351，InD → 1047，约占 443 的 79.2%）：
  `747, 854, 964, 998, 842, 1007, 748, 1056, 995, 783, 733, 758, 708, 907, 963, 1060, 915, 1024, 731, 1036, 810,
  777, 764, 808, 824, 896, 861, 1059, 913, 785, 1005, 927, 1066, 968, 1104, 807, 759, 778`。
- **Cycle 8**（23:19:03 → 23:51:31，≈32m28s）：训练 26m48s（ep80 早停，val acc 在 ep25/35/40/50 多次新高，ep50 峰值 0.01130）；
  `Test Acc 0.01843428297821403`、`Test F1 0.015975183958144554`、`Test Avg Acc 0.015165058936400981`（1047 类）；
  top-k 3m34s（911 候选）/ 候选 29132/29132；`Precision 1.0`、`Recall(Lit) 0.3213`、**inD 90.4%**；
  max/min cov-gain = 4.82 / +1.51；**新类 36 个**（累计 387，InD → 1083，约占 443 的 87.4%）：
  `914, 955, 1045, 933, 965, 798, 728, 771, 1085, 836, 815, 946, 975, 855, 766, 1022, 945, 793, 976, 821, 918, 812,
  948, 909, 843, 837, 1041, 1086, 951, 805, 943, 988, 832, 822, 738, 940`。
- **9 轮选择全部完成（cycles 0–8）**：**类发现全曲线**：1 → 17 → 49 → 46 → 78 → 74 → 48 → 38 → 36（累计 **387/443，87.4%**）；
  `Recall(Lit)` 0.172 → 0.195 → 0.216 → 0.236 → 0.2545 → 0.2688 → 0.2832 → 0.3016 → 0.3213；
  inD 58.7 → 59.9 → 63.4 → 68.2 → 69.3 → 77.3 → 86.7 → 88.7 → 90.4%；Precision 9 轮恒 1.0；
  `stats_file.csv` 现有 10 行数据（9 cycle + final）。
- 🏁 **最终训练（final model）完成（23:51:33 → 00:20:45，训练 29m12s）**：1083 类（696 inD + 387 发现），
  **100ep 跑满未触发早停**（val acc ep30→ep85 持续爬升 0.0139→0.01797，达峰后高位盘整至末轮 0.017223，patience 末值仅 2/5）；
  **最终 Test 指标（00:21:03，id_test）**：`Test Acc 0.028083657838409368`、`Test F1 0.023555263817590738`、
  `Test Avg Acc 0.022358257585501612`、`Val Avg Acc 0.013745610184372257`；
  相比 cycle 8（0.018434）**再提升 +52%**，≈ **32× 随机**（1/1139 ≈ 0.000878）。
- 🏁 **全实验收官（21:13:30 启动 → 2026-10-10 00:21:04 结束，总时长 ≈3h07m34s；exit=0，无 Traceback/ERROR）**：
  | 指标 | Cycle 0 起步 | Cycle 8 | Final model |
  |---|---|---|---|
  | Test Acc | 0.00626 | 0.01843 | **0.02808** |
  | Test F1 | ≈0.0008 | 0.01598 | **0.02356** |
  | Test Avg Acc | — | 0.01517 | **0.02236** |
  | 类数 | 697 | 1083 | 1083 |
  | 累计发现 | 1/443 | 387/443 (87.4%) | — |
  **产物清单**：`checkpoint_0..8.model`（逐轮模型，各 ~140MB）、`checkpoint.model`（最终模型）、
  `stats_file.csv`（10 行）、`log.txt`（1437 行）/ `console.log`、`config.resolved.yml`/`config.for_joda.yml`、`Figures/Values-0..8.pdf+pickle`（覆盖率曲线）。
  （2026-10-11：结果目录已更名 `exp1_joda_b60_s0_done/`；TensorBoard 日志仍在 `results/tf_board/exp1_joda_b60_s0/`。另：`tracking_stream.txt`=标量文本流 `Key-cycle::value`；`stat_statistics_N.csv`=每轮候选 OOD 打分表；`scenario_state/log.json`=状态快照。）
- 💡 **checkpoint 语义（源码 `pytorch_engine.py` L178-192 确认）**：训练循环内仅在 val 指标创新高时保存 `checkpoint.model`（最终训练为 ep85，val acc 0.017967）；
  `Training Done` 后若启用早停则 `load_model` **重新载入该最优 checkpoint 再跑 Test**——所以 log 中的 Test Acc/F1/Avg Acc 均为 **val 最优模型的测试结果**（各 cycle 同理）。
- ⚠️ **`stats_file.csv` 格式**（供后续解析）：10 行 × 7 列（9 个 cycle 行 + 1 个 final 行；final 行 `valued_unlabeled_data`/`selected_idx` 为空）；其中
  `loss`/`val_acc` 为 20 个评估点的**列表字符串**，`valued_unlabeled_data` = 全部候选的
  覆盖值列表（cycle 0 为 37132），`selected_idx` = 1000 个下标；`test_acc/test_f1/test_avg_acc`
  为标量。Python 解析需 `csv.field_size_limit(10**9)`；`awk -F','` 会因单元格内逗号错乱。

---

## 2.35 实验一解耦（协议 v0.3）与 Random 基线启动（2026-10-11）

- **协议瘦身解耦（v0.3）**：`protocol.md` 瘦身为"总览 + 公共数据/口径 + 指针"；全文存档 `protocols/archive_protocol_v0.2.md`；
  新增子协议：`protocols/p1a_discovery_no_ood.md`（无 O 发现线，主用）、`protocols/p1b_filter_with_ood.md`（有 O 过滤线 H1′，阻塞于 far-OOD 预检）。
- **校正**：原 §3.6 E1-3 行笔误（与 E1-10 重复）→ 已在 P1b 臂表修正（E1-3 = λoe 0.0 + 过滤关 = "不处理"）。
- **口径固化（代码级）**：`test_acc/f1` = 每轮按已提升类重建的 id_test 子集上的微平均（未发现类不进分母）；
  `avg_acc` = (已提升类/1139)×bal_acc ≈ 论文口径（未发现类=0）；Test 指标基于 val 最优 checkpoint；
  离线补算 `common/eval_offline.py`（全类 id_acc / ood_acc / gen_gap / worst_celltype）。
- **Random 基线启动**：`exp1_random_b60_s0`（同划分 B60_s0、seed 0、全套超参与 JODA 主跑一致），
  19:48 启动、19:49:30 进入 cycle 0 训练；GPU 与他人共享（liyuan 的 mediqa 任务占 75.6GB，剩 ~4GB），
  已加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，首测显存 ~1.9GB。
- **TensorBoard 启动**：`tensorboard --logdir results/tf_board --port 6006 --bind_all`（服务端 curl 自检 HTTP 200；**服务器环境需在 VS Code PORTS 面板转发 6006 后**用 http://localhost:6006 查看）。
- **静态总览图工具**：`scripts/plot_overview.py`（读 stats_file.csv + tracking_stream.txt → `results/_figs/overview_<run>.png` 4 联图，无需端口转发）；已生成 JODA 主跑版，Random 完成后同法生成。

## 2.36 Random 基线完成与 JODA 首对比（2026-10-11）

- **跑完**：`exp1_random_b60_s0`（保留原名，不加 `-done` 后缀；P1a 登记与 TF/图引用均用此名）。
  2026-10-11 19:48:04 → 22:40:40，**≈2h52m36s，exit=0，无 Traceback**；GPU 与 liyuan 任务共享（epoch 15–65s 波动）。
  final 训练 21:56:29→22:40:19（100 ep 跑满未早停；val 峰值 0.014758 @ ep80；≈43m49s；JODA 对照 29m12s）。
- **最终指标**（同预算 12,480，val 最优 checkpoint）：Test Acc **0.020828605290364878** / F1 **0.0187746910326148** / Avg Acc **0.01576358855250598**。
- **逐轮序列**（10 点 = cycle0..8 + final）：
  - `test_acc` = [0.006265, 0.008138, 0.008761, 0.011407, 0.010077, 0.010602, 0.010178, 0.017687, 0.016853, 0.020829]
  - `test_avg_acc` = [0.003946, 0.002198, 0.002730, 0.002393, 0.002550, 0.002779, 0.004511, 0.013250, 0.013425, 0.015764]
  - `test_f1` = [0.005610, 0.000975, 0.001700, 0.001342, 0.001381, 0.001558, 0.002829, 0.016036, 0.013167, 0.018775]
  - 累计发现（进入各轮）[0, 1, 14, 67, 141, 218, 287, 343, 390, 414]；每轮新增 [1, 13, 53, 74, 77, 69, 56, 47, 24]；末 **414/443 = 93.5%**（InD 1110 类）。
- **JODA vs Random 首对比**（同划分 B60_s0、同 seed 0、同预算 12,480）：

| 指标 | JODA | Random | 差（rel） |
|---|---|---|---|
| Test Avg Acc（主读数） | **0.022358** | 0.015764 | **+41.8%** |
| Test Acc | **0.028084** | 0.020829 | **+34.8%** |
| Test F1 | **0.023555** | 0.018775 | **+25.5%** |
| bal_acc（分解：全部已知类按类平均召回） | **0.02351** | 0.01617 | **+45.4%** |
| 已提升类平均召回（仅 D 类） | **0.01712** | 0.01019 | **+68.0%**（共有类 +54%） |
| 发现类数（末） | 387（87.4%） | **414（93.5%）** | Random +27 类 |
| 总耗时 | 3h07m34s | 2h52m36s | — |

  - **cycle 0 三指标逐位一致**（0.006265 / 0.003946 / 0.005610）→ 训练管线完全相同，cycle≥1 差异**全部来自选样器**。
  - **广度 vs 深度**：Random 发现更多类（全程领先，进第 8 轮前差距最大 +39），但 JODA 把已提升类"学得更深"（bal_acc +45.4%；提升类平均召回 +68%，共有类 +54%）；中段 cycle 6–7 Random 的 avg_acc 领先（0.00451 / 0.01325 vs 0.00226 / 0.01055），cycle 8 起 JODA 反超并在 final 拉开。
  - **final 增益放大**：cycle8→final，JODA avg_acc +47.4% rel vs Random +17.4% rel（acc：+52.3% vs +23.6%）→ 选样质量差异在最终模型上放大。
  - **inD share** 两 run 同型上升（Random 0.58→0.95，JODA 同型）：随已提升类增多，任何选样都更高比例命中"已知类"，属闭环结构效应，**不是**选择器偏好诊断量。
  - **A1 假设拆分**：质量维度 ✅（avg_acc JODA > Random）；"同预算发现更多"维度 ❌（本对局 Random 更多）→ 修正表述："无 O 场景下 JODA 的优势是'选得更精'而非'发现更广'"。
- **产物**：`results/_figs/overview_exp1_random_b60_s0.png`（同一工具）；对比图 `results/_figs/compare_JODA_vs_Random.png`（新脚本 `scripts/plot_compare.py --run "名=目录" ...`，后续臂直接续加）；TB 事件 `results/tf_board/exp1_random_b60_s0`。
- **注意**：单 seed（A1 定论需 seeds 1/2）；两 run 均未跑离线补算（`eval_offline.py`：全类 id_acc / ood_acc / gen_gap / worst_celltype）→ 下一优先。
- **对外实验报告（2026-10-11）**：`report_2026-10-11_phase1.md`（协议/划分/指标/参数来源/算法/结果/复现，供周报与合作者阅读；对应提交 `51e1ce2`）。

## 2.37 指标命名逻辑 · 发现动力学实测 · 公式修正与离线映射修复（2026-10-11 晚）

- **指标命名逻辑**（已整理进报告 §4.6）：三层结构 = 来源/环节前缀（Selection/Test/FinalTest/Acc/Cycle）+ 角色词（val=选模型那份=ood_val；test=汇报那份=id_test，名字不随 split 变）+ 口径词（acc/f1/avg_acc）；`Lit`=literature（已知类）；`inD` 口径随提升动态扩大。
- **Avg Acc 公式修正**：`(C_已知/1139) × bal_acc(全部 C_已知 个已知类)`（`ClassificationHandler.py:373`）；早前 "bal_acc 0.0658/0.0434"（错用 387/414 当分母）→ 正确：JODA bal 0.023514 / Random 0.016175（+45.4%）；提升类平均召回 0.017116 / 0.010188（+68.0%）。已同步修正报告/P1a/本文件/repo memory。
- **发现动力学实测**（新脚本 `scripts/analyze_discovery_dynamics.py`，产物 `results/_analysis/*_dynamics.csv`）：
  - 两跑 `selected_idx` 重放提升序列与 log **逐轮集合完全一致**；final checkpoint 逐类召回**逐位复现**官方 test_acc/avg_acc（0.028084/0.022358、0.020829/0.015764）→ 映射与口径闭环校验通过。
  - 池内 D 类图片数均匀（29–33，mean 32.9），与提升轮次**不相关**（spearman≈0）→ "晚发现=类稀有"不成立；93% 的类第 3 轮前已被首碰，但提升是阈值事件（首碰轮提升 ≈ 0%）→ Random 近似"抽签排队"。
  - JODA 尾部签名：未提升类 56 vs 29；3 个类到第 8–9 轮才首碰（Random 最晚第 6 轮）→ 能量选样系统性回避"最像已知类"的类。
  - 逐类召回随提升轮次下降（JODA .030→.004–.007；Random .012→.004）；机制=曝光轮数（10−轮次）+ 标注量（期末命中 10–12 vs 5.6–6.3）+ 可分离性。
  - 共有类（363）公平对比：JODA 0.01741 vs Random 0.01129（+54%）；JODA 独有 24 类召回 0.0127，Random 独有 51 类仅 0.0024（"虚胖"广度）。
- **eval_offline 映射 bug 修复**：此前 `pred==label` 直比对所有提升类会算错（`set_map` 规则：输出索引=ind_classes 追加顺序）；现从 log 提升记录重建逐轮映射（scenario_log 长度交叉验证），无提升记录按 standard 场景处理；修复后 id 侧可逐位复现 JODA 报数（待跑全量离线补算）。
- **能量回避假设验证**（新脚本 `scripts/analyze_energy_avoidance.py`，双探针）：cycle-0 探针（两跑同模型、无混淆）下 `spearman(energy, JODA 首触轮) = −0.335`（Random −0.139，≈2.4×弱）；cycle-8 探针（JODA 组内）未发现 56 类平均能量 **7.04 vs 其余 7.97**（MWU p=1e-9；52% 在低能量 Q1，其余类仅 21%）；JODA 三组（首触1-2/8-9/未发现）能量 7.88/7.07/7.04——晚+未发现组显著更低。**归因修正：主因=主得分中能量项(−logsumexp)+dsa margin（§6.3），类平衡仅二阶调制**；效应形式=小幅倾斜+阈值排队放大；跨跑对比受训练历史混淆不作证据。产物 `results/_analysis/energy_probe_checkpoint_{0,8}.csv`。
- 待办：Random 跑完登记 P1a 表；Ent/CoreSet/Badge/LfOSA 基线排队；各 run 完成后补离线评估（含 gen_gap）。

---

## 2.38 ResNet-50 复验前的口径对齐：WILDS 官方参照 · 分组语义 · P1a 过滤从未生效（2026-10-26）

> 背景：计划用 **ResNet-50** 复验 RxRx1 上的 JODA 效果（WILDS 基准骨干是 50，本地此前用 18）。
> 本节的四项都是**会影响结果解读**的口径事实，全部已在代码/源码中找到出处。
> 正式检查报告：`report_2026-10-26_phase1_check.md`。

### 2.38.1 WILDS 官方 `'rxrx1'` 配置（权威参照，逐字）

出处：`wilds/examples/configs/datasets.py:400`

```python
'rxrx1': {
    'split_scheme': 'official',
    'model': 'resnet50', 'model_kwargs': {'pretrained': True},
    'transform': 'rxrx1', 'target_resolution': (256, 256),
    'loss_function': 'cross_entropy',
    'groupby_fields': ['experiment'],
    'val_metric': 'acc_avg',
    'optimizer': 'Adam', 'optimizer_kwargs': {},
    'scheduler': 'cosine_schedule_with_warmup',
    'scheduler_kwargs': {'num_warmup_steps': 5415},
    'batch_size': 72, 'lr': 1e-3, 'weight_decay': 1e-5,
    'n_groups_per_batch': 9,
    'coral_penalty_weight': 0.1, 'irm_lambda': 1.0,
    'n_epochs': 90,
    'process_outputs_function': 'multiclass_logits_to_pred',
}
```

与我们的差异只在 **batch(72 vs 32) / scheduler(cosine+warmup vs poly) / epochs(90 vs 100+早停)**；
`lr=1e-3`、`wd=1e-5`、Adam、256×256、预训练、**逐图标准化 + rot90 + hflip 全部一致**
（官方变换见 `wilds/examples/transforms.py:126` 的 `initialize_rxrx1_transform`）。

### 2.38.2 【坑】`acc_avg` 是 pooled，不是"各组平均"

**症状**：以为自己报告的 `acc_avg_celltype` 能和 WILDS 论文的 `acc_avg` 直接比。
**原因**（`wilds/wilds/common/metrics/metric.py`）：

```python
def _compute(...):            return element_wise_metrics.mean()   # ← _avg = pooled 微平均
@property
def agg_metric_field(self):   return f'{self.name}_avg'
def _compute_group_wise(...):
    group_metrics, counts = avg_over_groups(...)                  # ← 只有 worst 用分组
    worst_group_metric = self.worst(group_metrics[counts > 0])
```

即 `acc_avg` = 全体样本微平均；`acc_worst` 才用到分组。
**解法**：`eval_offline.compute_metrics` 已拆成三个名字，互不混淆：

| 键 | 语义 | 可与 WILDS 对表？ |
|---|---|---|
| `acc` / `acc_pooled` | 全体样本微平均 | ✅ 即官方 `acc_avg` |
| `acc_avg_exp` | 各 experiment 准确率的算术平均（组织等权） | ❌ 不同聚合 |
| `acc_worst_exp` | 最差 experiment | ✅ 即官方 `acc_worst` |
| `acc_avg_celltype` / `acc_worst_celltype` | 按 4 个细胞系分组 | ❌ 分组维度不同 |

**教训**：下游引用官方指标名之前，一定回源码看 `agg_metric_field` 到底聚合了什么。

### 2.38.3 分组维度：`cell_type`(4) vs `experiment`(33/4/14)

实测（`metadata.csv`）：

| split | 图像数 | cell_type 数 | experiment 数 |
|---|---|---|---|
| pool (`train∩site1`) | 40,612 | 4 | 33 |
| id_test (`train∩site2`) | 40,612 | 4 | 33 |
| ood_val (`val`) | 9,854 | 4 | 4 |
| ood_test (`test`) | 34,432 | 4 | 14 |

`ood_test` 的 14 个批次按细胞系分布：HEPG2 3 / HUVEC 7 / RPE 3 / U2OS 1 —— **每个 experiment 只属于一个 cell_type**。
所以按 `cell_type` 分组会把 14 个批次压成 4 个桶（HUVEC 一桶塞 7 个批次），而 RxRx1 的核心难点正是批次效应 → **必须补 `experiment` 分组**（已完成）。

### 2.38.4 【关键】P1a 里 JODA 的 energy 过滤**全程未生效**

**因果链**（`Joda_logic.py:169-183`）：

```python
ood_stats = (all_statistics[:, 6] == 2).float()      # 正类 = far-OOD(label<0)
if torch.unique(ood_stats).numel() < 2:
    self.optimal_threshold = None; return            # → 过滤被跳过
```
其中 `ood_stats = (label < 0)*2 + (label >= num_class)`。

P1a 的池里**没有任何 label<0 的样本**（协议规定"不掺 far-OOD"）→ `ood_stats` 恒为 `{0,1}`
→ **每一轮** `optimal_threshold=None` → `get_ind_candidate_mask` 直接放行。

**影响**：
- P1a 的 JODA vs Random 差异只能归因于 **OE 表示 + SISOMe 选样 + 类平衡**，**不含过滤**；
- §2.37 里"JODA 的优势是选得更精""能量回避"等结论，同样应限定在**选择策略**范围内；
- 过滤的收益/风险由 **P1b** 负责（这正是 v0.3 分线的理由）。

**与冒烟的区别**：10-04 冒烟里出现 `Optimal threshold`，是因为冒烟配置**掺了噪声 far-OOD**。

**待确认**：H100 上 P1a 全量 `log.txt` 中 `Optimal threshold` 是否一次都没出现、`OOD threshold omitted` 是否每轮都出现。若成立，P1a 报告需加限定语。

### 2.38.5 本轮代码改动（皆 CPU 可验证）

| 文件 | 改动 |
|---|---|
| `common/eval_offline.py` | ① `compute_metrics(experiments=)` → `acc_avg_exp`/`acc_worst_exp`/`acc_exp_*`/`n_experiments`；② 显式 `acc_pooled` 别名；③ `per_class_recall()` + `recall_summary()`（逐类召回长表 + 中位/p10/p90/零召回数）；④ `build_model` 支持 `Resnet50FL`；⑤ 修 `--out` 在仓库外时 `relative_to` 抛错 |
| `exp1_osal/scripts/run.py` | tag 加入骨干短标识 `_model_tag()`（`Resnet18FL→r18fl`、`Resnet50FL→r50fl`），修复 18/50 撞同名目录（2026-10-20 已实际发生） |
| `exp/rxrx1/README.md` | 实验索引更新（exp1 → v0.3 / P1a 完成 / P1b 阻塞），新增 `diag_supervised` 规划行 |
| `scripts/check_model.py` | 🆕 模型自检（头结构 / `embDim` / stage 尺寸 / `layer_selection` 命中 / `sigmoids` 覆盖），`Resnet18FL` 与 `Resnet50FL` 均通过 |

**tag 命名变更**（历史兼容）：

| 时期 | tag 形式 | 例 |
|---|---|---|
| 历史（ResNet-18） | `exp1_<method>_<scheme>_s<seed>` | `exp1_joda_b60_s0`、`exp1_random_b60_s0` |
| 现在（含骨干） | `exp1_<method>_<scheme>_<model>_s<seed>` | `exp1_joda_b60_r50fl_s0` |

**逐类召回的实际价值示例**（冒烟 cycle 0, id_test）：10 个类里 **8 个召回为 0**，第 0/1 类召回 0.571/0.893
→ `balanced_acc` 会把这种**双峰**抹成"均匀地差"，只有逐类分布能看出来。

### 2.38.6 ResNet-50 接入现状（2026-10-20 完成，待提交）

| 文件 | 改动 |
|---|---|
| `torchResnet.py` | 新增 `ResNet50FL`（Bottleneck[3,4,6,3] + `only_features` + `LinearHead(2048)`）；`_resnet` 按 arch 设 `embDim`（50→2048，18/34 不变；修 BADGE 静默错位的隐患） |
| `model_utils.py` | 工厂新增 `Resnet50FL` |
| `rxrx1_dataset.py` | `feature_sizes` 补 `Resnet50FL` 键 |

自检结果：18FL 11.7M / pooled 512 / SA 960 维；50FL 25.6M / pooled 2048 / SA 3840 维；
**两者 `layer_selection` 命中的层键名完全一致**（`AdaptiveAvgPool2d-1, Sequential-1/2/3`）→ 现有 `sigmoids` 可复用。
GPU 冒烟 `exit=0`（1m59s）；全量首跑因 GPU 被他人 97% 占用（40.8 s/epoch）而按用户要求中止。

---

## 2.39 DINOv3 接入与 JodaLite（去 NAC）实现（2026-12-03 / 12-06）

### 2.39.1 为什么换 DINOv3，以及为什么必须去掉 NAC

用户决定阶段一改用 **DINOv3** 作为 backbone（替代 ResNet-18/50），理由是 ResNet18
那次的绝对准确率只有 2%，无法支撑「JODA 是否有效」的结论。

但 NAC（Neuron Activation Coverage）在 ViT 上**跑不通**，且失效方式很隐蔽：

| 前提 | CNN 上成立 | ViT 上实际 |
|---|---|---|
| `layer_selection` 硬编码 | `AdaptiveAvgPool2d-1` + `Sequential-1/2/3` + `Linear-1` | **一个都不存在**（ViT 有 49 个 `Linear`，`Linear-1` 是首个 block 的 qkv，不是分类头） |
| `if len(output.size()) == 4` 才做增强 | Conv 输出是 4D | ViT 中间层是 3D `(N, tokens, D)`，**全部跳过**增强 |
| `sig_alpha` 按 `dataset` 查表 | 只认 cifar10/100/imagenet | 其它字符串 → `NameError` |

**关键**：`get_layer_output_nac` **不会抛错**——硬编码名单里的 `Linear-1` 恰好命中
了 ViT 的某个 Linear，函数正常返回一个只含 `Linear-*` 的字典。真正的崩溃发生在
消费端 `SisomLogic.calculate`：

```python
if "Linear" in layer_name and self.use_nac:
    continue          # 全部被跳过
SA_batch = torch.cat(SA_batch, 1)   # → torch.cat([]) 报错
```

这条路径已写进 `check_model.py` 的 DINOv3 分支作为**断言**（断言「可用非 Linear
层数为 0」，而不是断言抛异常）。

### 2.39.2 JodaLite 的定义（命名纪律）

`JodaLite` = JODA 去掉 NAC 特征增强，**只保留**：

* energy ``E(x) = -logsumexp(logits)``（与 `get_energy_score` 一致）
* energy 上的 Youden-J 最优阈值过滤（同 `estimate_ood_threshold`，`sep_metric="energy"`）
* Eq.(4) 类平衡（同 `apply_class_balance`）

与论文 Eq.3 的唯一差异是选择分数里没有 ``Q`` 项：

$$\hat m(x)=\min(m_{avg},1)E(x)+\max(1-m_{avg},0)Q(x)$$

⚠️ **报告与图注中必须写作 `JodaLite`，不得与 `Joda` 混称。** 这不是原版 JODA。

实现：`JODA/src/joda_al/Selection_Methods/Coverage_Based_Methods/energy_balance.py`
（`EnergyBalanceQuery`，keywords = `["JodaLite", "EnergyBalance"]`）。
放在 JODA 包路径下是为了被 `SelectionMethodFactor` 的 `pkgutil` 自动发现。

### 2.39.3 DINOv3 接入细节

* 变体：`DinoV3S/B/L` → `vit_{small,base,large}_patch16_dinov3.lvd1689m`
* **patch = 16**（DINOv2 是 14）；RxRx1 的 256**正好整除**，无需 resize
* 权重缓存：`/data/yuxuan/models/hf_cache`（`dinov3._ensure_cache()` 在未设置
  `HF_HOME` 时自动指向；已实测 ViT-B 328 MB）
* 依赖：`timm>=1.0.31`（原 0.9.2 无 DINOv3）。**副作用**：`segmentation-models-pytorch
  0.3.3` 声明 `timm==0.9.2` 冲突，但 JODA 只在 `SemanticSegmentation/loss_functions.py`
  用 SMP 的 losses（不涉及其 timm encoder），分类链路不受影响
* `forward` 返回 `(logits, features, [4 个 (N,D,16,16)])`，与 ResNet 家族同构
* 冻结时重写 `train()`：强制 backbone 保持 `eval`，避免 DropPath 造成特征抖动
* `embDim` = 768（B）/ 384（S）/ 1024（L）

### 2.39.4 验证矩阵（全部 CPU）

| 项 | 结果 |
|---|---|
| `compileall` 全部改动文件 | ✅ |
| `check_model.py --model DinoV3B` | ✅ exit=0（含冻结断言、patch 整除、单尺度 16×16、NAC 不可用） |
| `check_model.py --model Resnet18FL` | ✅ exit=0（无回归） |
| `SelectionMethodFactor` 发现 `JodaLite` | ✅ `EnergyBalanceQuery` |
| 选择器行为（假模型 4 个用例） | ✅ 无 OOD→不过滤；有 OOD→拟合阈值；类平衡生效；索引映射正确 |
| `run.py --smoke --method {JodaLite,Random} --dry-run` | ✅ tag = `exp1_{jodalite,random}_smoke_dv3b_s0` |
| **端到端 CPU 冒烟**（cycles=1, epochs=1, q=10, batch=4） | ✅ exit=0；`[JodaLite] selected 10/10`；inD 0.8 / nearOOD 0.2；Precision 1.0 |

### 2.39.5 尚未做的

* 未在 GPU 上跑任何正式实验（等算力，需用户确认）。
* 原版 `Joda`（带 NAC）在 DINOv3 上仍不可用；若将来要跑「忠实移植」臂，需要
  给 ViT 写 NAM 适配（3D→2D、补 `sig_alpha`、扩 `layer_size_dict`），见 §2.38 的
  讨论结论。
