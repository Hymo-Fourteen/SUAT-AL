# 实验二 · AI 维护区（全量记录 / 坑点 / 实现细节 / 可复用清单）

> 本文件是**给 AI 与后续实现者看的全量记录**：实测数据、框架内部契约、踩过的坑、
> 可复用的现成能力。**结论性、给人看的规范协议在 [`protocol.md`](protocol.md)。**
>
> 约定：本节内容凡标「实测」的都有命令与原始输出支撑，不是推测。

---

## 1. 相对实验一的关键实体

| | 实验一 | 实验二 |
|---|---|---|
| 类别角色 | I / D / O 三族 | **纯 I**（无 D、无 O） |
| 划分方案 | `smoke` / `B60` / `B50` / `A60` | **`pure` / `pure_smoke`**（本次新增） |
| `eval_split` | `id_test` | **`ood_test`**（主指标口径不同！） |
| 模型 | `Resnet18T`（待复核） | **`Resnet18FL`**（见 §4） |

---

## 2. 数据事实（实测，load-bearing）

### 2.1 规模与划分

| 项目 | 值 |
|---|---|
| site 级样本总数 | **125,510**（`metadata.csv` 125,510 行；7.2 GB） |
| 类别数 | **1,139**（`sirna_id` 0–1138 连续） |
| 类别构成 | 1,108 treatment + 30 positive control(1108–1137) + 1 negative control/EMPTY(1138) |
| experiment 数 | 51；每实验覆盖 1121–1139 类（≈全类） |
| cell_type | HUVEC / RPE / HEPG2 / U2OS |

| split | 样本 | experiment | 备注 |
|---|---|---|---|
| `train`(site1) | 40,612 | 33 | AL 池 |
| `id_test`(`train` & site2) | 40,612 | 33（同 train） | 同分布测试 |
| `val` | 9,854 | 4 | 域偏移验证 |
| `test` | 34,432 | 14 | 域偏移测试 |

**实测 `train ∩ val = train ∩ test = ∅`**（实验零重叠）——这是域偏移的来源。
`metadata.csv` 的 `dataset` 列**只有** train/val/test，`id_test` 必须自行派生。

### 2.2 池内每类样本数（决定预算的硬约束）

`train(site1)`：**min 29 / mean 35.7 / median 33 / max 153**。

- 1,108 个 treatment 类几乎均匀：**31–33 张/类**；
- 31 个 control 类：131–153 张/类（约 4× 过采样）。

> 🔴 因此「每类 ≥ 50 张」不可能达成；query 与轮数必须按池规模等比重设。
> 本实验取 1 张/类初始、1,139/轮、9 轮 → 终点 10,251（池的 25%）。

### 2.3 单 cell_type 池太小（已排除的设计）

| cell_type | train(site1) | 每类均值 |
|---|---|---|
| HUVEC | 19,671 | 17.3 |
| RPE | 8,623 | 7.6 |
| HEPG2 | 8,622 | 7.6 |
| U2OS | **3,696** | **3.2** |

→ 「单 cell_type 作 InD、其余作 far-OOD」样本量不足；`acc_worst_celltype`
的短板就是 U2OS。

### 2.4 图像统计（1000 张抽样，0–1 尺度）

| 指标 | R | G | B |
|---|---|---|---|
| 全局 mean | 0.0221 | 0.0626 | 0.0395 |
| 全局 std | 0.0461 | 0.0643 | 0.0378 |
| **逐图 mean 的标准差** | **0.0300** | **0.0350** | **0.0285** |

**两个关键事实**：

1. 图像极暗，全局均值仅 ImageNet（0.485/0.456/0.406）的 **5–13%**；
2. **逐图 mean 的标准差（0.030）大于全局均值本身（0.022）**
   ⇒ batch effect 直接体现为整体亮度/对比度漂移。

⇒ **必须用逐图实例标准化**，且它作用于整张图而非 batch。

**线性探针实测（1139 样本 1/类 → 3000 张 ID 测试）的预处理排序**：

| 预处理 | avgpool 512d | fc 1000d |
|---|---|---|
| **instance（逐图标准化）** | **0.0043（4.9× 随机）** | 0.0043 |
| imagenet | 0.0023 | 0.0027 |
| global（本数据集常数） | 0.0010 | 0.0013 |
| none | 0.0010 | 0.0010 |

随机基线 `1/1139 = 0.00088`。**instance 是最优的**，验证了设计选择。

---

## 3. 实现细节与框架契约

### 3.1 `common/rxrx1_dataset.py::load_rxrx1` 的硬契约（**必须遵守**）

| 契约 | 说明 |
|---|---|
| `data_config.split_file` 必填 | loader 从冻结的划分文件读取类角色与初始标注集 |
| `ind_classes` 必须等于 `list(range(I))` | 否则 `apply_open_set_modifications` 里 near 类会错位。**真实 sirna_id 写在划分文件里，不写在这里** |
| `unlabeled_idx` 返回 `[flat_list]`（**list-of-lists**） | JODA 的 `DatasetScenarioConverter.convert_task_to_pool_dataset` 执行 `list(itertools.chain(*unlabeled_idcs))`；**返回扁平 `list[int]` 会抛 `TypeError: 'int' object is not iterable`** |
| 池的**前 `L0` 个位置**必须是初始标注集 | 因此 `label_idx = range(L0)` |
| 池标签空间 | InD → `0..I-1`；Discovery → `I..`；far-OOD → `-1` |
| `dataset["name"]` 必须是 **`"rxrx1-ta"`** | `dataset_comb_name` 会拼成 `"rxrx1-ta-ta"`，靠**最长前缀匹配**命中 `trans_map["rxrx1-ta"]`。用裸 `"rxrx1"` 会拼成 `"rxrx1-standard"`，**匹配不到任何变换**（实测已验证） |

### 3.2 变换为什么长这样

JODA 的组合顺序是 **`train_tf(eval_tf(img))`**（`TransformSubset` 包在
`TransformDataset` 外面），而 eval 变换包裹的是**整个池**（含未标注部分，
`get_unlabeled_pool_loader` 直接吃 `self.pool`）。

⇒ 因此：
- **eval 变换 = `InstanceStandardize()`**：直接把 PIL 变成「已标准化的 tensor」，
  这就是为什么它能同时当「ToTensor」用；
- **train 变换 = `Rotate90 + RandomHorizontalFlip`**：拿到的已是标准化张量，
  **必须 tensor-safe 且不能含 `ToTensor`**，否则会标准化两次；
- 90° 整数倍旋转与水平翻转是纯像素置换，先标准化再增强 ≡ 先增强再标准化。

### 3.3 本实验新增的两个能力（改动点）

| 文件 | 改动 | 为什么 |
|---|---|---|
| `common/splits.py` | 新增 `pure` / `pure_smoke` 方案；放宽「必须有 Discovery 类」的断言 | 实验二无 D 类 |
| `common/rxrx1_dataset.py` | ① 新增 `eval_split`（`id_test` / `ood_test`）；② 新增 `split_records()` 供离线评测复用；③ 放宽 `far_classes` 校验（无 far-OOD 时允许 `[]`） | 实验二主指标在 `ood_test`；`far_classes` 无意义 |

> 三处改动都是**向后兼容**的：实验一的 `eval_split` 默认仍是 `id_test`，
> `far_ood` 非空时校验逻辑与原来完全一致。

### 3.4 配置路径约定（**跨机器可移植**）

远程原始配置写的是 `/home/yuxuan/my_project/SUAT-AL/...` 这类**机器绝对路径**，
换机器就失效（本工作区的 `/home/yuxuan` 不存在）。

⇒ 本实验的约定：
- `configs/` 里**不写死绝对路径**；
- 统一由 `scripts/run.py` 解析并写出**解析后的完整配置**到
  `results/<tag>/config.resolved.yml`（保证「配置 → 结果」可追溯）。

### 3.5 `run.py` 的两个必需行为（否则跑不起来）

1. **cwd 必须是 `JODA/`**：`torchResnet._resnet` 用
   `load_state_dict_from_url(..., model_dir="../Model_Weights")` 这个**相对路径**
   找 ImageNet 权重 → 从 `JODA/` 启动才能命中 `<repo>/Model_Weights/`。
2. **`ind_classes` 由划分文件派生**：1,139 个类写进 YAML 会是一行巨型列表
   且容易与冻结划分不一致；`run.py` 从 `split["class_roles"]` 读取后注入。

---

## 4. ⚠️ 最大坑点：`Resnet18T` 的头部在少样本下无法收敛

### 4.1 现象

冒烟测试（`Resnet18T`，1139 样本 / 1 类 1 张 / 2 epoch）：
- `test_acc = 0.0813%`，**低于随机水平** `1/1139 = 0.0878%`；
- `train_loss` 收敛到 `7.0387 = ln(1139)`，即只学到「输出均匀分布」。

### 4.2 诊断过程（逐项排除）

| 假设 | 验证方法 | 结论 |
|---|---|---|
| ImageNet 归一化不对 | 线性探针比 4 种预处理 | ❌ 否定（instance 最优，§2.4） |
| 数据退化 / 标签错 | 可视化网格图 + metadata 一致性核查 | ❌ 否定（细胞结构清晰、标注自洽） |
| BN running stats 未收敛 | 同模型 `train()` vs `eval()` 前向对比 | ❌ 否定（0.148 vs 0.164） |
| 特征无判别性 | 冻结特征 + LogisticRegression | ❌ 否定（**train acc = 1.0**，可线性分开） |
| 任务太难 | 8 类 × 16 张也无法过拟合 | ⚠️ 部分成立，但不能解释 128 张记不住 |
| **JODA 的头部设计** | 同 backbone 只换头部做 A/B | ✅ **确认** |

### 4.3 决定性 A/B（8 类 × 16 张 = 128 张，baseline acc = 0.125）

| 模型 | 头部结构 | train_acc |
|---|---|---|
| `Resnet18T` | MLP 接 **1000d ImageNet logits**，3× dropout(0.3) | **0.28** ❌ |
| `ResNet18F` | MLP 接 **512d avgpool 特征**，3× dropout(0.3) | **0.17** ❌ |
| torchvision 原生 | `nn.Linear(512, C)` 单层线性 | **1.00** ✅ |
| **`Resnet18FL`（新增）** | `LinearHead(512→C)` 单层线性 | **1.00** ✅ |

**三者 backbone 完全相同**（都是 torchvision 风格 ResNet18 + 同样的实例标准化输入），
**唯一差别是头部**。

根因：`torchResnet.ClassificationHead` 固定为
`Linear(in,256) → ReLU → Linear(256,128) → ReLU → Linear(128,C)`，**每层前都有
`F.dropout(p=0.3)`**。在「初始集 1 张/类」这种必须靠记住少量样本的场景，
正则过强；再叠加 head 输入是 1000 维 ImageNet logits（跨样本 std 仅 0.0946，
信息被压缩），导致无法收敛。

> ⚠️ 这与远程 `notes.md`（实验一）记录的 `ClassificationHead` 缺 `out_features`
> 的 **AttributeError** 是**两个不同的 bug**，那个修好了，这个不会暴露。

### 4.4 修复

`torchResnet.py` 新增 `LinearHead` + `ResNet18FL`，`models/classification/model_utils.py`
的 `classification_model_factory` 增加 `Resnet18FL` 分支，
`load_classification_dataset.py::set_feature_size` 增加对应键
（该系列命名作者本就预留了 `Resnet18F`）。全部为**新增**，不改既有行为。

**`Resnet18FL` 的逐 epoch 曲线与 torchvision 原生实现完全一致**
（ep10 0.7422 / ep20 0.7188 / ep30 0.3984 / ep39 1.0000，数字逐一相同）。

> 🔔 **需同步复核实验一**：`exp1_osal/configs/exp1_smoke.yml` 用的是
> `model: Resnet18T`，会撞上同一个问题。

---

## 5. 其他已发现的坑

| # | 坑 | 后果 | 处理 |
|---|---|---|---|
| 1 | `unlabeled_idcs` 返回扁平 list | **崩溃**（`chain(*flat)` 把 int 当可迭代） | loader 返回 `[flat]`（list-of-lists） |
| 2 | `TransformSubset(TransformDataset(pool, eval_tf), idx, train_tf)` 是**顺序叠加** | train 变换若含 `ToTensor`/标准化 → 标准化两次 | train 变换只做 tensor-safe 增强 |
| 3 | 用裸 `dataset: rxrx1` | 拼成 `"rxrx1-standard"`，**匹配不到任何变换** | 必须用 `"rxrx1-ta"` |
| 4 | `stats_file.csv` **每轮重复写表头** | `pd.read_csv` 把表头当数据行，行数/索引全错 | 读时过滤 `test_acc == 'test_acc'` 的行 |
| 5 | `checkpoint.model` 与每轮文件的对应关系 | 漏掉曲线最后一个点 | `verbosity > 2` 才有 `checkpoint_<c>.model`；`checkpoint.model` 对应最终轮 |
| 6 | `save_model` 的调用条件 | `early_stopping` 启用时只在 val 改善时保存 | `pytorch_engine.py` 在 `early_stopping` **不在** `EARLY_STOPPING_METRICS` 时会补一次 `save_model` |
| 7 | 失败时 `os.rename` 到 `-failed` | 目录非空时报 `OSError`，**掩盖真实错误** | 重跑前 `rm -rf` 目标实验目录 |
| 8 | JODA 的 `cosine` 硬编码 `T_max=200` 且每 epoch step | 30 epoch 下 LR 几乎不衰减 | 改用 `MultiStep` + milestones |
| 9 | `eval_frequencey` 触发时会**同时评估训练集与验证集** | I/O 翻倍 | 正式配置用 5，不要太小 |
| 10 | 离线评估若固定按 `Resnet18T` 建模型 | `Resnet18FL` 的 checkpoint 会**静默加载失败得到随机模型** | `common/eval_offline.py` 从 `arg_config.json` 读回 `model` 名重建，并对「缺失键过半」显式报错 |
| 11 | **`/dev/shm` 只有 2.0 GB**，DataLoader worker 靠它传 batch | `workers=8` + `batch=64` 时（786 KB/样本 → 50 MB/批 × 8 workers × prefetch 2 = 786 MB/loader；**训练+验证两个 loader** 合计 ≈1.6 GB）几轮后耗尽 → **`Bus error` 杀死 worker** | `batch_size` 必须 **≤32**（占用减半到 ≈0.8 GB）。冒烟默认 `workers=0`（单进程不走共享内存）所以从不暴露此问题 |
| 12 | 想绕开 #11 改用 torch 的 `file_system` 共享策略 | **更糟**：该策略把共享张量写成**根目录**下的 `/torch_<pid>_*`，而容器里 `/` **不可写**（`Permission denied`）→ `unable to write to file </torch_...>: No space left on device` | 本机此路不通，只能靠调 `batch_size`。同理 `TMPDIR` 也无效（路径写死在 `/`） |
| 13 | 用扫描 `/dev/shm` 目录来测共享内存占用 | **测不到**：本机 torch 用 `memfd_create`，对象不出现在 `/dev/shm` 里，`os.scandir` 求和恒等于基线值 → 会得出「合成数据没事」的**错误结论** | 判断依据要用「失败/成功的边界」+ 进程 RSS，而不是扫目录 |

### 5.1 结果被误记为别的方法（`method_type` 被默认值遮蔽）

**现象**：`arg_config.json` 里记录 `"method_type": "lloss"`，但实际跑的是 Random。

**根因**：`training_config.method_type` 的默认值是 `"lloss"`
（`Config/config_dataclass.py:143`）。训练循环把两张表合并：

```python
full_config = config.experiment_config.copy()   # method_type = "Random"
full_config.update(config.training_config)      # ← 被 "lloss" 覆盖
write_json(experiment_path, "arg_config.json", full_config2)
```

（`start_active_learning.py:59-65`）

**关键澄清**：**真实派发读的是 `experiment_config["method_type"]`**，
共 3 处：`active_learning_cycles/AbstractCycles.py:62`、
`model_operations/pytorch/pytorch_engine.py:59` 与 `:228`。
所以**方法本身是跑对的**，错的只是落盘的记录 —— 但这足以让结果
**不可复现/被误归因**。

**处理**：`run.py` 把 `method_type` **同时写进** `experiment_config` 与
`training_config`，使合并视图与记录一致（已在 `arg_config.json` 上验收）。


---

## 6. 可复用清单

| 文件 | 作用 | 备注 |
|---|---|---|
| `common/rxrx1_dataset.py` | 数据集 + 池构造 + `split_records()` | 不 import joda_al |
| `common/splits.py` | 类角色划分 + 冻结划分文件 | `pure*` 为实验二新增 |
| `common/transforms.py` | `InstanceStandardize` / `Rotate90` | — |
| `common/eval_offline.py` | 在 checkpoint 上补算 `acc_id`/`acc_ood`/`worst_celltype`/`f1_macro` | 多实验共用 |
| `common/memmap.py` | 预转 24.7 GB uint8 memmap + 校验 | **尚未接入 loader**，见 §7 |
| `common/explore.py` | 数据探索（11 个维度） | 产出 `diagnostics/rxrx1_stats.json` |
| `common/benchmark.py` | I/O 与 GPU 吞吐基准 | — |
| `common/fetch_weights.py` | 离线获取 ImageNet ResNet18 权重 | 内网环境用，见 §8 |
| `common/diagnostics/*` | `Resnet18T` 收敛缺陷的完整诊断脚本 | 复现 §4 用 |

---

## 7. 性能：I/O 是唯一瓶颈（**待办**）

实测（本机）：

```
单进程解码 256×256 PNG : 22 img/s        ← 当前 loader 就是这个路径
8 workers 直读 PNG      : ~385 img/s
memmap（8 workers）     : ~1245 img/s    ← 3.2× 加速
GPU resnet18 @256 训练  : 3475 img/s
```

`common/memmap.py` 已实现缓存构建（125,510 张 → 24.68 GB，32 进程 388 s，
逐像素校验 200/200 一致），但**当前 loader 仍直接解码 PNG**。

正式实验规模下（9 轮 × 30 epoch，累计约 150 万 image-epoch）I/O 会成为主耗时，
**建议按 protocol.md §7 D1 把 memmap 接入 `RxRx1ImageListDataset`**
（改动很小：`__getitem__` 里优先走 memmap，按索引取值后 `Image.fromarray`）。

---

## 8. 环境与依赖（实测）

| 项 | 值 |
|---|---|
| conda env | `joda`（Python 3.10.20） |
| torch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| GPU | NVIDIA H100 80GB HBM3（**共享机器，需确认空闲**）|
| ImageNet 权重 | `<repo>/Model_Weights/resnet18-f37072fd.pth`（官方 torchvision，md5 `e0b1c919…`） |

**离线权重获取的教训**：本机曾**无外网**（`download.pytorch.org` 超时），
timm/torchvision 镜像全 404，最终从 **ModelScope**（`timm/resnet18.a1_in1k`）
取到与 torchvision **122 键零差异**的权重。现已换成官方文件。
脚本见 `common/fetch_weights.py`。

---

## 9. 环境验证结果（2026-10-09）

```bash
# 1) 远程代码在本工作区可用
PYTHONPATH=src python -c "...load_classification_dataset('rxrx1-ta', smoke_s0...)"
#   → pool=530 label=12 val=80 test=330 num_classes=10；pool[0] 为标准化 tensor ✅

# 2) exp2 划分 + eval_split=ood_test
#   pure_smoke_s0: pool=792   label=120 unlabeled=672 val=192 test(ood_test)=672   n_classes=24 ✅
#   pure_s0:       pool=40612 label=1139 unlabeled=39473 val=9854 test(ood_test)=34432 n_classes=1139 ✅

# 3) Random 冒烟（GPU，1m05s，EXIT=0，0 Traceback）
python exp/rxrx1/exp2_domain_shift/scripts/run.py --smoke --method Random --num-workers 8
#   cycle0 test_acc 0.0804 → cycle1 0.1354（随机基线 1/24=0.0417）→ 学习正常 ✅
#   产物：checkpoint_0/1.model + checkpoint.model + stats_file.csv + config.resolved.yml ✅

# 4) 离线评测交叉校验
python exp/rxrx1/common/eval_offline.py --exp .../exp2_random_smoke_s0
#   joda_test_acc 与离线 ood_acc 逐轮完全一致 (0.0804/0.1354/0.0804) ✅
#   同时得到 id_acc / gen_gap / worst_celltype / f1_macro ✅
```

### 9.1 正式实验（seed 0）首次启动 —— 踩坑与验收

首次以正式参数启动**连续失败两次**，定位过程如下（完整内容见 §5 的 #11–#13）：

| 尝试 | 现象 | 结论 |
|---|---|---|
| ① `workers=8` `batch=64` | 第 3 个 epoch 起 `Bus error`，worker 被杀 | `/dev/shm` 2.0 GB 被两个 loader 耗尽 |
| ② 加 `file_system` 共享策略 | `unable to write to file </torch_...>: No space left on device` | 该策略写**根目录**，本机 `/` 不可写 → 此路不通，已撤销 |
| ③ `workers=8` `batch=32` | **0 Bus error / 0 Traceback** | ✅ 可用配置 |

③ 的实测验收数据：

```
batch_size = 32   num_workers = 8          （arg_config.json 已确认）
cycle 0：30/30 epoch 用 2 分 07 秒（3.0 s/epoch）
val acc = 0.002639   （随机基线 1/1139 = 0.000878 → 3.0× 随机）
loss    = 1.274      （均匀分布为 ln 1139 = 7.04 → 确实在学）
arg_config.json: method_type = Random       （§5.1 的修复已生效）
```

> 按 cycle 0 外推：训练量随标注集线性增长（1139 → 10251），
> 全程约 **1.5–1.6 h/seed**。
>
> 本次在 cycle 1 期间按用户要求**手动停止**（`kill -TERM` 到
> `setsid` 建立的进程组），不完整的产物已清理，未产出正式结果。
> 重跑前请确认 `results/` 下没有同名残留目录
> —— 否则会撞上 §5 第 7 条（`os.rename` 掩盖真实错误）。


---

## 10. 待验证想法（未落地，勿当结论）

1. **memmap 接入 loader**（§7）——最可能带来实际收益的一条。
2. **`query_size` 递增**：本实验固定 1,139/轮；若改成前几轮小、后几轮大，
   可能更贴近「预算边际收益递减」的现实。
3. **域感知的类平衡**：Eq.4 只平衡**类**，不平衡**域**（experiment）。
   把「class share」换成「domain share」作为额外项，是 exp3 的 S3 改良点。
4. **`acc_worst_celltype` 的稳定性**：U2OS 只有 3,696 张，
   是否值得用「按 experiment 分组」替代「按 cell_type 分组」待评估。
5. **`Resnet18T` 对照**：跑一次可量化 §4 收敛缺陷对最终指标的影响。

---

## 11. 本次整理做了什么（变更记录）

| 动作 | 内容 |
|---|---|
| 拉取远程 | 合并 `a9a0dca`（JODA 代码三方合并 + `config_standalone/`）与 `eeefcf4`（OSAL 实验设计 + `exp/` 骨架）；冲突按「**以远程为准**」处理，并清掉自己残留的 rxrx1 变换分支（会导致 `NameError`） |
| 文件归位 | `scripts/*.py` → `exp/rxrx1/common/`（共用）与 `common/diagnostics/`（诊断）；删除绑定旧 loader 的测试与已废弃配置；`JODA/run_configs/rxrx1_*.yml` 移除 |
| 新增能力 | `splits.py` 的 `pure`/`pure_smoke`；`rxrx1_dataset.py` 的 `eval_split`/`split_records()`/放宽 `far_classes`；`Resnet18FL` 单层线性头 |
| 新增实验件 | `configs/splits/pure_*.json`（4 份）、`scripts/make_splits_exp2.py`、`scripts/run.py`、`protocol.md`、本文件 |
| 验证 | 冒烟跑通（1m05s）+ 离线评测交叉校验一致 |
