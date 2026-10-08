# exp/rxrx1/common —— 多实验共用代码

本目录存放**与 JODA 解耦**、在多个 RxRx1 实验间复用的实现。

## 实际内容

| 文件 | 作用 | 对应设计 |
|---|---|---|
| `rxrx1_dataset.py` | `RxRx1ImageListDataset` + `load_rxrx1()`；元数据/路径解析、池与各 split 记录构造、`split_records()` | exp1 §2.9、exp2 §3.3 |
| `splits.py` | 类别角色划分与域划分；输出可复现、可冻结的划分 json（含 exp2 新增的 `pure`/`pure_smoke`） | exp1 §2.9、exp2 §3.3、exp3 |
| `transforms.py` | `InstanceStandardize`（逐图实例标准化，兼作安全的 ToTensor）、`Rotate90` | exp1 §2.11 |
| `eval_offline.py` | 在 checkpoint 上离线补算 `acc_id` / `acc_ood` / `worst_celltype` / `f1_macro` / `gen_gap` | exp1 §2.4、exp2 §3.3 |
| `memmap.py` | 预转 `uint8` memmap 缓存（125,510 张 → 24.68 GB）与逐像素校验 | exp1 §2.14 |
| `explore.py` | 数据探索（规模/划分/类别/图像统计等 11 个维度） | 支撑 README §1 的数据事实 |
| `benchmark.py` | PNG 解码吞吐 / GPU 训练吞吐基准 | exp1 §2.14 |
| `fetch_weights.py` | 从可达镜像获取 ImageNet ResNet18 权重并转成 torchvision 格式 | 离线环境前置 |
| `diagnostics/` | `Resnet18T` 头部无法收敛的完整诊断脚本（过拟合测试 / BN 假设 / 线性探针 / 头部 A/B） | exp2 `notes.md` §4 |

> 原规划的 `joda_adapter.py` 实际落在 JODA 侧：
> `JODA/src/joda_al/data_loaders/classification/rxrx1_data_loader.py`。

## 约定

- **不 import `joda_al`**：保持纯 Python / PyTorch，便于单测与跨实验复用。
  （`eval_offline.py` 需要 JODA 的模型定义，采用**函数内惰性导入**，
  模块本身仍可脱离 JODA 导入。）
- JODA 侧只保留一个 thin shim：
  `JODA/src/joda_al/data_loaders/classification/rxrx1_data_loader.py`
  → 导入本目录的实现并完成 4 处注册。
- 所有路径与划分参数由 `experiment_config.data_config` 驱动，不写死在本目录里。
- `diagnostics/` 与 `explore.py` 的产物属于**一次性证据**，保留只为让结论可复现，
  不参与正式流程。

## 已知待办

| # | 事项 | 说明 |
|---|---|---|
| 1 | 把 `memmap.py` 接入 `RxRx1ImageListDataset` | 当前 loader 仍直接解码 PNG（8 workers ~385 img/s）；接 memmap 可到 ~1245 img/s。见 exp2 `notes.md` §7 |
| 2 | `benchmark.py` 的样本量偏小 | 首次测量的「冷缓存」会显著低估吞吐；正确做法是先预热再测 ≥4096 张 |
