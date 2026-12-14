# 特征提取规格

> 描述"这些特征是怎么来的"。**不含实验设计、不做判定**——判定属于各实验自己的协议。
> 为什么这样提取、备选方案与取舍见 [`rationale.md`](rationale.md)。

---

## 1. backbone

| 项 | 值 |
|---|---|
| 变体 | `DinoV3B` = `vit_base_patch16_dinov3.lvd1689m`（timm 名） |
| 权重 | `/data/yuxuan/models/hf_cache/`（LVD-1689M，327 MB） |
| 状态 | **冻结**（`requires_grad=False`），`eval()` |
| 输出 | pooled 特征，**768 维** |
| patch size | 16 |
| 输入尺寸 | 256×256（256 % 16 == 0，无 padding 浪费） |

## 2. 输入归一化（三个 variant）

| variant | 定义 | 拟合来源 |
|---|---|---|
| `imagenet` | `(x/255 − [0.485,0.456,0.406]) / [0.229,0.224,0.225]` | 固定 ImageNet 统计量 |
| `instance` | 逐图逐通道 `(x − mean_{h,w}) / std_{h,w}`（`eps=1e-6`） | 每图自身 |
| `dataset` | `(x/255 − μ) / σ` | **`train_all` 的 8,000 张随机样本**（`--fit-seed 0`） |

`dataset` 的统计量已拟合并落盘 `features/dataset/norm_stats.json`：

```
mean = [0.02741, 0.05860, 0.04220]   (R/G/B)
std  = [0.05905, 0.05616, 0.04287]
n_images = 8000   seed = 0   splits = ["train_all"]
```

> **只允许用训练 split 拟合**（`val`/`test` 参与会造成归一化层面的泄漏）。
> 脚本强制 `--fit-splits train_all`，实际只读取 `dataset=="train"` 的图像。

实测归一化后的输入统计（200 张抽样）：

| variant | 均值 R/G/B | std R/G/B |
|---|---|---|
| `raw/255` | 0.023 / 0.065 / 0.041 | 0.044 / 0.066 / 0.033 |
| `imagenet` | **−1.98 / −1.85 / −1.78** | 0.19 / 0.31 / 0.21 |
| `instance` | 0 / 0 / 0 | 0.97 / 0.98 / 0.98 |
| `dataset` | −0.08 / 0.11 / −0.05 | 0.74 / 1.17 / 0.77 |

## 3. 提取范围

| split | 图像 | 单独提取 | 说明 |
|---|---:|---|---|
| `train_site1` | 40,612 | ✅ | `dataset==train` ∧ `site==1` |
| `train_site2` | 40,612 | ✅ | `dataset==train` ∧ `site==2`（同 40,612 个 well 的另一视野） |
| `val` | 9,854 | ✅ | WILDS `val`（4 个留出 experiment，两 site） |
| `test` | 34,432 | ✅ | WILDS `test`（14 个留出 experiment，两 site） |
| **小计** | **125,510** | | = RxRx1 全量 |
| `train_all` | 81,224 | ❌ | **由 `train_site1` + `train_site2` 拼接**（交集为 0，并集恰好等于它） |

> `train_all` 不单独提取有两个原因：① 省 42 分钟 GPU；② 拼接后与
> `train_site1`/`train_site2` 的行**逐位一致**，不会引入重复计算带来的 ~1e-5 浮点差异。
> 拼接顺序是 `train_site1` 在前、`train_site2` 在后，**不是 metadata 顺序**（训练会 shuffle，无影响）。

## 4. 提取参数

| 项 | 值 |
|---|---|
| batch size | 128 |
| num workers | 8 |
| 数据源 | `data/wilds/rxrx1_v1.0` |
| I/O | memmap 预解码缓存（25 GB，`sample_size==256` 时才启用） |
| 输出归一化 | **不做 L2**（`X` 保持原始尺度，范数 ≈ 10.5） |

## 5. 产物字段

每个 `features/<norm>/<split>.npz`：

> **目录规则**：一种归一化方案 = 一个子目录（`imagenet/` / `instance/` /
> `dataset/`）；特征文件名只用 split 规范名，**不带归一化后缀**。
> `norm_stats.json` 属于 `dataset` 方案，所以放在 `dataset/` 下。
> 三种方案的字段结构完全相同，只有数值不同。

| 字段 | 形状 / 类型 | 内容 |
|---|---|---|
| `X` | `(N, 768)` float32 | **原始 pooled 特征，未 L2** |
| `y` | `(N,)` int64 | **原始 `sirna_id`（0..1138）**，不重映射 |
| `experiments` | `(N,)` object | experiment 名 |
| `cell_types` | `(N,)` object | 细胞系名（HUVEC / HEPG2 / RPE / U2OS） |
| `meta` | `(1,)` object | `{model, norm, split, n, dim, n_classes, n_experiments, l2_normalized, created}` |

`meta` 里自带 `norm` 与 `model`，加载后可自校验：

```python
d = np.load(path, allow_pickle=True)
assert d["meta"][0]["norm"] == path.parent.name   # 目录名 == 方案名
```

## 6. 规模与成本

| 操作 | 设备 | 数据量 | 实测/估算 |
|---|---|---|---|
| 拟合 `dataset` 统计量 | CPU | 8,000 张 | ~1 分钟 |
| 提取一种归一化（4 split） | GPU | 125,510 张 | **实测 34.7–34.9 分钟**（56–80 img/s） |
| 拼接 `train_all` | CPU | 81,224 × 768 | 秒级 |
| 磁盘占用 | — | 每个方案约 563 MB | 三方案合计约 1.7 GB（`features/<norm>/`） |

## 7. 可复现性

- backbone 与权重路径固定；提取是确定性的（同一 batch 组成下逐位一致）
- 但**不同 batch 组成会带来 ~1e-5 的 float32 差异**（实测最大 1.26e-05）。
  因此同一种归一化必须**一次提完四个 split**，不能分批混提后拼接
- `norm_stats.json` 里记录了 `n_images / seed / splits`，可复核
