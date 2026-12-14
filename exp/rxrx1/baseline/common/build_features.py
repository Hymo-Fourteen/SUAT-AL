#!/usr/bin/env python
"""预计算 backbone 特征缓存（供 03 与后续 AL 实验复用）。

改版记录（2026-12-13，对齐 `baseline/METRICS.md`）
--------------------------------------------------
1. **split 名改为规范名**：``train_site1`` / ``train_site2`` / ``val`` /
   ``test`` / ``train_all``（旧名仍可用作别名，见 `common/splits.py`）。
2. **支持三种归一化**：``imagenet``（固定 ImageNet 统计量）/ ``instance``
   （逐图逐通道空间标准化）/ ``dataset``（RxRx1 训练集全局通道统计量）。
3. **按归一化分目录**：``<out>/<norm>/<split>.npz``，三种 variant 各占一个子目录。
4. 新增 ``--fit-norm``：只用**训练数据**拟合 ``dataset`` 归一化的通道统计量，
   写入 ``<out>/dataset/norm_stats.json``。
5. 产物目录默认指向 ``baseline/feature_extraction/features/``
   —— 那里是**唯一**的特征库（旧 `baseline/cache/` 已迁入）。

为什么必须预计算
----------------
backbone 冻结时每张图的特征只需算一次。若每轮重新前向，按实测 42 img/s 估算
9 轮 × 2 臂 ≈ 180 小时；预计算后整轮 AL 是分钟级。
（LoRA / 全量微调无法复用缓存，那条路必须走图像管线，见 03 的协议。）

split 规模（已核验，见 METRICS.md §1.1）
---------------------------------------
====================  ========  ======  ==========  ========
split                 图像      类数    InD 696     D 443
====================  ========  ======  ==========  ========
train_site1            40,612    1,139   26,018      14,594
train_site2            40,612    1,139   26,018      14,594
val                     9,854    1,139    6,310       3,544
test                   34,432    1,139   22,064      12,368
train_all              81,224    1,139   52,036      29,188
====================  ========  ======  ==========  ========

⚠️ ``train_site1`` 与 ``train_site2`` 共享同一批 40,612 个 well（另一成像视野），
``train_site2`` 不得作为独立测试集。

产物字段
--------
``X`` (N,768) float32 —— 未做 L2 归一化； ``y`` 原始 ``sirna_id``（0..1138）；
``experiments`` / ``cell_types``；``meta`` dict（model / norm / 时间等）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision.transforms import functional as TF  # noqa: E402

from exp.rxrx1.common.rxrx1_dataset import RxRx1ImageListDataset  # noqa: E402
from exp.rxrx1.common.splits import (  # noqa: E402
    SPLIT_RULES, canonical_split, image_rel_path, load_metadata, split_indices)

DATA_DIR = REPO_ROOT / "data" / "wilds" / "rxrx1_v1.0"
# 唯一特征库（由 `feature_extraction` 实验持有，见该目录 design/protocol.md）
DEFAULT_OUT = (REPO_ROOT / "exp" / "rxrx1" / "baseline" / "feature_extraction"
               / "features")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NORMS = ("imagenet", "instance", "dataset")

# 规范 split 名（默认提取顺序）
DEFAULT_SPLITS = ("train_site1", "train_site2", "val", "test", "train_all")


# ------------------------------------------------------------------ 归一化 --

def norm_stats_path(out_dir: Path, norm: str = "dataset") -> Path:
    """`dataset` 归一化的通道统计量落盘位置：``<out>/dataset/norm_stats.json``。"""
    return out_dir / canonical_norm(norm) / "norm_stats.json"


def load_norm_stats(out_dir: Path, norm: str = "dataset") -> Dict[str, Any]:
    f = norm_stats_path(out_dir, norm)
    if not f.is_file():
        raise FileNotFoundError(
            f"缺少 {f}\n请先拟合 dataset 归一化统计量:\n"
            f"  python exp/rxrx1/baseline/common/build_features.py --fit-norm")
    return json.loads(f.read_text(encoding="utf-8"))


def build_transform(norm: str, stats: Dict[str, Any] | None = None):
    """返回 ``PIL Image -> float32 CHW tensor`` 的变换。

    * ``imagenet`` —— DINOv3 官方预处理（固定 mean/std）
    * ``instance`` —— 逐图逐通道：用该图自身的空间均值/标准差
    * ``dataset``  —— 用 RxRx1 训练集全局通道统计量（需先 ``--fit-norm``）
    """
    norm = canonical_norm(norm)

    if norm == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD

        def _fn(image):
            t = TF.pil_to_tensor(image).float() / 255.0
            return TF.normalize(t, mean, std)
        return _fn

    if norm == "instance":
        def _fn(image):
            t = TF.pil_to_tensor(image).float() / 255.0
            m = t.mean(dim=(1, 2), keepdim=True)
            s = t.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            return (t - m) / s
        return _fn

    # dataset
    if stats is None:
        raise ValueError("norm='dataset' 需要先加载 norm_stats.json")
    mean = tuple(float(x) for x in stats["mean"])
    std = tuple(float(x) for x in stats["std"])

    def _fn(image):
        t = TF.pil_to_tensor(image).float() / 255.0
        return TF.normalize(t, mean, std)
    return _fn


def canonical_norm(norm: str) -> str:
    if norm not in NORMS:
        raise ValueError(f"未知归一化 {norm!r}；可用: {NORMS}")
    return norm


def fit_norm_stats(data_dir: Path, n_samples: int, seed: int,
                   splits: Sequence[str]) -> Dict[str, Any]:
    """只用**训练 split** 的随机样本拟合通道统计量（避免测试集泄漏）。"""
    import pandas as pd

    from exp.rxrx1.common.memmap import MemmapCache

    meta = load_metadata(data_dir)
    idx = split_indices(meta)
    rows: List[int] = []
    for s in splits:
        rows.extend(int(i) for i in idx[canonical_split(s)])
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.asarray(rows), size=min(n_samples, len(rows)), replace=False)

    cache = MemmapCache(data_dir)
    n = len(pick)
    acc_m = np.zeros(3, np.float64)
    acc_s = np.zeros(3, np.float64)
    t0 = time.time()
    for j in range(0, n, 256):
        chunk = pick[j:j + 256]
        X = np.stack([cache.mmap[int(i)].transpose(2, 0, 1) for i in chunk])
        X = X.astype(np.float64) / 255.0
        acc_m += X.mean((0, 2, 3)) * len(chunk)
        acc_s += X.std((0, 2, 3)) * len(chunk)
        if (j // 256) % 4 == 0:
            print(f"      fit-norm {j + len(chunk)}/{n}", flush=True)
    mean = (acc_m / n).tolist()
    std = (acc_s / n).tolist()
    return {
        "mean": mean,
        "std": std,
        "n_images": int(n),
        "splits": [canonical_split(s) for s in splits],
        "seed": int(seed),
        "data_dir": str(data_dir),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------- 数据 --

def build_records(meta, indices, image_root: Path) -> List[tuple]:
    """全量记录（**不做类别过滤**），标签为原始 sirna_id。"""
    recs = []
    for i in indices:
        row = meta.iloc[int(i)]
        recs.append((
            str(image_root / image_rel_path(row)),
            int(row["sirna_id"]),
            "file",
            str(row["cell_type"]),
            str(row["experiment"]),
        ))
    return recs


@torch.no_grad()
def extract(backbone, dataset, device, batch_size: int, num_workers: int):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers,
                        pin_memory=(device.type == "cuda"))
    feats, labels = [], []
    seen, total = 0, len(dataset)
    t0 = time.time()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = backbone(x)
        f = out[1] if isinstance(out, (tuple, list)) else out
        feats.append(f.detach().float().cpu().numpy())
        labels.append(np.asarray(y, dtype=np.int64))
        seen += len(y)
        if seen % (batch_size * 50) < batch_size or seen == total:
            rate = seen / max(time.time() - t0, 1e-6)
            eta = (total - seen) / max(rate, 1e-6)
            print(f"      {seen}/{total}  {rate:.0f} img/s  ETA {eta/60:.1f} min",
                  flush=True)
    return np.concatenate(feats), np.concatenate(labels)


def cache_path(out_dir: Path, split: str, norm: str) -> Path:
    """特征文件位置：``<out>/<norm>/<split>.npz``（每个 variant 一个子目录）。"""
    return out_dir / canonical_norm(norm) / f"{canonical_split(split)}.npz"


# ---------------------------------------------------------------------- CLI --

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS),
                    choices=sorted(SPLIT_RULES))
    ap.add_argument("--model", default="DinoV3B")
    ap.add_argument("--norm", default="imagenet", choices=list(NORMS))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--use-memmap", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--force", action="store_true", help="已存在也重新提取")

    ap.add_argument("--fit-norm", action="store_true",
                    help="只拟合 dataset 归一化的通道统计量并写 norm_stats.json")
    ap.add_argument("--fit-samples", type=int, default=8000,
                    help="拟合统计量时抽多少张（默认 8000）")
    ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--fit-splits", nargs="+", default=["train_all"],
                    choices=sorted(SPLIT_RULES),
                    help="用哪些 split 拟合（只能用训练 split，避免泄漏）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.fit_norm:
        print(f"拟合 dataset 归一化统计量：splits={args.fit_splits}  "
              f"n={args.fit_samples}")
        stats = fit_norm_stats(DATA_DIR, args.fit_samples, args.fit_seed,
                               args.fit_splits)
        p = norm_stats_path(out_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  mean = {np.round(stats['mean'], 5).tolist()}")
        print(f"  std  = {np.round(stats['std'], 5).tolist()}")
        print(f"-> {p}")
        return 0

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    norm = canonical_norm(args.norm)
    stats = load_norm_stats(out_dir) if norm == "dataset" else None
    transform = build_transform(norm, stats)

    print(f"device={device}  model={args.model}  norm={norm}")
    print(f"输出目录: {out_dir}")
    if norm == "dataset":
        print(f"  dataset norm stats: mean={np.round(stats['mean'], 4).tolist()} "
              f"std={np.round(stats['std'], 4).tolist()}")

    meta = load_metadata(DATA_DIR)
    idx = split_indices(meta)

    from joda_al.models import dinov3  # 延迟导入
    print("\n加载 backbone（冻结）…")
    backbone = getattr(dinov3, args.model)(
        num_classes=10, pretrained=True, freeze_backbone=True).to(device)
    backbone.eval()
    print(f"  embDim={backbone.embDim}")

    t_all = time.time()
    for split in args.splits:
        split = canonical_split(split)
        npz = cache_path(out_dir, split, norm)
        if npz.is_file() and not args.force:
            d = np.load(npz, allow_pickle=True)
            print(f"\n[{split}] 已存在，跳过（X={d['X'].shape}）")
            continue

        recs = build_records(meta, idx[split], DATA_DIR)
        print(f"\n[{split}] 记录 {len(recs)} 条，"
              f"experiment={len({r[4] for r in recs})}")
        ds = RxRx1ImageListDataset(
            recs, image_root=DATA_DIR, sample_size=256,
            transform=transform, use_memmap=args.use_memmap)
        X, y = extract(backbone, ds, device, args.batch_size, args.num_workers)
        exps = np.array([r[4] for r in recs], dtype=object)
        cts = np.array([r[3] for r in recs], dtype=object)
        info = {
            "model": args.model,
            "norm": norm,
            "split": split,
            "n": int(len(y)),
            "dim": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))),
            "n_experiments": int(len(np.unique(exps))),
            "l2_normalized": False,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        np.savez_compressed(npz, X=X, y=y, experiments=exps,
                            cell_types=cts, meta=np.array([info], dtype=object))
        print(f"      -> {npz.name}  X={X.shape}  "
              f"类数={info['n_classes']}  {npz.stat().st_size/1e6:.0f} MB")

    print(f"\n总耗时 {(time.time() - t_all)/60:.1f} 分钟")
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT / "JODA" / "src"))
    raise SystemExit(main())
