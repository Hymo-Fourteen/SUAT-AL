"""把 RxRx1 的 125,510 张 PNG 预解码为单个 uint8 memmap，消除 I/O 瓶颈。

背景（实测）：单进程 PNG 解码仅 22 img/s，而 H100 上 resnet18@256 训练有 3475 img/s。
不缓存时单 seed 需 ~37 h；缓存后 ~15 min。

输出:
    data/wilds/rxrx1_v1.0/cache/rxrx1_256x256x3_uint8.mmap   24.7 GB 原始像素
    data/wilds/rxrx1_v1.0/cache/index.json                   元信息与校验

索引顺序与 WILDS 数据集**完全一致**（= metadata.csv 行序），
因此可直接用 wilds 的 split 索引访问本缓存。

用法:
    conda run -n joda python scripts/build_rxrx1_memmap.py --workers 32
    conda run -n joda python scripts/build_rxrx1_memmap.py --check-only
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "wilds" / "rxrx1_v1.0"
CACHE_DIR = DATA_DIR / "cache"
MMAP_PATH = CACHE_DIR / "rxrx1_256x256x3_uint8.mmap"
INDEX_PATH = CACHE_DIR / "index.json"

IMG_SHAPE = (256, 256, 3)
DTYPE = np.uint8
ITEM_BYTES = int(np.prod(IMG_SHAPE)) * np.dtype(DTYPE).itemsize  # 196608


def build_file_list():
    """按 metadata.csv 行序生成绝对路径，与 WILDS 的 _input_array 逐条比对。"""
    df = pd.read_csv(DATA_DIR / "metadata.csv")
    rel = df.apply(
        lambda r: os.path.join("images", r.experiment, f"Plate{r.plate}", f"{r.well}_s{r.site}.png"),
        axis=1,
    ).values
    abs_paths = [str(DATA_DIR / p) for p in rel]

    # 与 wilds 官方实现比对，确保索引空间对齐（缓存正确性的前提）
    from wilds import get_dataset

    ds = get_dataset("rxrx1", root_dir=str(ROOT / "data" / "wilds"), download=False)
    if not np.array_equal(rel, ds._input_array):
        raise RuntimeError(
            "路径顺序与 WILDS 数据集不一致，拒绝构建缓存（会导致索引错位）！\n"
            f"  mine[0]={rel[0]}  wilds[0]={ds._input_array[0]}"
        )
    print(f"[OK] 路径顺序与 WILDS 索引空间一致（{len(abs_paths)} 条）")
    return abs_paths, df


def _worker(job):
    wid, n_workers, mmap_path, paths = job
    mm = np.memmap(mmap_path, dtype=DTYPE, mode="r+", shape=(len(paths),) + IMG_SHAPE)
    n_ok = 0
    errors = []
    for i in range(wid, len(paths), n_workers):
        try:
            with Image.open(paths[i]) as im:
                a = np.asarray(im.convert("RGB"))
            if a.shape != IMG_SHAPE:
                raise ValueError(f"shape {a.shape} != {IMG_SHAPE}")
            mm[i] = a
            n_ok += 1
        except Exception as e:  # 记录而非中断，最后统一汇报
            errors.append((i, paths[i], f"{type(e).__name__}: {e}"))
    mm.flush()
    return wid, n_ok, errors


def build(workers):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths, df = build_file_list()
    n = len(paths)
    expected_bytes = n * ITEM_BYTES
    print(f"[INFO] 目标: {n} 张 x {IMG_SHAPE} {DTYPE.__name__} = {expected_bytes / 1e9:.2f} GB")

    if MMAP_PATH.exists():
        if MMAP_PATH.stat().st_size == expected_bytes:
            print(f"[SKIP] 缓存已存在且尺寸正确: {MMAP_PATH}")
            return
        print(f"[WARN] 已存在但尺寸不符，重建: {MMAP_PATH}")
        MMAP_PATH.unlink()

    # 预分配：直接创建稀疏文件，避免 workers 竞争扩展
    with open(MMAP_PATH, "wb") as f:
        f.truncate(expected_bytes)

    t0 = time.perf_counter()
    jobs = [(w, workers, str(MMAP_PATH), paths) for w in range(workers)]
    total_ok = 0
    all_errors = []
    with Pool(workers) as pool:
        for k, (wid, n_ok, errors) in enumerate(pool.imap_unordered(_worker, jobs), 1):
            total_ok += n_ok
            all_errors.extend(errors)
            el = time.perf_counter() - t0
            print(f"  worker {k}/{workers} done ({wid}): cum {total_ok}/{n} "
                  f"({total_ok / el:.0f} img/s, {el:.0f}s)", flush=True)
    elapsed = time.perf_counter() - t0

    print(f"[DONE] {total_ok}/{n} 张写入, 耗时 {elapsed:.1f}s -> {total_ok / elapsed:.0f} img/s")
    if all_errors:
        print(f"[ERROR] {len(all_errors)} 张失败:")
        for e in all_errors[:20]:
            print("   ", e)
    else:
        print("[OK] 无失败样本")

    with open(DATA_DIR / "metadata.csv", "rb") as f:
        meta_sha = hashlib.sha256(f.read()).hexdigest()[:16]

    INDEX_PATH.write_text(json.dumps({
        "path": MMAP_PATH.name,
        "n": n,
        "shape": list(IMG_SHAPE),
        "dtype": DTYPE.__name__,
        "item_bytes": ITEM_BYTES,
        "total_bytes": expected_bytes,
        "index_order": "metadata.csv 行序 (== WILDS 数据集全量索引空间)",
        "metadata_sha256_16": meta_sha,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "workers": workers,
        "elapsed_sec": round(elapsed, 1),
        "img_per_sec": round(total_ok / elapsed, 1),
        "n_failed": len(all_errors),
    }, indent=2, ensure_ascii=False))
    print(f"[INFO] 索引已写: {INDEX_PATH}")


def check(n_check=200):
    """抽查：memmap 内容 vs 直接解码 PNG，逐像素比对。"""
    meta = json.loads(INDEX_PATH.read_text())
    n = meta["n"]
    mm = np.memmap(MMAP_PATH, dtype=DTYPE, mode="r", shape=(n,) + IMG_SHAPE)
    paths, df = build_file_list()

    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=n_check, replace=False)
    bad = 0
    for i in idx:
        with Image.open(paths[i]) as im:
            ref = np.asarray(im.convert("RGB"))
        if not np.array_equal(mm[i], ref):
            bad += 1
            print(f"[MISMATCH] idx={i}")
    print(f"[CHECK] {n_check} 张抽查, 不一致 {bad} 张")

    # 标签对齐抽查（缓存索引 <-> metadata 标签）
    y = df["sirna_id"].values
    print(f"[CHECK] 标签范围: {y.min()}–{y.max()}, 类别数 {len(np.unique(y))}")

    # 统计一致性（与探索脚本对照）
    sub = np.asarray(mm[idx], dtype=np.float64) / 255.0
    print(f"[CHECK] 抽查 mean={np.round(sub.reshape(-1, 3).mean(0), 4).tolist()} "
          f"std={np.round(sub.reshape(-1, 3).std(0), 4).tolist()}")
    print(f"[CHECK] 抽查 shape={sub.shape}, 唯一值数(第1张)={len(np.unique(mm[idx[0]]))}")
    return bad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if a.check_only:
        ok = check()
        raise SystemExit(0 if ok else 1)
    build(a.workers)
