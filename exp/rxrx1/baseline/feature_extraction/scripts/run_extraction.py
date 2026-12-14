#!/usr/bin/env python
"""特征提取驱动：拟合归一化统计量 → 提取各 variant → 拼接 train_all。

用法（见 `README.md` §4）
--------------------------------
    # ① 拟合 dataset 归一化的通道统计量（CPU，约 1 分钟）
    python .../run_extraction.py --fit-norm

    # ② 提取两种新归一化（GPU）
    python .../run_extraction.py --norms instance dataset --device cuda

    # ③ 拼接 train_all（CPU，秒级）
    python .../run_extraction.py --assemble

设计要点
--------
* 真正的提取逻辑复用 `baseline/common/build_features.py`，本脚本只做**编排**：
  用 subprocess 逐 variant 调用，好处是每次提取都从干净的进程开始
  （backbone 重新加载、CUDA 上下文释放），不会因多次提取累积显存碎片。
* 产物集中放在 `feature_extraction/features/`，这里是**唯一**的特征库。
* 每个 split 完成后立即落盘；中断后重跑会跳过已完成项（除非 `--force`）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

def _find_repo_root(start: Path) -> Path:
    """向上查找同时含 `exp/rxrx1` 与 `JODA` 的目录（比数 parents 层数稳）。"""
    for p in (start, *start.parents):
        if (p / "exp" / "rxrx1").is_dir() and (p / "JODA").is_dir():
            return p
    raise RuntimeError(f"无法从 {start} 定位仓库根")


REPO_ROOT = _find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXP_DIR = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "feature_extraction"
FEATURES = EXP_DIR / "features"
BUILDER = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "common" / "build_features.py"

NORMS = ("imagenet", "instance", "dataset")
SPLITS = ("train_site1", "train_site2", "val", "test")
TRAIN_ALL_PARTS = ("train_site1", "train_site2")


def run(cmd: list[str], log_f) -> None:
    line = "\n$ " + " ".join(str(c) for c in cmd) + "\n"
    print(line, end="", flush=True)
    log_f.write(line)
    log_f.flush()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for out in proc.stdout:
        print(out, end="", flush=True)
        log_f.write(out)
    log_f.flush()
    if proc.wait() != 0:
        raise RuntimeError(f"命令失败 (exit={proc.returncode}): {' '.join(cmd)}")


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def assemble_train_all(norm: str, force: bool) -> None:
    """把 train_site1 + train_site2 拼成 train_all（两者交集为空，已核验）。"""
    dst = FEATURES / norm / "train_all.npz"
    if dst.is_file() and not force:
        print(f"[assemble] {dst.name} 已存在，跳过")
        return
    parts = []
    for s in TRAIN_ALL_PARTS:
        f = FEATURES / norm / f"{s}.npz"
        if not f.is_file():
            print(f"[assemble] 缺少 {f}，跳过 train_all ({norm})")
            return
        parts.append(np.load(f, allow_pickle=True))
    X = np.concatenate([p["X"] for p in parts])
    y = np.concatenate([p["y"] for p in parts])
    exps = np.concatenate([p["experiments"] for p in parts])
    cts = np.concatenate([p["cell_types"] for p in parts])
    n1 = len(parts[0]["y"])
    info = {
        "model": str(parts[0]["meta"][0]["model"]),
        "norm": norm,
        "split": "train_all",
        "n": int(len(y)),
        "dim": int(X.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "n_experiments": int(len(np.unique(exps))),
        "l2_normalized": False,
        "assembled_from": list(TRAIN_ALL_PARTS),
        "n_from_first": int(n1),
        "note": "按 train_site1 在前、train_site2 在后拼接；行序非 metadata 顺序",
    }
    np.savez_compressed(dst, X=X, y=y, experiments=exps,
                        cell_types=cts, meta=np.array([info], dtype=object))
    print(f"[assemble] -> {dst}  X={X.shape}  "
          f"{dst.stat().st_size/1e6:.0f} MB")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norms", nargs="+", default=["instance", "dataset"],
                    choices=list(NORMS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--model", default="DinoV3B")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")

    ap.add_argument("--fit-norm", action="store_true",
                    help="只拟合 dataset 归一化统计量（CPU）")
    ap.add_argument("--fit-samples", type=int, default=8000)
    ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--assemble", action="store_true",
                    help="只拼接 train_all（CPU）")
    args = ap.parse_args()

    FEATURES.mkdir(parents=True, exist_ok=True)
    log_path = EXP_DIR / "run.log"
    log_f = open(log_path, "a", buffering=1)
    t0 = time.time()

    def head(msg: str) -> None:
        bar = f"\n{'='*70}\n{msg}\n{'='*70}"
        print(bar, flush=True)
        log_f.write(bar + "\n")

    if args.fit_norm:
        head("① 拟合 dataset 归一化统计量（CPU，只用训练 split）")
        run([sys.executable, str(BUILDER), "--fit-norm",
             "--fit-samples", str(args.fit_samples),
             "--fit-seed", str(args.fit_seed),
             "--fit-splits", "train_all",
             "--out", str(FEATURES)], log_f)
        return 0

    if args.assemble:
        head("③ 拼接 train_all")
        for norm in args.norms:
            assemble_train_all(norm, args.force)
        return 0

    # ② 逐 variant 提取
    for norm in args.norms:
        head(f"② 提取 norm={norm}  splits={args.splits}  device={args.device}")
        cmd = [sys.executable, str(BUILDER),
               "--norm", norm, "--splits", *args.splits,
               "--model", args.model, "--device", args.device,
               "--batch-size", str(args.batch_size),
               "--num-workers", str(args.num_workers),
               "--out", str(FEATURES)]
        if args.force:
            cmd.append("--force")
        run(cmd, log_f)

    head("小计")
    for f in sorted(FEATURES.glob("*/*.npz")):
        print(f"  {f.relative_to(FEATURES)!s:32s} {f.stat().st_size/1e6:6.0f} MB")
    print(f"\n总耗时 {(time.time()-t0)/60:.1f} 分钟")
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
