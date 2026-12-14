#!/usr/bin/env python
"""三种输入归一化的准备性测量（口径见 `../rationale.md` §5）。

**本脚本只测量**：训练、评测、算指标、写长表。
不含任何阈值或判定逻辑——判定由 `scripts/decide_norms.py`
读取本脚本产出的 CSV 完成。

这不是实验：产出的是**输入配置决定**，写进 03 的协议引用。

探针固定为：`train_site1` 全 1,139 类（40,612 张）→ 01 v0.2c 的分类器 →
在 `test` 上按 `baseline/METRICS.md` 算全套指标；另加免训练 kNN 作辅助读数。

用法
----
    python .../measure_norms.py --device cpu                # 快速（1 seed）
    python .../measure_norms.py --device cpu --seeds 0 1    # 预注册口径（2 seeds）
    python .../measure_norms.py --no-knn                    # 只跑训练轴

产物
----
``norm_compare.csv``（长表，判定输入）。报告由 ``decide_norms.py`` 生成。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp.rxrx1.baseline.common import (  # noqa: E402
    compute_metrics, knn_metrics, l2_normalize, predict_logits, train_probe)

EXP_DIR = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "feature_extraction"
FEATURES = EXP_DIR / "features"
RESULTS = EXP_DIR          # 测量结果与 run.log 落在素材目录根
IND_CONFIG = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "configs" / "ind696.json"

NORMS = ("imagenet", "instance", "dataset")
N_CLASSES = 1139


def load(norm: str, split: str, l2: bool = True
         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f = FEATURES / norm / f"{split}.npz"
    if not f.is_file():
        raise FileNotFoundError(f"缺少 {f}；请先运行 run_extraction.py")
    d = np.load(f, allow_pickle=True)
    X = d["X"].astype(np.float32)
    if l2:
        X = l2_normalize(X)
    return X, d["y"].astype(np.int64), d["experiments"].astype(str), \
        d["cell_types"].astype(str)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norms", nargs="+", default=list(NORMS), choices=list(NORMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--dropout", type=float, default=0.6)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--cls-batch-size", type=int, default=1024)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--no-knn", action="store_true", help="跳过免训练 kNN（较慢）")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import json
    ind_ids = np.array(json.load(open(IND_CONFIG))["class_ids"], dtype=np.int64)

    rows: List[Dict] = []
    for norm in args.norms:
        print(f"\n===== norm = {norm} =====", flush=True)
        Xtr, ytr, _, _ = load(norm, "train_site1")
        Xv, yv, _, _ = load(norm, "val")
        class_sizes = np.bincount(ytr, minlength=N_CLASSES)
        print(f"  train_site1={Xtr.shape}  val={Xv.shape}  "
              f"每类样本 min={class_sizes.min()} max={class_sizes.max()}")

        for seed in args.seeds:
            t0 = time.time()
            model, info = train_probe(
                Xtr, ytr, N_CLASSES, device, epochs=args.epochs, lr=args.lr,
                weight_decay=args.weight_decay, batch_size=args.cls_batch_size,
                seed=seed, proj_dims=(512, 256), act="gelu",
                dropout=args.dropout, optimizer="adamw",
                Xval=Xv, yval=yv, eval_every=5, patience=args.patience)
            fit_min = (time.time() - t0) / 60
            print(f"  [s{seed}] best_epoch={info['best_epoch']} "
                  f"val={info['best_val_acc']:.4f} train={info['train_acc']:.4f} "
                  f"({fit_min:.1f} min)")

            for split in ("test", "train_site2"):
                Xs, ys, exps, cts = load(norm, split)
                lg = predict_logits(model, Xs, device)
                met = compute_metrics(
                    lg, ys, experiments=exps, cell_types=cts,
                    ind_ids=ind_ids, class_sizes=class_sizes)
                row = {"norm": norm, "seed": seed, "split": split,
                       "best_epoch": info["best_epoch"],
                       "best_val_acc": info["best_val_acc"],
                       "train_top1_micro_all": info["train_acc"],
                       "wallclock_min": round(fit_min, 2), **met}
                if split == "test" and not args.no_knn:
                    t1 = time.time()
                    row.update(knn_metrics(Xtr, ytr, Xs, ys, ind_ids=ind_ids,
                                           class_space="ind"))
                    print(f"       kNN 用时 {(time.time()-t1)/60:.1f} 分钟")
                rows.append(row)
                print(f"       {split:11s} top1_micro_all={met['top1_micro_all']:.4f} "
                      f"top1_micro_ind={met['top1_micro_ind']:.4f} "
                      f"recall_macro_all={met['recall_macro_all']:.4f} "
                      f"top1_exp_worst_all={met['top1_exp_worst_all']:.4f}")

    # ---------- 汇总：只写长表 ----------
    keys = sorted({k for r in rows for k in r})
    csv_path = out_dir / "norm_compare.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    means = {}
    for norm in args.norms:
        v = [float(r["top1_micro_all"]) for r in rows
             if r["norm"] == norm and r["split"] == "test"]
        if v:
            means[norm] = sum(v) / len(v)
    print("\n[小计] `test/top1_micro_all`（跨 seed 均值）")
    for norm, mu in sorted(means.items(), key=lambda kv: -kv[1]):
        print(f"  {norm:9s} {mu*100:6.2f}%")

    print(f"\n-> {csv_path}  ({len(rows)} 行)")
    print("   下一步（只读 CSV，不重训）："
          "\n     python exp/rxrx1/baseline/feature_extraction/scripts/decide_norms.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
