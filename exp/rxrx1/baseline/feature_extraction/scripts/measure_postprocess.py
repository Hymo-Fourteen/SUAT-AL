#!/usr/bin/env python
"""特征后处理的准备性测量：``l2`` vs ``center`` vs ``center_l2`` × 3 种归一化。

**本脚本只测量**：训练、评测、算指标、写长表。
不含任何阈值或判定逻辑——判定由 `scripts/decide_postprocess.py`
读取本脚本产出的 CSV 完成（口径见 `../rationale.md` §6）。

要回答什么
----------
DINOv3 池化特征强各向异性（``‖μ‖/mean‖x‖ = 0.892–0.910``），
且 **L2 不解决它**（``imagenet`` 上 0.8942 → 0.8932）。
任意两张图的平均余弦 = ``0.894² ≈ 0.80``，即余弦相似度只在 ``[0.80, 1.0]``
这 20% 的动态范围里携带类别信息。问题：这会不会拖累下游分类？

数据流（**全程无图像、无 backbone**）
-------------------------------------
::

    features/<norm>/train_site1.npz ─┬─► fit_postprocess → μ（只用训练侧）
                                     └─► apply → Xtr
    features/<norm>/val.npz           ──► apply → Xv
    features/<norm>/test.npz          ──► apply → Xte

    Xtr,ytr ──► train_probe（val 早停）──► predict_logits(Xte)
                                                └─► compute_metrics（E1–E12）
    Xtr,Xte ──► knn_metrics（免训练对照）

三个 kind
---------
* ``l2``         —— 现状默认，与已有读数可对齐
* ``center``     —— **负面对照**：同时改了输入尺度（‖x−μ‖≈4.8 vs 1.0），
                    差异不可归因于去均值
* ``center_l2``  —— 与 ``l2`` 构成唯一干净的去均值对比（逐样本 L2 恒定）

用法
----
::

    python .../measure_postprocess.py --norms imagenet instance dataset \\
        --kinds l2 center center_l2 --seed 0 --device cpu

产物
----
``postprocess_probe.csv``（长表，判定输入）
``checkpoints/postprocess_probe/<norm>__<kind>__s<seed>.pt``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp.rxrx1.baseline.common import (  # noqa: E402
    anisotropy, apply_postprocess, compute_metrics, fit_postprocess,
    knn_metrics, predict_logits, train_probe)

EXP_DIR = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "feature_extraction"
FEATURES = EXP_DIR / "features"
CKPT_DIR = EXP_DIR / "checkpoints" / "postprocess_probe"
IND_CONFIG = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "configs" / "ind696.json"

N_CLASSES = 1139


def load_raw(norm: str, split: str
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读**原始**特征（不做任何后处理——后处理由 state 统一施加）。"""
    f = FEATURES / norm / f"{split}.npz"
    if not f.is_file():
        raise FileNotFoundError(f"缺少 {f}；请先运行 run_extraction.py")
    d = np.load(f, allow_pickle=True)
    return (d["X"].astype(np.float32), d["y"].astype(np.int64),
            d["experiments"].astype(str), d["cell_types"].astype(str))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norms", nargs="+", default=["imagenet"],
                    choices=["imagenet", "instance", "dataset"],
                    help="可一次给多个；结果按 (norm, kind, seed) 累积进同一张表")
    ap.add_argument("--kinds", nargs="+", default=["l2", "center", "center_l2"],
                    choices=["l2", "center", "center_l2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--dropout", type=float, default=0.6)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--cls-batch-size", type=int, default=1024)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--fit-from", default="train_site1",
                    help="μ 从哪个 split 估（写进报告与 ckpt 的溯源字段）")
    ap.add_argument("--no-knn", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="忽略已有行，重算本次指定的 (norm, kind, seed)")
    ap.add_argument("--out", default=str(EXP_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ind_ids = np.array(json.load(open(IND_CONFIG))["class_ids"], dtype=np.int64)

    csv_path = out_dir / "postprocess_probe.csv"
    existing: List[Dict] = []
    if csv_path.is_file() and not args.force:
        with open(csv_path, newline="") as f:
            existing = list(csv.DictReader(f))
        print(f"[resume] 已有 {len(existing)} 行（按 norm/kind/seed 去重）", flush=True)

    rows: List[Dict] = []
    for norm in args.norms:
        # ---- 每个 norm 的数据只读一次，三种 kind 共用 ----
        print(f"\n[data] norm={norm}", flush=True)
        Xtr_raw, ytr, _, _ = load_raw(norm, "train_site1")
        Xv_raw, yv, _, _ = load_raw(norm, "val")
        Xte_raw, yte, exps_te, cts_te = load_raw(norm, "test")
        class_sizes = np.bincount(ytr, minlength=N_CLASSES)
        print(f"  train_site1={Xtr_raw.shape}  val={Xv_raw.shape}  "
              f"test={Xte_raw.shape}  每类 min={class_sizes.min()} "
              f"max={class_sizes.max()}", flush=True)

        for kind in args.kinds:
            print(f"\n===== norm={norm}  postprocess={kind} =====", flush=True)
            state = fit_postprocess(Xtr_raw, kind, fit_from=args.fit_from)
            Xtr = apply_postprocess(Xtr_raw, state)
            Xv = apply_postprocess(Xv_raw, state)
            Xte = apply_postprocess(Xte_raw, state)
            a_in = anisotropy(Xte_raw)
            a_out = anisotropy(Xte)

            t0 = time.time()
            model, info = train_probe(
                Xtr, ytr, N_CLASSES, args.device,
                epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                batch_size=args.cls_batch_size, seed=args.seed,
                proj_dims=(512, 256), act="gelu", dropout=args.dropout,
                optimizer="adamw", Xval=Xv, yval=yv,
                eval_every=5, patience=args.patience,
                save_path=None if args.no_ckpt else
                CKPT_DIR / f"{norm}__{kind}__s{args.seed}.pt",
                ckpt_meta={
                    "postprocess": state,
                    "provenance": {"norm": norm,
                                   "train_split": "train_site1",
                                   "n_train": int(len(ytr))},
                })
            fit_min = (time.time() - t0) / 60

            lg = predict_logits(model, Xte, args.device)
            met = compute_metrics(lg, yte, experiments=exps_te,
                                  cell_types=cts_te, ind_ids=ind_ids,
                                  class_sizes=class_sizes)
            row = {"norm": norm, "kind": kind, "seed": args.seed,
                   "fit_from": args.fit_from, "n_fit": int(len(ytr)),
                   "aniso_before": a_in, "aniso_after": a_out,
                   "best_epoch": info["best_epoch"],
                   "best_val_acc": info["best_val_acc"],
                   "train_acc": info["train_acc"],
                   "wallclock_min": round(fit_min, 2), **met}
            if not args.no_knn:
                row.update(knn_metrics(Xtr, ytr, Xte, yte, ind_ids=ind_ids,
                                       class_space="ind"))
            rows.append(row)

            print(f"  aniso {a_in:.4f} -> {a_out:.4f} | "
                  f"best_ep={info['best_epoch']} "
                  f"val={info['best_val_acc']:.4f} | "
                  f"top1_micro_all={met['top1_micro_all']:.4f} "
                  f"top1_micro_ind={met['top1_micro_ind']:.4f} "
                  f"recall_macro_ind={met['recall_macro_ind']:.4f} "
                  f"({fit_min:.1f} min)", flush=True)

        del Xtr_raw, Xv_raw, Xte_raw, Xtr, Xv, Xte, ytr, yv, yte

    # --------------------- 累积（同名行覆盖） + 落盘 ---------------------
    fresh = {(r["norm"], r["kind"], str(r["seed"])) for r in rows}
    allrows = [r for r in existing
               if (r["norm"], r["kind"], str(r["seed"])) not in fresh] + rows
    norder = {n: i for i, n in enumerate(["imagenet", "instance", "dataset"])}
    korder = {k: i for i, k in enumerate(["l2", "center", "center_l2"])}
    allrows.sort(key=lambda r: (norder.get(r["norm"], 9),
                                korder.get(r["kind"], 9), str(r["seed"])))

    keys = sorted({k for r in allrows for k in r})
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in allrows:
            w.writerow({k: r.get(k, "") for k in keys})

    print(f"\n-> {csv_path}  ({len(allrows)} 行)")
    print("   下一步（只读 CSV，不重训）："
          f"\n     python {Path(__file__).name.replace('measure_', 'decide_')}")
    if not args.no_ckpt:
        print(f"-> {CKPT_DIR.relative_to(REPO_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
