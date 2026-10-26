#!/usr/bin/env python
"""验证"能量选样系统性回避最像已知类的 D 类"（2026-10-11）。

做法：用给定 checkpoint 对池中全部 D 类图片做前向，按 JODA 的定义
``energy = -logsumexp(logits)``（越低 = 模型越熟悉 = 越像已知类）算每张图的
能量，聚合到类级（均值）；再与两跑的发现动力学台账对照：

* 若"回避"为真：JODA 晚发现 / 未发现的类应有更低的平均能量（负相关）；
* 安慰剂对照：Random 均匀选样不读能量 → 其发现顺序与能量应无相关。

用法::

    python exp/rxrx1/exp1_osal/scripts/analyze_energy_avoidance.py \
        --ckpt exp/rxrx1/exp1_osal/results/exp1_joda_b60_s0_done/checkpoint_8.model
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.rxrx1.common.splits import load_split  # noqa: E402
from exp.rxrx1.common.rxrx1_dataset import build_pool_and_splits  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="exp/rxrx1/exp1_osal/results/exp1_joda_b60_s0_done/checkpoint_8.model")
    ap.add_argument("--split", default="exp/rxrx1/exp1_osal/configs/splits/B60_s0.json")
    ap.add_argument("--image-root", default="data/wilds/rxrx1_v1.0")
    ap.add_argument("--analysis-dir", default="exp/rxrx1/exp1_osal/results/_analysis")
    ap.add_argument("--out", default=None, help="合并后的「能量 × 发现轮次」表路径")
    ap.add_argument("--dynamics-joda", default=None,
                    help="JODA 的 *_dynamics.csv（默认按 ckpt 所在 run tag 推导）")
    ap.add_argument("--dynamics-random", default=None,
                    help="Random 的 *_dynamics.csv（默认把 tag 里的 _joda_ 换成 _random_）")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    from exp.rxrx1.common.eval_offline import (
        load_checkpoint, model_name_from_run, pick_device)
    from exp.rxrx1.common.rxrx1_dataset import RxRx1ImageListDataset
    from exp.rxrx1.common.transforms import EVAL_TRANSFORM

    ckpt = (ROOT / args.ckpt) if not Path(args.ckpt).is_absolute() else Path(args.ckpt)
    split = load_split(ROOT / args.split if not Path(args.split).is_absolute() else Path(args.split))
    image_root = (ROOT / args.image_root) if not Path(args.image_root).is_absolute() else Path(args.image_root)

    built = build_pool_and_splits(split=split, image_root=image_root, verify_files=False)
    records = built["pool_records"]
    targets = np.array([r[1] for r in records], dtype=np.int64)
    n_ind = len(split["class_roles"]["ind_original_class_ids"])

    device = pick_device("auto", need_gb=3.0)
    # 骨干名从 checkpoint 所在 run 目录的 arg_config.json 读，不写死
    backbone = model_name_from_run(ckpt.parent)
    model = load_checkpoint(ckpt, device, backbone, num_classes=int(targets.max()) + 1)
    print(f"checkpoint: {ckpt.name}  backbone={backbone}  设备: {device}")

    ds = RxRx1ImageListDataset(records, image_root=image_root,
                               transform=EVAL_TRANSFORM, use_memmap="auto")
    dl = DataLoader(ds, batch_size=128, num_workers=8,
                    pin_memory=(device.type == "cuda"))

    energies = np.empty(len(records), dtype=np.float64)
    pos = 0
    model.eval()
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            e = (-torch.logsumexp(logits, dim=1)).cpu().numpy()
            energies[pos:pos + len(e)] = e
            pos += len(e)
    assert pos == len(records)

    # 类级均值（只统计 D 类）
    d_mask = targets >= n_ind
    d_ids = np.unique(targets[d_mask])
    rows = []
    for c in d_ids:
        vals = energies[targets == c]
        rows.append(dict(cid=int(c), energy_mean=float(vals.mean()),
                         energy_std=float(vals.std()), n_imgs=int(len(vals))))
    df = pd.DataFrame(rows)

    ana = ROOT / args.analysis_dir

    # 先把逐类能量表落盘：这部分才是本脚本的主要产物，不能因为
    # 第二部分（需要外部 dynamics CSV）缺文件而丢掉。
    out_probe = ana / f"energy_probe_{ckpt.stem}.csv"
    out_probe.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_probe, index=False)
    print(f"[OK] 逐类能量表 -> {out_probe}  ({len(df)} 个 D 类)")

    # 第二部分：与发现动力学做相关分析。
    # 文件名不能写死：换 run tag（如 ResNet-50 的 exp1_joda_b60_r50fl_s0）后就对不上了。
    dyn_j = (Path(args.dynamics_joda) if args.dynamics_joda
             else ana / f"{ckpt.parent.name}_dynamics.csv")
    rand_tag = ckpt.parent.name.replace("_joda_", "_random_")
    dyn_r = (Path(args.dynamics_random) if args.dynamics_random
             else ana / f"{rand_tag}_dynamics.csv")
    missing = [p for p in (dyn_j, dyn_r) if not p.exists()]
    if missing:
        print("\n[SKIP] 跳过「能量 × 发现轮次」相关分析：缺少")
        for p in missing:
            print(f"         {p}")
        print("         先跑：python exp/rxrx1/exp1_osal/scripts/analyze_discovery_dynamics.py"
              f" --run {ckpt.parent.name} --split {args.split}")
        print("         或用 --dynamics-joda / --dynamics-random 显式指定。")
        return 0
    j = pd.read_csv(dyn_j)
    r = pd.read_csv(dyn_r)
    m = df.merge(j[["cid", "first_hit", "promote", "hits_end"]], on="cid") \
          .merge(r[["cid", "first_hit", "promote"]], on="cid", suffixes=("_j", "_r"))

    print(f"\nD 类数: {len(m)}  能量均值(全体): {m.energy_mean.mean():.4f}  "
          f"std: {m.energy_mean.std():.4f}")

    def sp(a, b):
        return m[[a, b]].dropna().corr(method="spearman").iloc[0, 1]

    print("\n== Spearman 相关（期望：JODA 负相关 = 越像已知类越晚发现；Random ≈ 0）==")
    print(f"  energy vs JODA first_hit : {sp('energy_mean', 'first_hit_j'):+.3f}")
    print(f"  energy vs JODA promote   : {sp('energy_mean', 'promote_j'):+.3f}")
    print(f"  energy vs Random first_hit: {sp('energy_mean', 'first_hit_r'):+.3f}")
    print(f"  energy vs Random promote : {sp('energy_mean', 'promote_r'):+.3f}")

    q_lo, q_hi = m.energy_mean.quantile(0.25), m.energy_mean.quantile(0.75)

    def grp(name, mask):
        g = m[mask]
        if not len(g):
            return
        print(f"  {name:28s} n={len(g):3d}  mean_energy={g.energy_mean.mean():+.4f}  "
              f"median={g.energy_mean.median():+.4f}")

    print("\n== 分组平均能量（越低=越像已知类）==")
    grp("全部 D 类", m.cid.notna())
    grp("JODA 未发现(56)", m.promote_j == 0)
    grp("Random 未发现(29)", m.promote_r == 0)
    grp("JODA 首触第8-9轮(3)", m.first_hit_j >= 8)
    grp("JODA 首触第1-2轮", m.first_hit_j.isin([1, 2]))
    late = m[m.first_hit_j >= 8].sort_values("energy_mean")
    print("\n== JODA 首触 >=8 轮的类明细（含能量分位）==")
    m_sorted = m.sort_values("energy_mean").reset_index(drop=True)
    for _, row in late.iterrows():
        rank = int((m_sorted.energy_mean < row.energy_mean).sum()) + 1
        print(f"  cid={int(row.cid)}  energy={row.energy_mean:+.4f}  "
              f"低能量排名 {rank}/{len(m)}   promote_j={int(row.promote_j)}")

    # 分桶：按 JODA / Random 提升轮次看平均能量
    print("\n== 平均能量 × 提升轮次 ==")
    tab = []
    for rnd in range(1, 10):
        gj = m[m.promote_j == rnd]
        gR = m[m.promote_r == rnd]
        tab.append(dict(round=rnd,
                        joda_n=len(gj), joda_E=round(gj.energy_mean.mean(), 4) if len(gj) else None,
                        rand_n=len(gR), rand_E=round(gR.energy_mean.mean(), 4) if len(gR) else None))
    print(pd.DataFrame(tab).to_string(index=False))

    out = Path(args.out) if args.out else ana / f"energy_trend_{ckpt.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out, index=False)
    print(f"\n[OK] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
