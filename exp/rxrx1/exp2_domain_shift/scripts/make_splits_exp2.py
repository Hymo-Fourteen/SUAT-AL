#!/usr/bin/env python
"""生成并冻结**实验二（跨批次域偏移纯 AL）** 的划分文件。

与实验一的区别
--------------
实验一按**类别**切 I/D/O（OSDAL）；实验二只做**纯 InD 的主动学习**，
所以这里的划分是：

* ``pure``        —— 全部 1,139 类都是 InD，**没有** Discovery 类，**没有** far-OOD；
* ``pure_smoke``  —— 只取前 24 个 treatment 类，用于 CPU 上分钟级跑通链路。

两个方案共用同一套 WILDS split 规则（``common/splits.py::SPLIT_RULES``）：

* ``pool``      = ``dataset == train & site == 1``  → AL 池（40,612 张）
* ``id_test``   = ``dataset == train & site == 2``  → 同分布测试（离线补算 ``acc_id``）
* ``ood_val``   = ``dataset == val``                → 域偏移验证（4 个未见实验）
* ``ood_test``  = ``dataset == test``               → 域偏移测试（14 个未见实验）

> ⚠️ 由 `common/rxrx1_dataset.py::load_rxrx1` 的约定，loader 返回的
> **``validation_set`` 是 ``ood_val``**、**``test_set`` 是 ``id_test``**。
> 实验二的主指标 ``acc_ood`` 需要 ``ood_test``，因此由
> ``scripts/run.py`` 通过 ``data_config.eval_split`` 指定、或在离线评测里补算
> （见 ``common/eval_offline.py``）。这是实验二相对实验一的一个必须显式处理的点。

用法::

    python exp/rxrx1/exp2_domain_shift/scripts/make_splits_exp2.py
    python exp/rxrx1/exp2_domain_shift/scripts/make_splits_exp2.py --only pure_s0

划分一旦用于正式实验就**不应再改动**（改动等于换了实验设定）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp.rxrx1.common.splits import (  # noqa: E402
    build_split_dict,
    load_metadata,
    save_split,
)

DEFAULT_OUT = Path("exp/rxrx1/exp2_domain_shift/configs/splits")
DEFAULT_DATA = Path("data/wilds/rxrx1_v1.0")

# (文件名, 方案, initial_per_class, seed)
DEFAULT_SPECS = [
    # 冒烟：24 类纯 InD，每类 5 张初始标注（共 120 张）——足够看到学习信号，
    # 又小到能在 CPU 上分钟级跑完。
    ("pure_smoke_s0", "pure_smoke", 5, 0),
    # 正式：1139 类纯 InD，按 design.md §3.3 取 **1 张/类 = 1,139** 作初始标注集。
    # 三个 seed 各自冻结一份，避免初始集在 seed 间被意外共享。
    ("pure_s0", "pure", 1, 0),
    ("pure_s1", "pure", 1, 1),
    ("pure_s2", "pure", 1, 2),
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", default=str(DEFAULT_DATA),
                        help="RxRx1 数据根目录（含 metadata.csv 与 images/）")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录")
    parser.add_argument("--only", default=None, help="只生成指定文件名（不含 .json）")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_absolute():
        root = REPO_ROOT / root
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    if not root.is_dir():
        print(f"[错误] 数据根目录不存在: {root}", file=sys.stderr)
        return 2

    meta = load_metadata(root)
    print(f"metadata: {len(meta)} 行，{meta['sirna_id'].nunique()} 个类别")
    print(f"输出目录: {out_dir}\n")

    wrote = 0
    for name, scheme, ipc, seed in DEFAULT_SPECS:
        if args.only and name != args.only:
            continue
        # 实验二没有 far-OOD：split 里 far_ood 为 null。
        split = build_split_dict(
            meta,
            scheme,
            seed=seed,
            initial_per_class=ipc,
            far_ood=None,
            metadata_path=str((root / "metadata.csv").relative_to(REPO_ROOT))
            if root.is_relative_to(REPO_ROOT) else str(root / "metadata.csv"),
        )
        path = save_split(split, out_dir / f"{name}.json")
        c = split["meta"]["counts"]
        print(
            f"[写出] {path.relative_to(REPO_ROOT)}\n"
            f"       方案={scheme:11s} I={c['I']:5d} D={c['D']} "
            f"池={c['pool_images']:6d}  L0={c['L0']:5d}  "
            f"id_test={c['id_test_images_experiment']:6d}  "
            f"ood_val={c['ood_val_images_experiment']:5d}  "
            f"ood_test(全量)={c['ood_test_images_all_classes']:6d}"
        )
        wrote += 1

    if wrote == 0:
        print("[警告] 没有生成任何划分（--only 是否写错？）", file=sys.stderr)
        return 1
    print(f"\n完成：{wrote} 份划分。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
