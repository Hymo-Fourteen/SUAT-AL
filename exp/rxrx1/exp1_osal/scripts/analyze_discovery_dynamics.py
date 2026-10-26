#!/usr/bin/env python
"""发现动力学分析（exp1 无 O 线）。

回答"为什么越往后发现的类越难"。

A 部分（默认，CPU，秒级）
    从 stats_file.csv 的 selected_idx 还原 9 轮选择 → 对每个 D 类统计：
    池内图片数 / 首次命中轮 / 第 5 次命中（提升）轮 / 期末累计命中；
    与 log.txt 的 "New classes:" 逐轮交叉验证。

B 部分（--acc，需要 GPU，约 3-5 分钟）
    在 final checkpoint 上对 id_test 逐类算准确率。
    标签→输出索引的映射必须复刻 JODA 的 AlteredDataset.set_map 规则：
        index = ind_classes 列表中该类的位置（= [0..I-1] + 各轮提升类的追加顺序），
    而不是原始标签本身——直接 `pred == label` 会把所有提升类都算错。

用法::

    python exp/rxrx1/exp1_osal/scripts/analyze_discovery_dynamics.py \
        --run exp/rxrx1/exp1_osal/results/exp1_random_b60_s0 [--acc]

结果：控制台台账 + results/_analysis/<run>_dynamics.csv（逐类明细）。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.rxrx1.common.splits import load_split  # noqa: E402
from exp.rxrx1.common.rxrx1_dataset import build_pool_and_splits  # noqa: E402

# 协议默认值（仅在 run 的 arg_config.json 缺失时使用）。
# 不要在分析函数里写死 1000 / 5：smoke 的 query_size=200、expanding_th=2，
# 换 ResNet-50 正式跑也可能调整；写死会直接断言失败或静默算错提升轮次。
DEFAULT_QUERY_SIZE = 1000
DEFAULT_EXPANDING_TH = 5


def _rel(p: Path) -> str:
    """相对仓库根显示；不在仓库内则原样返回（--out 允许指到 /tmp）。"""
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def run_params(run_dir: Path) -> dict:
    """从 run 目录的 arg_config.json 读本 run 的协议参数。"""
    cfg = {}
    p = Path(run_dir) / "arg_config.json"
    if p.exists():
        try:
            cfg = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    return {
        "query_size": int(cfg.get("query_size", DEFAULT_QUERY_SIZE)),
        "expanding_th": int(cfg.get("expanding_th", DEFAULT_EXPANDING_TH)),
    }


def load_selections(run_dir: Path):
    csv.field_size_limit(10**9)
    df = pd.read_csv(run_dir / "stats_file.csv")
    sels = []
    for s in df["selected_idx"].dropna().tolist():
        nums = [int(x) for x in re.findall(r"-?\d+", str(s))]
        if nums:
            sels.append(nums)
    return sels


def load_log_events(run_dir: Path):
    text = (run_dir / "log.txt").read_text(errors="ignore")
    return [
        [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        for m in re.finditer(r"New classes: \[([^\]]*)\]", text)
    ]


def hits_analysis(run_dir: Path, split, image_root: Path):
    built = build_pool_and_splits(split=split, image_root=image_root, verify_files=False)
    targets = np.array([r[1] for r in built["pool_records"]], dtype=np.int64)
    n_ind = len(split["class_roles"]["ind_original_class_ids"])
    d_ids = np.unique(targets[targets >= n_ind])
    pool_cnt = {int(c): int((targets == c).sum()) for c in d_ids}

    params = run_params(run_dir)
    q = params["query_size"]
    t_e = params["expanding_th"]
    sels = load_selections(run_dir)
    hits, first, prom = Counter(), {}, {}
    new_per_sel = []
    for r, sel in enumerate(sels, start=1):
        # 注意：**不能**断言 == query_size。JODA 过滤掉 far-OOD 候选后，
        # 若剩余候选不足 query_size，实际选中数会少于请求数（属正常行为，
        # 例如冒烟 cycle 1 的 precision=0.845 → 只选出 175/200）。
        # 只有"多于请求数"才说明 selected_idx 解析出错。
        if len(sel) > q:
            raise AssertionError(
                f"第 {r} 轮选择长度 {len(sel)} > query_size {q}（selected_idx 解析可能出错）"
            )
        if len(sel) < q:
            print(f"  [NOTE] 第 {r} 轮实际选中 {len(sel)} < query_size {q}"
                  f"（过滤后候选不足，正常）")
        st = targets[np.asarray(sel)]
        c = Counter(int(x) for x in st if x >= n_ind)
        new = []
        for cid, k in c.items():
            hits[cid] += k
            first.setdefault(cid, r)
            if hits[cid] >= t_e and cid not in prom:
                prom[cid] = r
                new.append(cid)
        new_per_sel.append(new)

    log_events = load_log_events(run_dir)
    ok = len(log_events) == len(new_per_sel) and all(
        set(a) == set(b) for a, b in zip(new_per_sel, log_events)
    )
    rows = [
        dict(
            cid=int(c),
            pool_imgs=pool_cnt[int(c)],
            first_hit=first.get(int(c), 0),
            promote=prom.get(int(c), 0),
            hits_end=hits.get(int(c), 0),
        )
        for c in d_ids
    ]
    return pd.DataFrame(rows), new_per_sel, log_events, ok, n_ind


def print_part_a(run_name, dfa, new_per_sel, log_events, ok):
    n_all = len(dfa)
    promoted = dfa[dfa.promote > 0]
    un = dfa[dfa.promote == 0]
    print(f"\n### A 部分（命中台账）· {run_name}")
    print("逐轮新增(由 selected_idx 还原):", [len(x) for x in new_per_sel])
    print("逐轮新增(由 log 交叉验证)  :", [len(x) for x in log_events], "一致:", ok)
    print(f"提升 {len(promoted)}/{n_all}；未提升 {len(un)}")
    print(f"全体 D 类池内图片数: mean={dfa.pool_imgs.mean():.1f} "
          f"min={dfa.pool_imgs.min()} max={dfa.pool_imgs.max()}")

    tab = []
    for r, g in promoted.groupby("promote"):
        tab.append(
            dict(
                round=int(r),
                n=len(g),
                pool_mean=round(g.pool_imgs.mean(), 1),
                hits_end_mean=round(g.hits_end.mean(), 1),
                first_same=round((g.first_hit == r).mean(), 2),
                first_before=round((g.first_hit < r).mean(), 2),
                exposure=10 - int(r),  # 该批类在 final 前经历的训练轮数（含 final）
            )
        )
    if tab:
        print(pd.DataFrame(tab).to_string(index=False))
    if len(un):
        print(f"未提升类: n={len(un)} pool_mean={un.pool_imgs.mean():.1f} "
              f"hits_mean={un.hits_end.mean():.2f} max_hits={int(un.hits_end.max())} "
              f"首命中轮分布={dict(sorted(Counter(un.first_hit).items()))}")
    if len(promoted) > 1:
        c1 = promoted[["promote", "pool_imgs"]].corr(method="spearman").iloc[0, 1]
        c2 = promoted[["promote", "hits_end"]].corr(method="spearman").iloc[0, 1]
        print(f"spearman(promote, pool_imgs)={c1:.3f}  spearman(promote, hits_end)={c2:.3f}")
    fh = dfa[dfa.first_hit > 0].groupby("first_hit").size()
    print("首次命中轮分布(有命中的类):", dict(fh.items()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="exp/rxrx1/exp1_osal/configs/splits/B60_s0.json")
    ap.add_argument("--image-root", default="data/wilds/rxrx1_v1.0")
    ap.add_argument("--acc", action="store_true", help="附加 B 部分（GPU）")
    ap.add_argument("--out", default=None, help="CSV 输出目录（默认 results/_analysis）")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    image_root = (ROOT / args.image_root).resolve() if not Path(args.image_root).is_absolute() \
        else Path(args.image_root)
    split = load_split(ROOT / args.split if not Path(args.split).is_absolute() else Path(args.split))

    dfa, new_per_sel, log_events, ok, n_ind = hits_analysis(run_dir, split, image_root)
    print_part_a(run_dir.name, dfa, new_per_sel, log_events, ok)

    out_dir = Path(args.out) if args.out else ROOT / "exp/rxrx1/exp1_osal/results/_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.acc:
        import torch
        from torch.utils.data import DataLoader

        from exp.rxrx1.common.eval_offline import (
            load_checkpoint, model_name_from_run, pick_device)
        from exp.rxrx1.common.rxrx1_dataset import RxRx1ImageListDataset, split_records
        from exp.rxrx1.common.transforms import EVAL_TRANSFORM

        pos_list = list(range(n_ind))
        for ev in log_events:
            pos_list += ev
        pos = {c: i for i, c in enumerate(pos_list)}
        C = len(pos)

        device = pick_device("auto", need_gb=3.0)
        ck = run_dir / "checkpoint.model"
        # 骨干名从 arg_config.json 读，不写死：换 ResNet-50 后硬编码会 size mismatch
        backbone = model_name_from_run(run_dir)
        model = load_checkpoint(ck, device, backbone, C)
        head = int(model.clsmodel.linear.weight.shape[0])
        print(f"\n### B 部分（逐类准确率）· {run_dir.name}")
        print(f"  backbone={backbone}（读自 arg_config.json）")
        print(f"checkpoint head={head} vs 日志重建 C={C} ->",
              "OK" if head == C else "!! 不一致")

        recs = split_records(split, image_root, "id_test")
        ds = RxRx1ImageListDataset(recs, image_root=image_root,
                                   transform=EVAL_TRANSFORM, use_memmap="auto")
        dl = DataLoader(ds, batch_size=64, num_workers=8,
                        pin_memory=(device.type == "cuda"))
        lut = np.full(4096, -1, dtype=np.int64)
        for c, i in pos.items():
            lut[c] = i

        cor = np.zeros(C); cnt = np.zeros(C)
        n_sub = 0; cor_sub = 0
        model.eval()
        with torch.no_grad():
            for x, y in dl:
                x = x.to(device, non_blocking=True)
                out = model(x)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                pred = logits.argmax(1).cpu().numpy()
                y = np.asarray(y)
                idx = lut[y]
                m = idx >= 0
                n_sub += int(m.sum())
                hit = pred[m] == idx[m]
                cor_sub += int(hit.sum())
                np.add.at(cnt, idx[m], 1)
                np.add.at(cor, idx[m][hit], 1)

        micro = cor_sub / n_sub
        has = cnt > 0
        bal_all = float((cor[has] / cnt[has]).mean())
        dfa = dfa.copy()
        dfa["test_recall"] = [float(cor[pos[c]] / cnt[pos[c]]) if (pos.get(c, -1) >= 0 and cnt[pos[c]] > 0) else np.nan for c in dfa.cid]
        promoted = dfa[dfa.promote > 0]
        bal_prom = float(promoted.test_recall.mean())
        stats = pd.read_csv(run_dir / "stats_file.csv")
        t_acc = float(pd.to_numeric(stats["test_acc"], errors="coerce").dropna().iloc[-1])
        t_avg = float(pd.to_numeric(stats["test_avg_acc"], errors="coerce").dropna().iloc[-1])
        print(f"微平均(子集) = {micro:.6f}（stats test_acc = {t_acc:.6f}）")
        print(f"bal_acc(全部 {C} 个已知类) = {bal_all:.6f} -> "
              f"(C/1139)*bal = {C/1139*bal_all:.6f}（stats avg_acc = {t_avg:.6f}）")
        print(f"bal_acc(仅提升类 {len(promoted)}) = {bal_prom:.6f}")

        tab = []
        for r, g in promoted.groupby("promote"):
            tab.append(dict(round=int(r), n=len(g),
                            recall_mean=round(g.test_recall.mean(), 4),
                            recall_med=round(g.test_recall.median(), 4),
                            exposure=10 - int(r)))
        print(pd.DataFrame(tab).to_string(index=False))
        c1 = promoted[["promote", "test_recall"]].corr(method="spearman").iloc[0, 1]
        print(f"spearman(promote_round, test_recall) = {c1:.3f}")

    out_csv = out_dir / f"{run_dir.name}_dynamics.csv"
    dfa.to_csv(out_csv, index=False)
    print(f"\n[OK] 逐类明细 -> {_rel(out_csv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
