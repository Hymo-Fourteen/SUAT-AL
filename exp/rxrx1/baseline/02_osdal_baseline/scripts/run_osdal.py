#!/usr/bin/env python
"""02 · OSDAL baseline —— JodaLite vs Random（在预计算特征上跑完整 9 轮 AL）。

协议（B60 OSDAL，参数详见 ``design/protocol.md``）
--------------------------------------------------
* 池 U = `train/site1` 全部 40,612 张（1,139 类）
* InD I = 696 类（665 treatment + 31 control），D = 其余 443 类（near-OOD，可发现）
* 初始标注 L0 = 5 张/InD 类 = 3,480
* 查询 q = 1,000/轮，`--cycles 9` 轮 = cycle0 训练 + 8 次查询 ⇒ 最终 11,480
* 新类提升阈值 t_e = 5：某 D 类累计标注数达到 t_e 即并入已知类集，分类头扩容

两个臂**只在选择器上不同**，其余（分类器结构、优化器、早停、评测）完全共用
`exp/rxrx1/baseline/common/` 的实现。

为什么跑在缓存特征上
--------------------
backbone 冻结 ⇒ 每张图的 768 维特征只需算一次（`common/build_features.py`）。
若走 JODA 的图像管线，按实测 42 img/s 估算 9 轮 × 2 臂 ≈ 180 小时；
预计算后整轮 AL 是分钟级，使"多 seed、双臂、9 轮"在实测预算内可行。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_curve

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp.rxrx1.baseline.common import (  # noqa: E402
    compute_metrics, l2_normalize, train_probe)

DEFAULT_CACHE = (REPO_ROOT / "exp" / "rxrx1" / "baseline" / "feature_extraction"
                 / "features")
DEFAULT_IND = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "configs" / "ind696.json"
DEFAULT_OUT = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "02_osdal_baseline" / "results"

ARMS = ("JodaLite", "Random")

# `joda_lite_select` 返回的 info 键 -> METRICS.md §2.4 的规范列名
_SEL_COL = {
    "n_unlabeled": "al_sel_n_unlabeled",
    "n_candidates_kept": "al_sel_kept",          # A8
    "n_topup": "al_sel_n_topup",
    "energy_mean": "al_sel_energy_mean",         # A6
    "energy_std": "al_sel_energy_std",           # A6
    "threshold": "al_sel_threshold",             # A7
    "score_max": "al_sel_score_max",
    "score_min": "al_sel_score_min",
}


# ---------------------------------------------------------------- 数据装载 --

def load_split(cache_dir: Path, split: str, norm: str = "imagenet") -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读缓存并**就地做 L2 归一化**，返回 ``(X, y, experiments, cell_types)``。

    路径为 ``<cache>/<norm>/<split>.npz``：一种归一化方案占一个子目录
    （见 `common/build_features.py: cache_path`）。
    """
    f = cache_dir / norm / f"{split}.npz"
    if not f.is_file():
        raise FileNotFoundError(
            f"缺少特征缓存 {f}\n请先运行:\n"
            f"  python exp/rxrx1/baseline/common/build_features.py --splits "
            f"train_site1 train_site2 val test --norm {norm}")
    d = np.load(f, allow_pickle=True)
    return (l2_normalize(d["X"].astype(np.float32)).astype(np.float32),
            d["y"].astype(np.int64), d["experiments"].astype(str),
            d["cell_types"].astype(str))


def build_label_space(ind_ids: List[int], pool_y: np.ndarray):
    """构造 InD 位置映射与 D 类集合。

    Returns
    -------
    ind_pos : dict  原始 sirna_id -> 0..695
    disc_ids : list 可发现类（原始 id），下标即 D 序号
    """
    ind_pos = {int(o): i for i, o in enumerate(ind_ids)}
    disc = sorted({int(v) for v in np.unique(pool_y)} - set(ind_pos))
    return ind_pos, disc


# ------------------------------------------------------------------ 选择器 --

def _logits(model, X: np.ndarray, device, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def joda_lite_select(model, cal_X: np.ndarray, cal_is_ind: np.ndarray,
                     unl_X: np.ndarray, num_known: int, query_size: int,
                     device, use_filter: bool = True,
                     use_balance: bool = True,
                     topup: bool = True) -> Tuple[np.ndarray, Dict]:
    """JodaLite 打分：energy 归一化 + Youden-J 阈值过滤 + Eq.(4) 类平衡。

    语义与 `joda_al/.../energy_balance.py` 逐行对齐，只是把"遍历图像 loader"
    换成"一次矩阵乘"。与 JODA 原实现有两处**已记录**的差异：

    1. 阈值拟合的正类用 `is_ind` 布尔掩码判定，而不是 `label >= num_class`
       —— 因为新类提升后已知类数会增长，数值比较会把部分 D 类误判为已知类。
    2. ``topup=True``（v1.1 新增）：能量过滤后候选不足 ``query_size`` 时，
       从被过滤样本中按分数降序补足配额。JODA 原实现只记日志不补，
       会导致**两臂标注预算不等**（实测 JodaLite 少花 1–7%），
       使 arm 对比出现无法排除的混杂。置 ``topup=False`` 可复现原行为。
    """
    eps = float(np.finfo(np.float32).eps)
    lg_cal = _logits(model, cal_X, device)
    # energy = -logsumexp(logits)
    mx = lg_cal.max(1, keepdims=True)
    e_cal = -(mx[:, 0] + np.log(np.exp(lg_cal - mx).sum(1)))
    pred_cal = lg_cal.argmax(1)

    n_cal = len(e_cal)
    mean, std = float(e_cal.mean()), max(float(e_cal.std()), eps)
    counts = np.bincount(pred_cal, minlength=num_known)[:num_known].astype(np.float64)

    threshold: Optional[float] = None
    if use_filter and 0 < int((~cal_is_ind).sum()) < n_cal:
        pos = (~cal_is_ind).astype(np.float64)
        fpr, tpr, ths = roc_curve(pos, e_cal)
        threshold = float(ths[int((tpr - fpr).argmax())])

    lg_unl = _logits(model, unl_X, device)
    mx = lg_unl.max(1, keepdims=True)
    e_unl = -(mx[:, 0] + np.log(np.exp(lg_unl - mx).sum(1)))
    pred_unl = lg_unl.argmax(1)

    score = (e_unl - mean) / std
    if use_balance and n_cal > 0:
        share = counts[pred_unl] * num_known / n_cal
        score = score - std * (share - 1.0)

    keep = np.ones(len(e_unl), dtype=bool)
    if threshold is not None:
        keep = e_unl < threshold

    kept = np.nonzero(keep)[0]
    if kept.size == 0:                      # 过滤把候选清空 → 退回不过滤
        kept = np.arange(len(e_unl))
        keep = np.ones(len(e_unl), dtype=bool)
    order = kept[np.argsort(score[kept])[::-1]]
    picked = order[:min(query_size, order.size)]

    n_topup = 0
    if topup and picked.size < query_size and picked.size < len(e_unl):
        taken = np.zeros(len(e_unl), dtype=bool)
        taken[picked] = True
        rest = np.nonzero(~taken)[0]
        rest = rest[np.argsort(score[rest])[::-1]]
        need = query_size - picked.size
        fill = rest[:need]
        picked = np.concatenate([picked, fill])
        n_topup = int(fill.size)

    info = {
        "energy_mean": mean, "energy_std": std,
        "threshold": threshold,
        "n_candidates_kept": int(keep.sum()),
        "n_topup": n_topup,
        "n_unlabeled": int(len(e_unl)),
        # 注意：补足进来的是"被过滤掉的高能量样本"，其 score 高于所有留存样本，
        # 因此拼接后的 picked 序列不再单调。这里取整个选中集合的极值，
        # 而不是 picked[0] / picked[-1]（否则会出现 max < min 的假象）。
        "score_max": float(score[picked].max()) if picked.size else float("nan"),
        "score_min": float(score[picked].min()) if picked.size else float("nan"),
    }
    return picked, info


def random_select(unl_X: np.ndarray, query_size: int,
                  rng: np.random.Generator) -> Tuple[np.ndarray, Dict]:
    n = len(unl_X)
    k = min(query_size, n)
    picked = rng.choice(n, size=k, replace=False)
    return picked, {"n_unlabeled": int(n), "n_candidates_kept": int(n)}


# -------------------------------------------------------------------- 评估 --

def evaluate(model, X: np.ndarray, y_full: np.ndarray, known_full: np.ndarray,
             device, *, ind_ids, experiments=None, cell_types=None,
             class_sizes=None) -> Dict[str, float]:
    """按 `baseline/METRICS.md` 算一份完整指标（键名即 measure_agg_class_space）。"""
    lg = _logits(model, X, device)
    return compute_metrics(
        lg, y_full, out_to_full=known_full, experiments=experiments,
        cell_types=cell_types, ind_ids=ind_ids, class_sizes=class_sizes)


# ------------------------------------------------------------------ AL 主循环 --

def run_arm(arm: str, feats: Dict[str, tuple], ind_pos: Dict[int, int],
            disc_ids: List[int], args, seed: int, log,
            class_sizes: Optional[np.ndarray] = None) -> List[Dict]:
    rng = np.random.default_rng(seed)
    n_ind = len(ind_pos)
    disc_pos = {c: n_ind + j for j, c in enumerate(disc_ids)}

    pool_X, pool_y, _, _ = feats["train_site1"]
    n_pool = len(pool_y)
    pool_is_ind = np.array([int(v) in ind_pos for v in pool_y], dtype=bool)
    pool_full = np.array([ind_pos[int(v)] if int(v) in ind_pos else disc_pos[int(v)]
                          for v in pool_y], dtype=np.int64)

    # ---- 初始标注：每个 InD 类随机 5 张 ----
    unlabeled = np.ones(n_pool, dtype=bool)
    init_rows: List[int] = []
    for c in range(n_ind):
        rows = np.nonzero(pool_full == c)[0]
        take = rng.permutation(rows)[:args.init_per_class]
        init_rows.extend(take.tolist())
    init_rows = np.array(init_rows, dtype=np.int64)
    unlabeled[init_rows] = False

    labeled_rows = list(init_rows)          # 已知类训练样本
    cal_rows = list(init_rows)              # 全部已查询样本（含未提升的 D 类）
    disc_hits: Dict[int, List[int]] = defaultdict(list)
    known_order: List[int] = list(ind_pos.keys())   # 原始 id
    known_pos = {o: i for i, o in enumerate(known_order)}

    def full_label_of(orig: int) -> int:
        return ind_pos[orig] if orig in ind_pos else disc_pos[orig]

    rows: List[Dict] = []
    t_start = time.time()

    for cycle in range(args.cycles):
        known_full = np.array([full_label_of(o) for o in known_order], np.int64)
        tr_y = np.array([known_pos[int(pool_y[i])] for i in labeled_rows], np.int64)

        model, info = train_probe(
            pool_X[labeled_rows], tr_y, len(known_order), args.device,
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.cls_batch_size, seed=seed,
            proj_dims=tuple(args.proj_dims) if args.proj_dims else None,
            act="gelu", dropout=args.dropout, optimizer="adamw",
            Xval=feats["val"][0], yval=feats["val"][1],
            eval_every=5, patience=args.patience)

        # ---- 每个 cycle 对 3 个 split 各写一行（长表；split 是独立列）----
        ind_ids_list = list(ind_pos.keys())
        cycle_meta: Dict = {
            "arm": arm, "seed": seed, "cycle": cycle,
            "al_n_known": len(known_order),
            "al_n_discovered": len(known_order) - n_ind,
            "al_n_train": len(labeled_rows),
            "al_budget": len(cal_rows),
            "al_retrain_epoch": info["best_epoch"],
            "al_best_val_acc": info["best_val_acc"],
        }

        # split="train"：训练集自身（只用来判断欠/过拟合，D3）
        Xtr_eval = pool_X[labeled_rows]
        ytr_full = np.array([full_label_of(int(pool_y[i])) for i in labeled_rows],
                            np.int64)
        tr_metrics = evaluate(model, Xtr_eval, ytr_full, known_full,
                              args.device, ind_ids=ind_ids_list,
                              class_sizes=class_sizes)
        rows.append({**cycle_meta, "split": "train", **tr_metrics})

        for split_name in ("train_site2", "test"):
            Xs, ys, exps, cts = feats[split_name]
            yf = np.array([ind_pos[int(v)] if int(v) in ind_pos else disc_pos[int(v)]
                           for v in ys], np.int64)
            metrics = evaluate(model, Xs, yf, known_full, args.device,
                               ind_ids=ind_ids_list, experiments=exps,
                               cell_types=cts, class_sizes=class_sizes)
            rows.append({**cycle_meta, "split": split_name, **metrics})

        log(f"  [{arm} s{seed}] cycle {cycle}: known={len(known_order)} "
            f"train={len(labeled_rows)} budget={len(cal_rows)} "
            f"train_site2 top1_micro_ind={rows[-2]['top1_micro_ind']:.4f} "
            f"test top1_micro_ind={rows[-1]['top1_micro_ind']:.4f} "
            f"test recall_macro_all={rows[-1]['recall_macro_all']:.4f}")

        if cycle == args.cycles - 1 or not unlabeled.any():
            break

        # ---------------- 查询 ----------------
        unl_rows = np.nonzero(unlabeled)[0]
        if arm == "JodaLite":
            cal_is_ind = np.array([bool(pool_is_ind[i]) for i in cal_rows])
            picked_local, sinfo = joda_lite_select(
                model, pool_X[cal_rows], cal_is_ind, pool_X[unl_rows],
                len(known_order), args.query_size, args.device,
                use_filter=not args.no_ood_filter,
                use_balance=not args.no_balance,
                topup=not args.no_topup)
        else:
            picked_local, sinfo = random_select(
                pool_X[unl_rows], args.query_size, rng)
        picked = unl_rows[picked_local]

        n_ind_pick = 0
        for i in picked.tolist():
            orig = int(pool_y[i])
            unlabeled[i] = False
            cal_rows.append(i)
            if orig in ind_pos:
                labeled_rows.append(i)
                n_ind_pick += 1
            elif orig in known_pos:                 # 已提升的 D 类
                labeled_rows.append(i)
            else:
                disc_hits[orig].append(i)
                if args.te > 0 and len(disc_hits[orig]) >= args.te:
                    known_pos[orig] = len(known_order)
                    known_order.append(orig)
                    labeled_rows.extend(disc_hits[orig])
                    log(f"      提升新类 orig_id={orig} → class "
                        f"{known_pos[orig]}（累计 {len(disc_hits[orig])} 张）")

        # 选择器诊断是**按 cycle** 的（与 split 无关），回填到本周期的 3 行
        # 列名严格对齐 `baseline/METRICS.md` §2.4 A5–A9
        sel_cols = {
            "al_sel_precision": n_ind_pick / max(len(picked), 1),
            "al_n_picked": int(len(picked)),
            **{_SEL_COL[k]: v for k, v in sinfo.items() if k in _SEL_COL},
        }
        for r in rows[-3:]:
            r.update(sel_cols)

    log(f"  [{arm} s{seed}] 完成，用时 {(time.time()-t_start)/60:.1f} 分钟")
    return rows


# ---------------------------------------------------------------------- CLI --

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--norm", default="imagenet",
                    choices=["imagenet", "instance", "dataset"])
    ap.add_argument("--ind-config", default=str(DEFAULT_IND))
    ap.add_argument("--out", default=str(DEFAULT_OUT))

    g = ap.add_argument_group("AL 协议")
    g.add_argument("--init-per-class", type=int, default=5)
    g.add_argument("--query-size", type=int, default=1000)
    g.add_argument("--cycles", type=int, default=9)
    g.add_argument("--te", type=int, default=5, help="新类提升阈值，0=关闭发现")
    g.add_argument("--no-ood-filter", action="store_true")
    g.add_argument("--no-balance", action="store_true")
    g.add_argument("--no-topup", action="store_true",
                   help="能量过滤后候选不足 q 时不补足（复现 JODA 原行为，"
                        "但会导致两臂标注预算不等）")

    m = ap.add_argument_group("分类器（01 v0.2c 采用配置）")
    m.add_argument("--proj-dims", nargs="+", type=int, default=[512, 256])
    m.add_argument("--dropout", type=float, default=0.6)
    m.add_argument("--lr", type=float, default=1e-2)
    m.add_argument("--weight-decay", type=float, default=0.05)
    m.add_argument("--epochs", type=int, default=200)
    m.add_argument("--cls-batch-size", type=int, default=1024)
    m.add_argument("--patience", type=int, default=4)
    m.add_argument("--device", default="auto")

    args = ap.parse_args()
    args.cache = Path(args.cache) if Path(args.cache).is_absolute() else REPO_ROOT / args.cache
    args.out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    args.out.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        args.device = torch.device(args.device)

    log_path = args.out / "run.log"
    log_f = open(log_path, "a", buffering=1)
    t0 = time.time()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")

    ind_ids = json.load(open(args.ind_config))["class_ids"]
    log(f"device={args.device}  InD={len(ind_ids)}  cache={args.cache}")
    log(f"protocol: L0={args.init_per_class}/类  q={args.query_size}  "
        f"cycles={args.cycles}  t_e={args.te}")

    feats = {s: load_split(args.cache, s, args.norm) for s in
             ("train_site1", "train_site2", "val", "test")}
    ind_pos, disc_ids = build_label_space(ind_ids, feats["train_site1"][1])

    # 早停用的 val 只保留 InD 样本（与 01 探针的 6,310 口径一致）：
    # 分类头只覆盖已知类，D 类样本无法提供有意义的选择信号。
    Xv, yv, ev, cv = feats["val"]
    keep = np.array([int(v) in ind_pos for v in yv], dtype=bool)
    feats["val"] = (Xv[keep],
                    np.array([ind_pos[int(v)] for v in yv[keep]], np.int64),
                    ev[keep], cv[keep])
    log(f"pool={len(feats['train_site1'][1])}  InD类={len(ind_pos)}  "
        f"D类={len(disc_ids)}  val(InD)={int(keep.sum())}/{len(keep)}")

    # E12 的分档依据：每类在 train_site1 中的样本数（全 1,139 类口径）
    class_sizes = np.bincount(feats["train_site1"][1], minlength=1139)
    log(f"train_site1 每类样本数: min={class_sizes.min()} "
        f"中位={int(np.median(class_sizes))} max={class_sizes.max()}")

    all_rows: List[Dict] = []
    for arm in args.arms:
        for seed in args.seeds:
            log(f"\n===== {arm} · seed {seed} =====")
            all_rows.extend(run_arm(arm, feats, ind_pos, disc_ids, args, seed, log,
                                    class_sizes=class_sizes))

    import csv
    keys = sorted({k for r in all_rows for k in r})
    csv_path = args.out / "osdal_cycles.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in keys})

    cfg = {k: (v if isinstance(v, (str, int, float, bool, list, type(None)))
               else str(v)) for k, v in vars(args).items()}
    (args.out / "run_config.json").write_text(
        json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"\n-> {csv_path}")
    log(f"-> {args.out/'run_config.json'}")
    log(f"总耗时 {(time.time()-t0)/60:.1f} 分钟")
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
