"""指标计算，严格实现 `baseline/METRICS.md` 的 E1–E12。

命名规则（**唯一口径**）
------------------------
``{split}/{measure}_{agg}_{class_space}``。本模块只负责**给定预测**产出指标，
不关心 split 名；调用方把结果写进长表的一行（`split` 是独立列）。

三个类空间（``class_space``）
----------------------------
``all``    分母 = 全部样本；宏平均遍历全部 1,139 类
``ind``    分母 = 真值 ∈ InD 的样本；宏平均遍历 InD 类
``disc``   分母 = 真值 ∈ D 的样本；宏平均遍历 D 类
``known``  分母 = 真值 ∈ 模型输出空间的样本（⚠️ 仅兼容旧报告，会系统性偏高）

重要约定
--------
* ``logits`` 的列是**模型输出空间**；``out_to_full`` 把它映射回 0..1138 的
  全类标签空间。闭集实验里它就是恒等映射。
* 真值不在输出空间时（如 AL 中未发现的类）：判错、``rank`` 记 ``n_out+1``、
  ``nll`` 用 ``eps`` 截断（默认 1e-12 ⇒ NLL≈27.6），等价于"不可能对"。
* ``nll`` / ``ece`` 在**模型自身的输出空间**上算 softmax —— 这是模型"相信"的
  分布，也是 energy 打分所用的分布。
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np

N_CLASSES = 1139

CLASS_SPACES = ("all", "ind", "disc", "known")


# --------------------------------------------------------------------- 工具 --

def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def l2_normalize(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, eps)


def anisotropy(X: np.ndarray) -> float:
    """E9 · 各向异性 ‖μ‖ / mean‖x‖。实测 DINOv3 为 0.89（强各向异性）。"""
    X = np.asarray(X, dtype=np.float64)
    return float(np.linalg.norm(X.mean(0)) / max(np.linalg.norm(X, axis=1).mean(), 1e-12))


def size_tiers(class_sizes: np.ndarray, n_tiers: int = 3) -> np.ndarray:
    """E12 · 按类样本数升序把 1,139 类等分成 ``n_tiers`` 档，返回每类的档号(0..)。

    ``class_sizes``: 长度 1,139 的数组，下标 = 全类标签，值 = 该类在
    ``train_site1`` 中的样本数。
    """
    sizes = np.asarray(class_sizes, dtype=np.int64)
    order = np.argsort(sizes, kind="stable")
    tiers = np.empty(len(sizes), dtype=np.int8)
    for k, chunk in enumerate(np.array_split(order, n_tiers)):
        tiers[chunk] = k
    return tiers


def _mask_for(class_space: str, y_true: np.ndarray, in_out: np.ndarray,
              ind_set: np.ndarray, disc_set: np.ndarray) -> np.ndarray:
    """返回 class_space 对应的**样本**掩码。"""
    if class_space == "all":
        return np.ones(len(y_true), dtype=bool)
    if class_space == "ind":
        return ind_set[y_true]
    if class_space == "disc":
        return disc_set[y_true]
    if class_space == "known":
        return in_out
    raise ValueError(f"未知 class_space: {class_space!r}；可用 {CLASS_SPACES}")


def _class_set_mask(class_space: str, ind_set: np.ndarray,
                    disc_set: np.ndarray, present: np.ndarray) -> np.ndarray:
    """返回 class_space 对应的**类**掩码（用于宏平均遍历）。"""
    if class_space == "all":
        return np.ones(N_CLASSES, dtype=bool)
    if class_space == "ind":
        return ind_set
    if class_space == "disc":
        return disc_set
    if class_space == "known":
        return present
    raise ValueError(f"未知 class_space: {class_space!r}")


# --------------------------------------------------------------- 核心计算 --

def compute_metrics(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    out_to_full: Optional[np.ndarray] = None,
    experiments: Optional[np.ndarray] = None,
    cell_types: Optional[np.ndarray] = None,
    ind_ids: Optional[Iterable[int]] = None,
    class_sizes: Optional[np.ndarray] = None,
    ece_bins: int = 15,
    eps: float = 1e-12,
    n_size_tiers: int = 3,
) -> Dict[str, float]:
    """一次算齐 METRICS.md 里的 P1/P2 + S1–S13 全部指标。

    Parameters
    ----------
    logits : (N, n_out) 模型原始输出
    y_true : (N,) 真值，**全类标签空间** 0..1138
    out_to_full : (n_out,) 输出列 → 全类标签；``None`` 表示恒等（n_out=1139）
    experiments : (N,) 用于 ``exp_mean/worst/std``
    cell_types : (N,) 用于 ``ct_<NAME>``
    ind_ids : InD 类别的全类标签（696 个）；``None`` 则跳过所有 ``_ind``
    class_sizes : (1139,) 每类在 train_site1 的样本数，用于 ``size_t*``
    """
    lg = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n, n_out = lg.shape

    if out_to_full is None:
        if n_out != N_CLASSES:
            raise ValueError(
                f"out_to_full=None 时要求 n_out=={N_CLASSES}，实际 {n_out}；"
                f"请显式传入列→全类标签的映射")
        out_to_full = np.arange(N_CLASSES)
    out_to_full = np.asarray(out_to_full, dtype=np.int64)

    # 全类 -> 输出列（-1 表示不在输出空间）
    full_to_out = np.full(N_CLASSES, -1, dtype=np.int64)
    full_to_out[out_to_full] = np.arange(n_out)

    probs = softmax(lg)
    pred_out = lg.argmax(axis=1)
    pred_full = out_to_full[pred_out]
    correct = pred_full == y

    col = full_to_out[y]                       # 真值所在的输出列；-1 = 不在
    in_out = col >= 0

    ind_set = np.zeros(N_CLASSES, dtype=bool)
    if ind_ids is not None:
        ind_set[np.asarray(list(ind_ids), dtype=np.int64)] = True
    disc_set = ~ind_set if ind_ids is not None else np.zeros(N_CLASSES, dtype=bool)

    present = np.zeros(N_CLASSES, dtype=bool)
    present[out_to_full] = True                # 模型能输出的类

    out: Dict[str, float] = {"n_eval": float(n)}

    # ---------------- E1/E2 · top-k 微平均 ----------------
    topk_max = 5
    top5_cols = np.argsort(-probs, axis=1)[:, :topk_max]
    top5_full = out_to_full[top5_cols]         # (N, 5)
    hit1 = correct
    hit5 = (top5_full == y[:, None]).any(axis=1)

    for cs in CLASS_SPACES:
        m = _mask_for(cs, y, in_out, ind_set, disc_set)
        if m.sum() == 0:
            continue
        out[f"top1_micro_{cs}"] = float(hit1[m].mean())
        out[f"top5_micro_{cs}"] = float(hit5[m].mean())

    # ---------------- E3/E4 · 宏召回 / 宏 F1 ----------------
    # 分母**固定**为 |C_S|（all=1139 / ind=696 / disc=443 / known=输出空间类数）：
    # 某类在该评估集里没有样本时（如只含 InD 的子集上的 D 类），召回记 0。
    # 这样 recall_macro_all 与 OSDAL 的 `Avg Acc = C_known/1139 x macro_recall` 严格等价。
    for cs in CLASS_SPACES:
        m = _mask_for(cs, y, in_out, ind_set, disc_set)
        if m.sum() == 0:
            continue
        ys, ps = y[m], pred_full[m]
        cnt = np.bincount(ys, minlength=N_CLASSES)
        tp = np.bincount(ys[ps == ys], minlength=N_CLASSES)
        fp = np.bincount(ps, minlength=N_CLASSES) - tp
        fn = cnt - tp
        cmask = _class_set_mask(cs, ind_set, disc_set, present)
        n_cls = int(cmask.sum())
        if n_cls == 0:
            continue
        # 无支撑的类：分子 0、分母 1 -> 召回 0，自然参与固定分母的平均
        rec = np.where(cmask, tp / np.maximum(cnt, 1), 0.0)
        denom = 2 * tp + fp + fn
        f1 = np.where(cmask & (denom > 0), 2 * tp / np.maximum(denom, 1), 0.0)
        out[f"recall_macro_{cs}"] = float(rec.sum() / n_cls)
        out[f"f1_macro_{cs}"] = float(f1.sum() / n_cls)
        out[f"n_classes_{cs}"] = float(n_cls)

    # ---------------- E5 · 真值类平均名次 ----------------
    # rank = 1 + #{j: p_j > p_{y}}；真值不在输出空间时记 n_out+1
    rank = np.full(n, n_out + 1, dtype=np.int64)
    if in_out.any():
        gi = np.nonzero(in_out)[0]
        pt = probs[gi, col[gi]][:, None]
        rank[gi] = 1 + (probs[gi] > pt).sum(axis=1)
    for cs in ("all", "ind", "disc"):
        m = _mask_for(cs, y, in_out, ind_set, disc_set)
        if m.sum():
            out[f"rank_micro_{cs}"] = float(rank[m].mean())

    # ---------------- E6 · 负对数似然 ----------------
    nll = np.full(n, -np.log(eps), dtype=np.float64)
    if in_out.any():
        gi = np.nonzero(in_out)[0]
        nll[gi] = -np.log(np.maximum(probs[gi, col[gi]], eps))
    for cs in ("all", "ind", "disc"):
        m = _mask_for(cs, y, in_out, ind_set, disc_set)
        if m.sum():
            out[f"nll_micro_{cs}"] = float(nll[m].mean())

    # ---------------- E7 · 期望校准误差（15 等宽分箱） ----------------
    conf = probs.max(axis=1)
    bins = np.clip((conf * ece_bins).astype(int), 0, ece_bins - 1)
    for cs in ("all", "ind"):
        m = _mask_for(cs, y, in_out, ind_set, disc_set)
        if m.sum() == 0:
            continue
        ece = 0.0
        for b in range(ece_bins):
            mb = m & (bins == b)
            k = int(mb.sum())
            if k == 0:
                continue
            ece += k / m.sum() * abs(hit1[mb].mean() - conf[mb].mean())
        out[f"ece_micro_{cs}"] = float(ece)

    # ---------------- E10 · 按 experiment 分组 ----------------
    if experiments is not None:
        exps = np.asarray(experiments)
        vals = []
        for e in np.unique(exps):
            m = exps == e
            if m.sum():
                vals.append(float(hit1[m].mean()))
        if vals:
            v = np.asarray(vals)
            out["top1_exp_mean_all"] = float(v.mean())
            out["top1_exp_worst_all"] = float(v.min())
            out["top1_exp_std_all"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            out["n_experiments"] = float(len(v))

    # ---------------- E11 · 按 cell_type 分组 ----------------
    if cell_types is not None:
        cts = np.asarray(cell_types)
        for name in np.unique(cts):
            m = cts == name
            if m.sum():
                out[f"top1_ct_{name}_all"] = float(hit1[m].mean())

    # ---------------- E12 · 按类规模分档 ----------------
    if class_sizes is not None:
        tiers = size_tiers(np.asarray(class_sizes), n_size_tiers)
        for k in range(n_size_tiers):
            cmask = (tiers == k)
            ms = cmask[y]
            if ms.sum() == 0:
                continue
            ys, ps = y[ms], pred_full[ms]
            cnt = np.bincount(ys, minlength=N_CLASSES)
            tp = np.bincount(ys[ps == ys], minlength=N_CLASSES)
            n_cls = int(cmask.sum())
            if n_cls:
                rec = np.where(cmask, tp / np.maximum(cnt, 1), 0.0)
                out[f"recall_macro_size_t{k+1}_all"] = float(rec.sum() / n_cls)

    return out


# ------------------------------------------------------- E8 · 免训练 kNN --

def knn_metrics(
    gallery_X: np.ndarray,
    gallery_y: np.ndarray,
    query_X: np.ndarray,
    query_y: np.ndarray,
    *,
    ks: Sequence[int] = (1, 5),
    ind_ids: Optional[Iterable[int]] = None,
    class_space: str = "ind",
    batch: int = 512,
) -> Dict[str, float]:
    """E8 · 免训练的 kNN 命中率（cosine，特征 L2 归一化后）。

    ``train_site1`` 特征当 gallery，目标 split 当 query。这是把
    "backbone 弱" 与 "头没训好" 分开的唯一干净手段。
    """
    G = l2_normalize(np.asarray(gallery_X, dtype=np.float32))
    Q = l2_normalize(np.asarray(query_X, dtype=np.float32))
    gy = np.asarray(gallery_y, dtype=np.int64)
    qy = np.asarray(query_y, dtype=np.int64)

    if ind_ids is not None and class_space == "ind":
        ind = np.zeros(N_CLASSES, dtype=bool)
        ind[np.asarray(list(ind_ids), dtype=np.int64)] = True
        keep = ind[qy]
        Q, qy = Q[keep], qy[keep]

    kmax = max(ks)
    hits = {k: 0 for k in ks}
    n = len(qy)
    for i in range(0, n, batch):
        sim = Q[i:i + batch] @ G.T                      # (b, M)
        idx = np.argpartition(-sim, kmax - 1, axis=1)[:, :kmax]
        # argpartition 不保序，按相似度重排
        rows = np.arange(len(idx))[:, None]
        idx = idx[rows, np.argsort(-sim[rows, idx], axis=1)]
        pred = gy[idx]                                   # (b, kmax)
        for k in ks:
            hits[k] += int((pred[:, :k] == qy[i:i + batch, None]).any(axis=1).sum())
    return {f"knn{k}_micro_{class_space}": hits[k] / max(n, 1) for k in ks} | {
        "n_eval": float(n)}


# ------------------------------------------------------- 旧接口（兼容 01） --

def legacy_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                   experiments: Sequence[str], num_classes: int) -> Dict[str, float]:
    """2026-12 之前的四指标（`acc` / `balanced_acc` / `f1_macro` / 分组结果）。

    仅为 `01_probing` 的历史脚本保留。**新代码请用** `compute_metrics`；
    本函数的输出名不符合 METRICS.md，不得写进 2026-12-13 之后的报告。
    """
    from sklearn.metrics import balanced_accuracy_score, f1_score

    labels = list(range(num_classes))
    out: Dict[str, float] = {
        "acc": float((y_pred == y_true).mean()),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
    }
    exp_arr = np.asarray(experiments)
    per_exp = {str(e): float((y_pred[exp_arr == e] == y_true[exp_arr == e]).mean())
               for e in np.unique(exp_arr)}
    out["acc_avg_exp"] = float(np.mean(list(per_exp.values())))
    out["acc_worst_exp"] = float(np.min(list(per_exp.values())))
    out["n_experiments"] = len(per_exp)
    recalls = [float((y_pred[y_true == c] == c).mean())
               for c in labels if (y_true == c).sum() > 0]
    out["n_classes_present"] = len(recalls)
    out["n_zero_recall"] = int(sum(1 for r in recalls if r == 0.0))
    out["recall_median"] = float(np.median(recalls)) if recalls else float("nan")
    return out
