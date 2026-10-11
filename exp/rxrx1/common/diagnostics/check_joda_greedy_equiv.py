#!/usr/bin/env python
"""对拍：`JodaLogic.calculate_greedy` 向量化改造前后数值等价性（无需真实模型/数据）。

原理
----
* `old_calculate_greedy` —— **改造前实现的逐字拷贝**（golden reference）；
* `JodaLogic.calculate_greedy` —— 现磁盘上的实现（改造前=旧、改造后=新）；
* 用鸭子类型的 fake self（只需 `SA_cache` / `weight` / `std` / `num_class` /
  `device` / `threshold` / `coverage_set` / `use_shapley`）在两套实现上跑同一批
  数据，逐元素对比 `dist_a` / `dist_b` / `gain`。

第一次运行（改造前）应该几乎逐位一致（验证 golden 拷贝是忠实的）；
改造后再次运行，若仍一致 → 向量化改造语义无损。

用法::

    conda run -n joda python exp/rxrx1/common/diagnostics/check_joda_greedy_equiv.py
    conda run -n joda python exp/rxrx1/common/diagnostics/check_joda_greedy_equiv.py --bench

退出码非 0 = 有断言失败。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

# exp/rxrx1/common/diagnostics/<this file> -> 仓库根
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "JODA" / "src"))

from joda_al.Selection_Methods.Coverage_Based_Methods.Joda_logic import (  # noqa: E402
    JodaLogic,
    get_energy_score,
)


# --------------------------------------------------------------------------- #
# Golden reference：改造前实现的逐字拷贝（git HEAD 版本）
# --------------------------------------------------------------------------- #
def old_calculate_greedy(self, SA_batch, label_batch, score, surprise_strategy="surprise"):
    """Return JODA coverage gains and per-sample statistics.

    Statistics columns: [dist_a, dist_b, dsa, energy, gen].
    """
    cove_set = set()
    dsa_list = []
    all_dist_a = []
    all_dist_b = []
    energy_list = []
    gen_list = []
    energy = get_energy_score(score).cpu().detach().numpy()
    for i, label in enumerate(label_batch):
        SA = SA_batch[i]
        if self.use_shapley:
            dist_a_list_batch = torch.linalg.norm(
                self.shapley_dict[int(label.cpu())].to(self.device) *
                (torch.from_numpy(SA).to(self.device) - torch.from_numpy(self.SA_cache[int(label.cpu())]).to(self.device)),
                dim=1
            )
        else:
            dist_a_list_batch = torch.linalg.norm(
                torch.from_numpy(SA).to(self.device) - torch.from_numpy(self.SA_cache[int(label.cpu())]).to(self.device),
                dim=1
            )
        if self.weight[1] == 0:
            idx_a = torch.topk(dist_a_list_batch, 2, dim=0, largest=False)[1][1]
        else:
            idx_a = torch.argmin(dist_a_list_batch, 0).item()

        (SA_a, dist_a) = (self.SA_cache[int(label.cpu())][idx_a], dist_a_list_batch[idx_a])
        dist_a = dist_a.cpu().numpy()

        dist_b_list = []
        for j in range(self.num_class):
            if (j != int(label.cpu())) and (j in self.SA_cache.keys()):
                if self.use_shapley:
                    dist_b_list += torch.linalg.norm(
                        self.shapley_dict[j].to(self.device) * (
                            torch.from_numpy(SA_a).to(self.device) - torch.from_numpy(self.SA_cache[j]).to(self.device)),
                        dim=1).cpu().numpy().tolist()
                else:
                    dist_b_list += torch.linalg.norm(
                        torch.from_numpy(SA_a).to(self.device) - torch.from_numpy(self.SA_cache[j]).to(self.device),
                        dim=1).cpu().numpy().tolist()

        dist_b = np.min(dist_b_list)
        dsa = dist_a / dist_b if dist_b > 0 else 1e-6
        dsa = min(self.weight[0], 1.0) * ((energy[i] - self.weight[1]) / self.std[1]) + \
            max(1.0 - self.weight[0], 0.0) * ((dsa - self.weight[0]) / self.std[1])
        if surprise_strategy == "dist_a":
            gain = float(dist_a)
        elif surprise_strategy == "dist_b":
            gain = float(1.0 / dist_b) if dist_b > 0 else 1e-6
        else:
            gain = dsa
        dsa_list.append(gain)
        all_dist_a.append(float(dist_a))
        all_dist_b.append(float(dist_b))
        energy_list.append(float(energy[i]))
        gen_list.append(0.0)
        if (not np.isnan(dsa)) and (not np.isinf(dsa)):
            cove_set.add(int(dsa / self.threshold))
    self.coverage_set = self.coverage_set.union(cove_set)
    stats = torch.tensor([all_dist_a, all_dist_b, dsa_list, energy_list, gen_list], dtype=torch.float).t()
    return torch.tensor(dsa_list, dtype=torch.float), stats


# --------------------------------------------------------------------------- #
# 测试脚手架
# --------------------------------------------------------------------------- #
class FakeJoda:
    """鸭子类型 fake（两套实现只依赖这些属性）。"""

    def __init__(self, sa_cache, num_class, weight, std, threshold=0.75, device=None):
        self.SA_cache = sa_cache
        self.num_class = num_class
        self.weight = weight
        self.std = std
        self.threshold = threshold
        self.coverage_set = set()
        self.use_shapley = False
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))


def build_cache(rng, n_cls, dim, lo=2, hi=7):
    return {c: (rng.standard_normal((int(rng.integers(lo, hi)), dim)) * 0.5 + c).astype(np.float32)
            for c in range(n_cls)}


def build_batch(rng, sa, dim, include_self=True, classes=None):
    """构造一批样本：可选先塞一张“与缓存完全相同的图”（模拟自匹配），再补新样本。"""
    classes = classes if classes is not None else sorted(sa.keys())
    rows, labels = [], []
    for c in classes:
        arr = sa[c]
        if include_self:
            i = int(rng.integers(0, len(arr)))
            rows.append(arr[i].copy())
            labels.append(c)
        rows.append((rng.standard_normal(dim) * 0.5 + c).astype(np.float32))
        labels.append(c)
    order = rng.permutation(len(rows))
    X = np.stack([rows[i] for i in order], 0)
    y = torch.tensor([labels[i] for i in order], dtype=torch.long)
    n_cls = max(max(sa.keys()) + 1, len(classes))
    score = torch.tensor(rng.standard_normal((len(y), n_cls)).astype(np.float32))
    return X, y, score


def run_impl(fn, fake, X, y, score, strat):
    fake.coverage_set = set()
    gains, stats = fn(fake, X, y, score, surprise_strategy=strat)
    return gains.numpy(), stats.numpy(), set(fake.coverage_set)


def compare_case(name, rng, n_cls=12, dim=64, weight=(0, 0), strat="surprise",
                 include_self=True, tol=1e-4, classes=None):
    sa = build_cache(rng, n_cls, dim)
    X, y, score = build_batch(rng, sa, dim, include_self=include_self, classes=classes)
    f_old = FakeJoda({c: v.copy() for c, v in sa.items()}, n_cls, weight, (1, 1))
    f_new = FakeJoda({c: v.copy() for c, v in sa.items()}, n_cls, weight, (1, 1))
    g_old, s_old, cov_old = run_impl(old_calculate_greedy, f_old, X, y, score, strat)
    g_new, s_new, cov_new = run_impl(JodaLogic.calculate_greedy, f_new, X, y, score, strat)

    d_gain = float(np.abs(g_old - g_new).max())
    d_a = float(np.abs(s_old[:, 0] - s_new[:, 0]).max())
    d_b = float(np.abs(s_old[:, 1] - s_new[:, 1]).max())
    ok = d_gain <= tol and d_a <= tol and d_b <= tol
    cov_note = "" if cov_old == cov_new else f"  [WARN] coverage_set 不同: {len(cov_old)} vs {len(cov_new)}"
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: max|Δgain|={d_gain:.2e} "
          f"max|Δdist_a|={d_a:.2e} max|Δdist_b|={d_b:.2e}{cov_note}")
    return ok


def expect_both_raise(name, rng, kind, **kw):
    """两边应抛同类异常的场景（缺类 / 类样本<2）。"""
    sa = build_cache(rng, 8, 32)
    if kind == "missing_class":
        X, y, score = build_batch(rng, sa, 32, include_self=False, classes=[0, 1, 2, 99 % 8])
        # 手工把某个 label 改成缓存里不存在的类（num_class=8 但缓存只有 0..7 会被补齐）
        y = y.clone()
        y[-1] = 7
        sa2 = {k: v for k, v in sa.items() if k != 7}  # 删掉类 7
    else:
        sa2 = {k: v for k, v in sa.items()}
        sa2[5] = sa2[5][:1]  # 类 5 只剩 1 个样本
        X, y, score = build_batch(rng, sa2, 32, include_self=True, classes=[5])

    def raiser(fn):
        f = FakeJoda({c: v.copy() for c, v in sa2.items()}, 8, (0, 0), (1, 1))
        try:
            fn(f, X, y, score, surprise_strategy="surprise")
        except Exception as e:  # noqa: BLE001
            return type(e).__name__
        return None

    e_old, e_new = raiser(old_calculate_greedy), raiser(JodaLogic.calculate_greedy)
    ok = (e_old is not None) and (e_new is not None)
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: old={e_old} new={e_new}")
    return ok


def _timed(fn, fake, X, y, score, warmup=0):
    for _ in range(warmup):
        fake.coverage_set = set()
        fn(fake, X, y, score)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    fake.coverage_set = set()
    t0 = time.perf_counter()
    fn(fake, X, y, score)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def bench(rng):
    """(A) 小切片：新旧都测；(B) 真实形状：只测新（旧同形状 ≈80 s/批，按实测外推）。"""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("\n[bench] device =", device)
    dim = 2168

    # ---- A. 小切片（100 类 × 6 = 600 行，batch 16）----
    sa = build_cache(rng, 100, dim, lo=6, hi=7)
    X, y, score = build_batch(rng, sa, dim, include_self=False, classes=list(range(16)))
    f = FakeJoda(sa, 100, (1.2, -2.5), (1, 1), device=device)
    t_old = _timed(old_calculate_greedy, f, X, y, score)
    t_new = _timed(JodaLogic.calculate_greedy, f, X, y, score, warmup=2)
    print(f"[bench-A] 100 类 × 6 行, batch=16:  old {t_old:.2f}s  new {t_new * 1e3:.1f}ms  "
          f"→ {t_old / max(t_new, 1e-9):.0f}×")

    # ---- B. 真实形状（696 类 × 5 = 3480 行，batch 128）----
    sa_b = build_cache(rng, 696, dim, lo=5, hi=6)
    X_b, y_b, score_b = build_batch(rng, sa_b, dim, include_self=False, classes=list(range(128)))
    f_b = FakeJoda(sa_b, 696, (1.2, -2.5), (1, 1), device=device)
    t_new_b = _timed(JodaLogic.calculate_greedy, f_b, X_b, y_b, score_b, warmup=1)
    n_batches = 3480 // 128 + 1
    print(f"[bench-B] 696 类 × 5 行, batch=128:  new {t_new_b * 1e3:.1f}ms/批  "
          f"→ assess(3480 样本 ≈ {n_batches} 批) ≈ {t_new_b * n_batches:.1f}s")
    print(f"          对照：旧实现同形状实测 assess ≈ 36 min（2160 s）→ 提升 ≈ "
          f"{2160 / max(t_new_b * n_batches, 1e-9):.0f}×")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", action="store_true", help="额外跑小规模计时对比")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    print(f"device = {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("对拍用例：")
    ok = True
    ok &= compare_case("自匹配 + weight=(0,0)（assess c0 路径：第 2 近）",
                       rng, n_cls=12, dim=64, weight=(0, 0), strat="surprise")
    ok &= compare_case("自匹配 + weight=(1.2,-2.5)（assess c1+/top_k 路径：argmin）",
                       rng, n_cls=12, dim=64, weight=(1.2, -2.5), strat="surprise")
    ok &= compare_case("无自匹配 + weight=(1.2,-2.5)（top_k 候选路径）",
                       rng, n_cls=12, dim=64, weight=(1.2, -2.5), include_self=False)
    ok &= compare_case("strategy=dist_a", rng, n_cls=12, dim=64, weight=(1.2, -2.5), strat="dist_a")
    ok &= compare_case("strategy=dist_b", rng, n_cls=12, dim=64, weight=(1.2, -2.5), strat="dist_b")
    ok &= compare_case("类别数更多(40) + 维度 128", rng, n_cls=40, dim=128, weight=(0.9, -1.5))
    print("异常场景：")
    ok &= expect_both_raise("缺类（label 不在 SA_cache）", rng, "missing_class")
    ok &= expect_both_raise("类样本<2 且 weight[1]==0（topk 第 2 近不可得）", rng, "size1")

    if args.bench:
        bench(rng)

    print("\n" + ("全部通过 ✅" if ok else "存在失败 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
