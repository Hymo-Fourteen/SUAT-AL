#!/usr/bin/env python
"""exp1 run 关键曲线总览图（服务器友好：无需端口转发，PNG 直接在编辑器里看）。

用法::

    python exp/rxrx1/exp1_osal/scripts/plot_overview.py \
        --exp exp/rxrx1/exp1_osal/results/exp1_joda_b60_s0_done

读:
  <exp>/stats_file.csv       每评估点 1 行（9 cycle + final）：test_acc / test_avg_acc / test_f1
  <exp>/tracking_stream.txt  标量文本流 "Key-<cycle>::value"：ClassesFound / Selection/*

输出:
  <exp>/../_figs/overview_<exp-name>.png（4 联图，统一横轴 = 轮次 0..8 + final；
  英文标签，容器内无 CJK 字形）
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

L0, Q = 3480, 1000  # 初始标注集 / 每轮查询量（B60）
N_IND = 696  # InD 类数


def read_stats(exp: Path) -> pd.DataFrame:
    csv.field_size_limit(10**9)
    df = pd.read_csv(exp / "stats_file.csv")
    for c in ("test_acc", "test_avg_acc", "test_f1"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["test_acc"]).reset_index(drop=True)
    return df


def read_tracking(exp: Path) -> dict:
    ser: dict = {}
    pat = re.compile(r"^(.+)-(\d+)::(-?[\d.eE+]+)$")
    fp = exp / "tracking_stream.txt"
    if not fp.exists():
        return ser
    for line in fp.read_text(errors="ignore").splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        k, c, v = m.group(1), int(m.group(2)), float(m.group(3))
        ser.setdefault(k, {})[c] = v
    return ser


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--exp", required=True, help="结果目录")
    ap.add_argument("--out", default=None, help="输出目录（默认 <exp>/../_figs）")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    exp = Path(args.exp).resolve()
    out_dir = Path(args.out) if args.out else exp.parent / "_figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    title = args.title or exp.name

    df = read_stats(exp)
    tr = read_tracking(exp)

    # ==== 统一横轴：轮次 0..8 + final（第 10 个位置） ====
    xpos = list(range(10))
    xticklabels = [str(i) for i in range(9)] + ["final"]

    def _fmt_axis(ax, xlabel="round"):
        ax.set_xlim(-0.5, 9.5)
        ax.set_xticks(xpos)
        ax.set_xticklabels(xticklabels)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
    fig.suptitle(f"{title}  (x = AL round; 'final' = final model)", fontsize=12)

    # (0,0) 模型质量：每个轮次训练后的评估；最后一个点 = final 模型
    ax = axes[0, 0]
    ax.plot(xpos, df["test_acc"], "o-", label="Test Acc (closed-set subset)")
    ax.plot(xpos, df["test_avg_acc"], "s-", label="Test Avg Acc (paper-style, unseen=0)")
    ax.plot(xpos, df["test_f1"], "^-", label="Test F1")
    ax.set_title("Model quality (eval after each round's training)")
    ax.legend(fontsize=8)
    _fmt_axis(ax)
    secax = ax.secondary_xaxis(
        "top", functions=(lambda x: L0 + Q * x, lambda n: (n - L0) / Q)
    )
    secax.set_xticks([4000, 6000, 8000, 10000, 12000])
    secax.set_xlabel("n labeled", fontsize=8)
    secax.tick_params(labelsize=7)

    # (0,1) 累计发现：进入每一轮训练时已知的发现数（x=0 为 0；final 为 387）
    cf = tr.get("ClassesFound", {})
    cum = [float("nan")] * 10
    cum[0] = 0.0
    for k in range(1, 10):
        if k in cf:
            cum[k] = cf[k] - N_IND
    ax = axes[0, 1]
    ax.plot(xpos, cum, "o-", color="tab:green")
    ax.axhline(443, color="gray", ls="--", lw=1, label="D total = 443")
    if cum[9] == cum[9]:
        ax.text(8.85, cum[9], f"{int(cum[9])}/443", fontsize=8, ha="right", va="bottom")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Discovered classes (cumulative, entering each round)")
    _fmt_axis(ax)

    # (1,0) 每轮新提升的类数 = 累计发现的一阶差分（final 的柱子 = 进入 final 的 36）
    new = [float("nan")] * 10
    new[0] = 0.0
    prev = 0.0
    for k in range(1, 10):
        if cum[k] == cum[k]:
            new[k] = cum[k] - prev
            prev = cum[k]
    ax = axes[1, 0]
    ax.bar(xpos, [0.0 if v != v else v for v in new], color="tab:orange", alpha=0.85)
    for k, v in zip(xpos, new):
        if v == v and v > 0:
            ax.text(k, v + 1.5, f"{int(v)}", ha="center", fontsize=7)
    ax.set_title("New classes promoted into each round")
    _fmt_axis(ax)

    # (1,1) 选择诊断：选择发生在每轮末尾；final 之后没有选择
    ax = axes[1, 1]
    for key, lbl in (
        ("Selection/inD", "inD share"),
        ("Selection/Recall_Lit", "Recall(Lit)"),
        ("Selection/Precision", "selection precision"),
    ):
        s = tr.get(key, {})
        if s:
            xs = sorted(s)
            ax.plot(xs, [s[c] for c in xs], "o-", label=lbl)
    ax.text(9, 0.45, "no selection\nafter final", fontsize=7, color="gray",
            ha="center", va="center")
    ax.set_title("Selection diagnostics (end of each round)")
    ax.legend(fontsize=7)
    _fmt_axis(ax)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out_dir / f"overview_{exp.name}.png"
    fig.savefig(path, dpi=150)
    print(f"[OK] {path}")

    if cf:
        print("ClassesFound:", {c: int(v) for c, v in sorted(cf.items())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
