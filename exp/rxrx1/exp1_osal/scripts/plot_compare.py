#!/usr/bin/env python
"""JODA vs 基线 对比图（exp1 无 OOD 线）。

用法::

    python exp/rxrx1/exp1_osal/scripts/plot_compare.py \
        --run "JODA=exp/rxrx1/exp1_osal/results/exp1_joda_b60_s0_done" \
        --run "Random=exp/rxrx1/exp1_osal/results/exp1_random_b60_s0"

统一横轴：轮次 0..8 + final；4 联图：
  (0,0) Test Acc    (0,1) Test Avg Acc（论文口径）
  (1,0) Test F1     (1,1) 累计发现类数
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

L0, Q, N_IND = 3480, 1000, 696


def read_stats(exp: Path) -> pd.DataFrame:
    csv.field_size_limit(10**9)
    df = pd.read_csv(exp / "stats_file.csv")
    for c in ("test_acc", "test_avg_acc", "test_f1"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["test_acc"]).reset_index(drop=True)


def read_classes(exp: Path) -> list:
    """返回进入每轮训练时累计发现的类数（x=0 为 0，x=9/final 为末次选择后）。"""
    ser = {}
    pat = re.compile(r"^(.+)-(\d+)::(-?[\d.eE+]+)$")
    fp = exp / "tracking_stream.txt"
    if fp.exists():
        for line in fp.read_text(errors="ignore").splitlines():
            m = pat.match(line.strip())
            if m and m.group(1) == "ClassesFound":
                ser[int(m.group(2))] = float(m.group(3))
    cum = [0.0] * 10
    for k in range(1, 10):
        if k in ser:
            cum[k] = ser[k] - N_IND
    return cum


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", action="append", required=True, help="名称=结果目录（可多次）")
    ap.add_argument("--out", default="exp/rxrx1/exp1_osal/results/_figs")
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        name, path = spec.split("=", 1)
        exp = Path(path).resolve()
        runs.append((name, read_stats(exp), read_classes(exp)))

    xpos = list(range(10))
    labels = [str(i) for i in range(9)] + ["final"]

    def fmt(ax):
        ax.set_xlim(-0.5, 9.5)
        ax.set_xticks(xpos)
        ax.set_xticklabels(labels)
        ax.set_xlabel("round")
        ax.grid(alpha=0.3)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
    fig.suptitle("exp1 (no-OOD) — JODA vs baselines  (x = AL round; 'final' = final model)",
                 fontsize=12)

    panels = [
        (axes[0, 0], "test_acc", "Test Acc (closed-set subset)"),
        (axes[0, 1], "test_avg_acc", "Test Avg Acc (paper-style, unseen=0)"),
        (axes[1, 0], "test_f1", "Test F1"),
    ]
    for ax, col, title in panels:
        for name, df, _ in runs:
            ax.plot(xpos, df[col], "o-", label=name, alpha=0.9)
        ax.set_title(title)
        ax.legend(fontsize=9)
        fmt(ax)

    ax = axes[1, 1]
    for name, _, cum in runs:
        ax.plot(xpos, cum, "o-", label=name, alpha=0.9)
    ax.axhline(443, color="gray", ls="--", lw=1, label="D total = 443")
    ax.set_title("Discovered classes (cumulative, entering each round)")
    ax.legend(fontsize=9)
    fmt(ax)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("compare_" + "_vs_".join(n for n, _, _ in runs) + ".png")
    fig.savefig(path, dpi=150)
    print(f"[OK] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
