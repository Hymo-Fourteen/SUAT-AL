#!/usr/bin/env python
"""读取 `postprocess_probe.csv`，按预注册规则给出特征后处理的配置结论。

**本脚本不训练、不加载特征**，只读 CSV —— 改阈值不必重跑测量。
规则的**取值**由 `../rationale.md` §6.7 声明；本脚本用 CLI 参数复述，
因此"规则的实现"在代码里、"规则的取值"在协议里。

规则
----
基准 `--baseline l2`；`--exclude` 里的 kind 是负面对照，不参与任何判定。

**训练轴**（`top1_micro_all`）
    若某 kind 在**全部**归一化上都相对 baseline 提升 ≥ ``--min-train-gain``
    → 采用该 kind 训练；否则 → baseline。

**检索轴**（`knn1_micro_ind`）
    若某 kind 在**全部**归一化上都相对 baseline 提升 ≥ ``--min-knn-gain``
    → 用该 kind 做 kNN / 原型 / 余弦诊断；否则 → baseline。

为什么必须 `--exclude center`
-----------------------------
`center` 与 `center_l2` 在 kNN 上几乎完全相同（`knn_metrics` 内部自己会 L2
归一化，两者归一化后方向一致），所以"检索轴"的规则**无法区分**它们。
选 `center_l2` 而不选 `center` 的理由是：前者能做到的后者也能做到，
但后者在训练上不稳定（输入尺度 4.8 vs 1.0）。`center` 由此被显式排除。

用法
----
::

    python .../decide_postprocess.py --min-train-gain 0.10 --min-knn-gain 0.10

产物
----
``postprocess_probe.md``（对照表 + 参数 + 结论）
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

EXP_DIR = Path(__file__).resolve().parents[1]
NORM_ORDER = ["imagenet", "instance", "dataset"]
KIND_ORDER = ["l2", "center", "center_l2"]


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 {path}\n请先运行 measure_postprocess.py 产出测量结果")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean_by(rows: Sequence[Dict[str, str]], metric: str
            ) -> Dict[Tuple[str, str], float]:
    """``{(norm, kind): 跨 seed 均值}``；缺列或非数值的条目直接跳过。"""
    acc: Dict[Tuple[str, str], List[float]] = {}
    for r in rows:
        try:
            v = float(r[metric])
        except (KeyError, TypeError, ValueError):
            continue
        acc.setdefault((r["norm"], r["kind"]), []).append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def relative_gains(table: Dict[Tuple[str, str], float], baseline: str,
                   norms: Sequence[str], kinds: Sequence[str]
                   ) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    for n in norms:
        b = table.get((n, baseline))
        if b is None or b <= 0:
            continue
        for k in kinds:
            if k == baseline:
                continue
            v = table.get((n, k))
            if v is not None:
                out[(k, n)] = (v - b) / b
    return out


def pick(gains: Dict[Tuple[str, str], float], kinds: Sequence[str],
         norms: Sequence[str], threshold: float, baseline: str
         ) -> Tuple[str, Optional[str], Dict[str, List[Optional[float]]]]:
    """返回 ``(选定的 kind, 胜出候选或 None, {候选: 各 norm 的相对提升})``。"""
    detail: Dict[str, List[Optional[float]]] = {}
    winners = []
    for k in kinds:
        vals = [gains.get((k, n)) for n in norms]
        detail[k] = vals
        if vals and all(v is not None and v >= threshold for v in vals):
            winners.append((sum(v for v in vals if v is not None) / len(vals), k))
    if not winners:
        return baseline, None, detail
    return max(winners)[1], max(winners)[1], detail


def fmt_pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:+.1f}%"


def fmt_val(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(EXP_DIR / "postprocess_probe.csv"))
    ap.add_argument("--out", default=str(EXP_DIR / "postprocess_probe.md"))
    ap.add_argument("--baseline", default="l2",
                    help="对照基准 kind（默认 l2 = 现状）")
    ap.add_argument("--exclude", nargs="*", default=["center"],
                    help="负面对照，不参与判定（默认 center）")
    ap.add_argument("--min-train-gain", type=float, default=0.10,
                    help="训练轴所需的最小相对提升（默认 0.10 = 10%%）")
    ap.add_argument("--min-knn-gain", type=float, default=0.10,
                    help="检索轴所需的最小相对提升（默认 0.10 = 10%%）")
    args = ap.parse_args()

    rows = read_rows(Path(args.csv))
    norms = [n for n in NORM_ORDER if any(r["norm"] == n for r in rows)]
    kinds = [k for k in KIND_ORDER if any(r["kind"] == k for r in rows)]
    candidates = [k for k in kinds if k != args.baseline and k not in args.exclude]

    tr = mean_by(rows, "top1_micro_all")
    kn = mean_by(rows, "knn1_micro_ind")
    g_tr = relative_gains(tr, args.baseline, norms, candidates)
    g_kn = relative_gains(kn, args.baseline, norms, candidates) if kn else {}

    train_kind, train_win, det_tr = pick(
        g_tr, candidates, norms, args.min_train_gain, args.baseline)
    diag_kind, diag_win, det_kn = pick(
        g_kn, candidates, norms, args.min_knn_gain, args.baseline) if kn else (
            args.baseline, None, {})

    lines = [
        "# 特征后处理 · 配置判定\n",
        "> 本文件由 `scripts/decide_postprocess.py` 从 "
        "`postprocess_probe.csv` 生成；**不重训**，只应用规则。",
        "> 这是**配置选择**，不是研究结论。协议见 `../rationale.md` §6。\n",
        f"- 基准 kind：`{args.baseline}`",
        f"- 负面对照（排除）：{', '.join(f'`{k}`' for k in args.exclude) or '无'}",
        f"- 训练轴阈值：≥ {args.min_train_gain*100:.0f}% 相对提升，"
        f"且需**全部 {len(norms)} 种归一化**同向",
        f"- 检索轴阈值：≥ {args.min_knn_gain*100:.0f}% 相对提升，条件同上",
        f"- 种子：{', '.join(sorted({r['seed'] for r in rows}))}；"
        f"归一化：{', '.join(norms)}\n",
        "## 读数（跨 seed 均值）\n",
        "| norm | kind | `test/top1_micro_all` | `test/knn1_micro_ind` |",
        "|---|---|---:|---:|",
    ]
    for n in norms:
        for k in kinds:
            mark = " ⚠️负面对照" if k in args.exclude else ""
            lines.append(
                f"| {n} | {k}{mark} | {fmt_val(tr.get((n, k)))} | "
                f"{fmt_val(kn.get((n, k)))} |")

    lines += ["", f"## 相对 `{args.baseline}` 的提升\n",
              "| kind | " + " | ".join(f"训练·{n}" for n in norms)
              + " | " + " | ".join(f"检索·{n}" for n in norms) + " |",
              "|---|" + "---:|" * len(norms) + "---:|" * len(norms)]
    for k in candidates:
        a = " | ".join(fmt_pct(v) for v in det_tr.get(k, [None] * len(norms)))
        b = " | ".join(fmt_pct(v) for v in det_kn.get(k, [None] * len(norms)))
        lines.append(f"| {k} | {a} | {b} |")

    lines += ["", "## 结论\n",
              f"- **训练用特征后处理：`{train_kind}`**"
              + (f"（`{train_win}` 在全部归一化上达阈值）" if train_win
                 else f"（无候选在全部归一化上达到 {args.min_train_gain*100:.0f}%）"),
              f"- **检索/诊断用特征后处理：`{diag_kind}`**"
              + (f"（`{diag_win}` 在全部归一化上达阈值）" if diag_win
                 else (f"（无候选达阈值；kNN 未测时此项无意义）" if kn
                       else "（CSV 中没有 kNN 列，未判定）")),
              "",
              f"> 阈值本次取 {args.min_train_gain:.2f} / {args.min_knn_gain:.2f} "
              "仅为**先跑通**；正式取值以 `../rationale.md` §6.7 为准。"]

    md = "\n".join(lines) + "\n"
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
