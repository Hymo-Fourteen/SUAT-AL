#!/usr/bin/env python
"""读取 `norm_compare.csv`，按预注册规则给出**输入归一化**的配置结论。

**本脚本不训练、不加载特征**，只读 CSV —— 改阈值不必重跑测量（秒级）。
规则的**取值**由 `../rationale.md` §5 声明；本脚本用 CLI 参数复述，
因此"规则的实现"在代码里、"规则的取值"在协议里。

规则（按顺序，命中即停）
------------------------
``best`` = `test/top1_micro_all` 跨 seed 均值最大的 norm
``second`` = 次大值

===========  ==========================================  ==========================
序号          条件                                        结论
===========  ==========================================  ==========================
0            有效 norm 数 < 2                            **未判定**
1            ``best < --floor``                          冻结路线不可行 → 放弃 03-A
2            ``(best-second)/second >= --min-relative-gain``  **采用 best**（要求同向）
3            否则                                        **采用 --fallback**
===========  ==========================================  ==========================

> 阈值原为 0.20，实测三种归一化只差 5–11%，20% 永不触发 ⇒ 等于永远落 fallback。
> 现默认 0.10。

用法
----
::

    python .../decide_norms.py --min-relative-gain 0.10 --floor 0.01 --fallback dataset

产物
----
``norm_compare.md``（对照表 + 参数 + 结论）
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EXP_DIR = Path(__file__).resolve().parents[1]
NORM_ORDER = ["imagenet", "instance", "dataset"]
MAIN_METRIC = "top1_micro_all"
AUX_METRICS = ["top1_micro_ind", "recall_macro_all", "knn1_micro_ind",
               "top1_exp_worst_all"]


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 {path}\n请先运行 measure_norms.py 产出测量结果")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean_std_by(rows: List[Dict[str, str]], metric: str, split: str = "test"
                ) -> Dict[str, Tuple[float, float]]:
    """``{norm: (跨 seed 均值, 样本标准差)}``；只看指定 split。"""
    acc: Dict[str, List[float]] = {}
    for r in rows:
        if r.get("split") != split:
            continue
        try:
            v = float(r[metric])
        except (KeyError, TypeError, ValueError):
            continue
        acc.setdefault(r["norm"], []).append(v)
    out = {}
    for n, v in acc.items():
        mu = sum(v) / len(v)
        sd = (sum((x - mu) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 \
            else 0.0
        out[n] = (mu, sd)
    return out


def decide(means: Dict[str, float], *, min_relative_gain: float,
           floor: float, fallback: str
           ) -> Tuple[Optional[str], str, Dict[str, float]]:
    """返回 ``(选定的 norm 或 None=未判定, 理由, 诊断量)``。"""
    valid = {n: v for n, v in means.items() if v == v}
    if len(valid) < 2:
        return None, f"有效 norm 数 = {len(valid)} < 2，无法做对比判定", {}
    best = max(valid, key=valid.get)
    rest = sorted((v for n, v in valid.items() if n != best), reverse=True)
    second = rest[0] if rest else 0.0
    rel = (valid[best] - second) / second if second > 0 else float("inf")
    diag = {"best": best, "best_value": valid[best], "second": second,
            "relative_gain": rel}
    if valid[best] < floor:
        return None, (f"规则 1：最优也只有 {valid[best]*100:.2f}% < "
                      f"下限 {floor*100:.0f}% → 冻结路线不可行，"
                      f"应放弃 03-A 并直接评估 LoRA"), diag
    if rel >= min_relative_gain:
        return best, (f"规则 2：`{best}` 相对领先次优 "
                      f"{rel*100:+.1f}% ≥ {min_relative_gain*100:.0f}% → 采用它"
                      f"（需全部 seed 同向）"), diag
    if fallback not in valid:
        return best, (f"规则 3 命中（最大差距 {rel*100:+.1f}% < "
                      f"{min_relative_gain*100:.0f}%），但兜底 `{fallback}` "
                      f"本次未测 → 暂取最优 `{best}`；"
                      f"补测 `{fallback}` 后再重跑本脚本"), diag
    return fallback, (f"规则 3：最大差距仅 {rel*100:+.1f}% < "
                      f"{min_relative_gain*100:.0f}% → 采用 `{fallback}`"), diag


def fmt(mu: float, sd: float) -> str:
    return "—" if mu != mu else f"{mu*100:.2f} ± {sd*100:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(EXP_DIR / "norm_compare.csv"))
    ap.add_argument("--out", default=str(EXP_DIR / "norm_compare.md"))
    ap.add_argument("--min-relative-gain", type=float, default=0.10,
                    help="规则 2 的门槛（默认 0.10 = 10%% 相对领先）")
    ap.add_argument("--floor", type=float, default=0.01,
                    help="规则 1 的下限（默认 1%%）")
    ap.add_argument("--fallback", default="dataset",
                    help="规则 3 的兜底选择（默认 dataset）")
    args = ap.parse_args()

    rows = read_rows(Path(args.csv))
    norms = [n for n in NORM_ORDER if any(r["norm"] == n for r in rows)] or \
        sorted({r["norm"] for r in rows})

    main_ms = mean_std_by(rows, MAIN_METRIC)
    means = {n: v[0] for n, v in main_ms.items()}
    choice, reason, diag = decide(
        means, min_relative_gain=args.min_relative_gain,
        floor=args.floor, fallback=args.fallback)

    seeds = sorted({r["seed"] for r in rows})
    devices = sorted({r.get("device", "") for r in rows if r.get("device")})
    lines = [
        "# 输入归一化 · 配置判定\n",
        "> 本文件由 `scripts/decide_norms.py` 从 `norm_compare.csv` 生成；"
        "**不重训**，只应用规则。",
        "> 这是**配置选择**，不是研究结论。协议见 `../rationale.md` §5。\n",
        f"- 主读数：`test/{MAIN_METRIC}`（跨 seed 均值 ± 标准差）",
        f"- 种子：{', '.join(seeds)}" + (
            f"；device：{', '.join(devices)}" if devices else ""),
        f"- 规则 2 门槛 `--min-relative-gain` = "
        f"**{args.min_relative_gain:.2f}**；规则 1 下限 `--floor` = "
        f"{args.floor:.2f}；兜底 `--fallback` = `{args.fallback}`\n",
        "## 读数\n",
        "| norm | " + " | ".join(f"`test/{m}`" for m in
                                 [MAIN_METRIC] + AUX_METRICS) + " |",
        "|---|" + "---:|" * (1 + len(AUX_METRICS)),
    ]
    for n in norms:
        cells = [fmt(*mean_std_by(rows, m).get(n, (float("nan"), 0.0)))
                 for m in [MAIN_METRIC] + AUX_METRICS]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")

    lines += ["", "## 结论\n"]
    if diag:
        lines.append(f"- 最优：`{diag['best']}` = "
                     f"{diag['best_value']*100:.2f}%")
        lines.append(f"- 相对领先次优：{diag['relative_gain']*100:+.1f}%")
    lines.append(f"- **{reason}**")
    if choice:
        lines.append(f"- **选定输入归一化：`{choice}`**")
    lines.append("")
    lines.append("> 阈值本次取值仅需**先跑通**；正式取值以 "
                 "`../rationale.md` §5 为准。")

    md = "\n".join(lines) + "\n"
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
