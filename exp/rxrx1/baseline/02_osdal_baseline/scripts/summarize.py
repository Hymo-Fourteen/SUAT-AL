#!/usr/bin/env python
"""把 `osdal_cycles.csv` 汇总成 Markdown 表格（多 seed 均值 ± 标准差）。

用法
----
    python exp/rxrx1/baseline/02_osdal_baseline/scripts/summarize.py \
        --csv exp/rxrx1/baseline/02_osdal_baseline/results/osdal_cycles.csv

输出
----
* 终端：逐 cycle 的对比表 + 最终 cycle 的配对差值表
* `results/osdal_summary.md`：同样的内容落盘（报告直接引用）
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_OUT = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "02_osdal_baseline" / "results"

METRICS = [
    "id_test/bal_acc_ind", "ood_test/bal_acc_ind",
    "id_test/acc_ind", "ood_test/acc_ind",
    "id_test/avg_acc_full", "ood_test/avg_acc_full",
    "train_acc", "selection_precision", "n_discovered",
]


def fnum(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def mean_std(xs: List[float]):
    xs = [x for x in xs if x == x]           # 去 NaN
    if not xs:
        return float("nan"), float("nan")
    if len(xs) == 1:
        return xs[0], 0.0
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, var ** 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(DEFAULT_OUT / "osdal_cycles.csv"))
    ap.add_argument("--baseline-arm", default="Random")
    ap.add_argument("--out", default=str(DEFAULT_OUT / "osdal_summary.md"))
    args = ap.parse_args()

    path = Path(args.csv)
    if not path.is_file():
        raise SystemExit(f"找不到 {path}")
    rows = list(csv.DictReader(open(path)))
    arms = sorted({r["arm"] for r in rows})
    cycles = sorted({int(r["cycle"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    lines: List[str] = []

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    say(f"# 02 OSDAL baseline — 汇总\n")
    say(f"- 来源：`{path.relative_to(REPO_ROOT) if str(path).startswith(str(REPO_ROOT)) else path}`")
    say(f"- arms：{', '.join(arms)}")
    say(f"- seeds：{', '.join(map(str, seeds))}（共 {len(seeds)} 个）")
    say(f"- cycles：0–{max(cycles)}\n")

    bucket: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r["arm"], int(r["cycle"]))
        for m in METRICS:
            bucket[k][m].append(fnum(r.get(m)))

    # ---- 逐 cycle 主表 ----
    for metric in ("id_test/bal_acc_ind", "ood_test/bal_acc_ind",
                   "id_test/avg_acc_full", "selection_precision"):
        say(f"## {metric}\n")
        head = "| cycle | " + " | ".join(arms) + " |"
        sep = "|---:|" + "---:|" * len(arms)
        say(head)
        say(sep)
        for c in cycles:
            cells = []
            for a in arms:
                m, s = mean_std(bucket[(a, c)][metric])
                cells.append("—" if m != m else f"{m*100:.2f} ± {s*100:.2f}")
            say(f"| {c} | " + " | ".join(cells) + " |")
        say("")

    # ---- 最终 cycle 配对差 ----
    last = max(cycles)
    say(f"## 最终 cycle（{last}）配对差\n")
    COUNT_METRICS = {"n_discovered"}
    for metric in METRICS[:6] + ["n_discovered"]:
        scale = 1.0 if metric in COUNT_METRICS else 100.0
        unit = "" if metric in COUNT_METRICS else "%"
        say(f"### {metric}\n")
        say(f"| arm | 均值 | 与 {args.baseline_arm} 的同 seed 配对差 |")
        say("|---|---:|---:|")
        per_seed: Dict[str, Dict[int, float]] = defaultdict(dict)
        for r in rows:
            if int(r["cycle"]) == last:
                per_seed[r["arm"]][int(r["seed"])] = fnum(r.get(metric))
        base = per_seed.get(args.baseline_arm, {})
        for a in arms:
            m, s = mean_std(list(per_seed[a].values()))
            if a == args.baseline_arm:
                dif = "—"
            else:
                ds = [per_seed[a][k] - base[k] for k in per_seed[a] if k in base]
                dm, dsd = mean_std(ds)
                win = sum(1 for d in ds if d > 0)
                dif = (f"**{dm*scale:+.2f}{unit} ± {dsd*scale:.2f}**"
                       f"（{win}/{len(ds)} seed 为正）")
            say(f"| {a} | {m*scale:.2f}{unit} ± {s*scale:.2f} | {dif} |")
        say("")

    # ---- 判定 ----
    say("## 预注册判定（protocol.md §7）\n")
    def paired(metric: str) -> float:
        per_seed: Dict[str, Dict[int, float]] = defaultdict(dict)
        for r in rows:
            if int(r["cycle"]) == last:
                per_seed[r["arm"]][int(r["seed"])] = fnum(r.get(metric))
        if len(per_seed) < 2:
            return float("nan")
        a = [x for x in arms if x != args.baseline_arm][0]
        base = per_seed[args.baseline_arm]
        ds = [per_seed[a][k] - base[k] for k in per_seed[a] if k in base]
        return mean_std(ds)[0] * 100

    d_id = paired("id_test/bal_acc_ind")
    d_ood = paired("ood_test/bal_acc_ind")
    say(f"- Δ(id_test/bal_acc_ind)  = {d_id:+.2f} pt")
    say(f"- Δ(ood_test/bal_acc_ind) = {d_ood:+.2f} pt")
    if d_id == d_id and d_ood == d_ood:
        if d_id >= 1.0 and d_ood >= 1.0:
            say("- 规则 1 满足 → 判 **有效**（需再确认 ≥2/3 seed 同向）")
        elif abs(d_id) < 1.0 or abs(d_ood) < 1.0:
            say("- 差距 < 1.0 pt → 判 **无显著差异**（规则 2）")
        else:
            say("- 差距存在但方向不一致或不足 1.0 pt → 不主张有效性")
    say("")

    out = Path(args.out)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
