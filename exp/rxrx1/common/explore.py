"""RxRx1-WILDS 数据集探索脚本.

用法:
    conda run -n joda python exp/rxrx1/common/explore.py
"""
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# exp/rxrx1/common/explore.py -> 仓库根（parents[3]=root）
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "wilds" / "rxrx1_v1.0"
META = DATA_DIR / "metadata.csv"


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    df = pd.read_csv(META)
    # WILDS official split: id_test = train 实验的 site 2
    df["split"] = df["dataset"]
    id_test = (df["dataset"] == "train") & (df["site"] == 2)
    df.loc[id_test, "split"] = "id_test"

    section("1. 基本规模")
    print(f"总样本数 (sites): {len(df)}")
    print(f"唯一 well_id  : {df['well_id'].nunique()}")
    print(f"唯一 sirna_id : {df['sirna_id'].nunique()}  (min={df.sirna_id.min()}, max={df.sirna_id.max()})")
    print(f"唯一 sirna    : {df['sirna'].nunique()}")
    print(f"实验数        : {df['experiment'].nunique()}")
    print(f"细胞类型数    : {df['cell_type'].nunique()} -> {sorted(df.cell_type.unique())}")
    print(f"每实验 site 数: {df.groupby('experiment').size().describe()[['min','mean','max']].to_dict()}")
    print("metadata 空值 :", df.isna().sum().sum())

    section("2. 划分统计 (official split)")
    order = ["train", "id_test", "val", "test"]
    tab = df.groupby("split").size().reindex(order)
    for k, v in tab.items():
        print(f"  {k:8s}: {v:7d}  ({v / len(df) * 100:5.2f}%)")

    section("3. 划分 x 细胞类型 (site 数)")
    print(pd.crosstab(df["cell_type"], df["split"]).reindex(columns=order))

    section("4. 实验/批次重叠情况 (OOD 的核心)")
    exp = df.groupby("experiment")["split"].agg(lambda s: sorted(set(s)))
    for split in order:
        exps = sorted(df.loc[df.split == split, "experiment"].unique())
        print(f"\n[{split}] {len(exps)} 个实验: {exps}")
    multi = exp[exp.apply(len) > 1]
    print(f"\n跨多个 split 的实验: {dict(multi)}")
    tr = set(df.loc[df.split == "train", "experiment"])
    te = set(df.loc[df.split == "test", "experiment"])
    va = set(df.loc[df.split == "val", "experiment"])
    print(f"test ∩ train = {sorted(tr & te)}")
    print(f"val  ∩ train = {sorted(va & tr)}")
    print(f"val  ∩ test  = {sorted(va & te)}")

    section("5. 标签重叠 (类别是否跨划分共享)")
    tr_y = set(df.loc[df.split == "train", "sirna_id"])
    te_y = set(df.loc[df.split == "test", "sirna_id"])
    va_y = set(df.loc[df.split == "val", "sirna_id"])
    id_y = set(df.loc[df.split == "id_test", "sirna_id"])
    print(f"train 类别数: {len(tr_y)}")
    print(f"val   类别数: {len(va_y)}  (未出现在 train 的: {len(va_y - tr_y)})")
    print(f"test  类别数: {len(te_y)}  (未出现在 train 的: {len(te_y - tr_y)})")
    print(f"id_test 类别数: {len(id_y)}  (未出现在 train 的: {len(id_y - tr_y)})")
    print(f"test 类别全部在 train 中: {te_y <= tr_y}")

    section("6. well_type 分布 x split")
    print(pd.crosstab(df["well_type"], df["split"]).reindex(columns=order))
    print("\n每 well_type 的类别数:")
    print(df.groupby("well_type")["sirna_id"].nunique())

    section("7. 每类样本数 (类别不平衡)")
    per_class = df.groupby("sirna_id").size()
    print(per_class.describe().to_dict())
    print(f"最多类 {per_class.max()} / 最少类 {per_class.min()} = 不平衡比 {per_class.max()/per_class.min():.1f}")
    treat = df[df.well_type == "treatment"].groupby("sirna_id").size()
    print(f"仅 treatment 类: n={treat.size}, min={treat.min()}, max={treat.max()}, mean={treat.mean():.1f}")
    print("样本数最少的 5 个类:", per_class.nsmallest(5).to_dict())
    print("样本数最多的 5 个类:", per_class.nlargest(5).to_dict())

    section("8. train 划分下每类可用样本数 (AL 池化的关键约束)")
    tr_df = df[df.split == "train"]
    cnt = tr_df.groupby("sirna_id").size()
    print(f"train 中类别数: {cnt.size}")
    print(cnt.describe().to_dict())
    for thr in [2, 5, 10, 20]:
        print(f"  train 中样本数 < {thr} 的类别数: {(cnt < thr).sum()}")

    section("9. 每实验/每板 的类别覆盖")
    per_exp_class = df.groupby("experiment")["sirna_id"].nunique()
    print(per_exp_class.describe().to_dict())
    per_plate_class = df.groupby(["experiment", "plate"])["sirna_id"].nunique()
    print("每板类别数 describe:", per_plate_class.describe().to_dict())

    section("10. 图像文件校验 (抽样)")
    n_check = 300
    rng = np.random.default_rng(0)
    idx = rng.choice(len(df), size=n_check, replace=False)
    sizes, modes, mins, maxs = Counter(), Counter(), [], []
    sums = np.zeros(3)
    sqsums = np.zeros(3)
    npx = 0
    for i in idx:
        r = df.iloc[i]
        p = DATA_DIR / "images" / r.experiment / f"Plate{r.plate}" / f"{r.well}_s{r.site}.png"
        if not p.exists():
            raise FileNotFoundError(p)
        with Image.open(p) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
            a = np.asarray(im).astype(np.float64)
        mins.append(a.min())
        maxs.append(a.max())
        sums += a.reshape(-1, a.shape[-1]).sum(0)
        sqsums += (a.reshape(-1, a.shape[-1]) ** 2).sum(0)
        npx += a.shape[0] * a.shape[1]
    print(f"抽样 {n_check} 张: size={dict(sizes)}, mode={dict(modes)}")
    print(f"像素值范围: min={min(mins):.0f}, max={max(maxs):.0f}")
    mean = sums / npx
    std = np.sqrt(sqsums / npx - mean ** 2)
    print(f"全图均值 (RGB) : {np.round(mean, 4).tolist()}")
    print(f"全图标准差(RGB): {np.round(std, 4).tolist()}")
    mean01 = mean / 255.0
    std01 = std / 255.0
    print(f"归一化用 mean (0-1): {[round(float(v), 4) for v in mean01]}")
    print(f"归一化用 std  (0-1): {[round(float(v), 4) for v in std01]}")
    print("ImageNet mean/std 参考:", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # 如果抽样统计与 metadata 行数一致，导出 train 池化索引建议
    section("11. 主动学习可用的 unlabeled pool 规模建议")
    for base in ["train", "train+id_test"]:
        if base == "train":
            pool = df[df.split == "train"]
        else:
            pool = df[df.split.isin(["train", "id_test"])]
        print(f"  {base:16s}: {len(pool)} 样本, {pool.sirna_id.nunique()} 类")

    out = {
        "n_samples": int(len(df)),
        "n_classes": int(df.sirna_id.nunique()),
        "n_wells": int(df.well_id.nunique()),
        "n_experiments": int(df.experiment.nunique()),
        "cell_types": sorted(df.cell_type.unique().tolist()),
        "split_sizes": {k: int(v) for k, v in tab.items()},
        "image_size": [int(list(sizes)[0][0]), int(list(sizes)[0][1])],
        "image_mode": list(modes)[0],
        "rgb_mean_0_1": [round(float(v), 4) for v in mean01],
        "rgb_std_0_1": [round(float(v), 4) for v in std01],
        "per_class_counts": {
            "min": int(per_class.min()), "max": int(per_class.max()),
            "mean": float(per_class.mean()), "median": float(per_class.median()),
        },
    }
    out_path = ROOT / "scripts" / "rxrx1_stats.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n统计已保存: {out_path}")


if __name__ == "__main__":
    main()
