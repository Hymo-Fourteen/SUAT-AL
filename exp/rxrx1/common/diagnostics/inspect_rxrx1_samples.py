"""可视化 + 相似度检查：这 8 个控制类的样本到底长什么样。

动机：8 类 x 16 张（128 张）无法过拟合（最终 acc 0.28 vs baseline 0.125），
需要排除「数据本身退化（类间几乎相同 / 类内重复）」这一可能。

输出:
  /tmp/rxrx1_grid.png                 8 类 x 4 样本网格图
  stdout: 类内/类间像素相似度、重复图检测、原始像素统计
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("/workspace/user/yuxuan/my_project/SUAT-AL")
sys.path.insert(0, str(ROOT / "JODA" / "src"))
DATA_ROOT = ROOT / "data" / "wilds"
N_CLASSES = 1139


def main():
    from joda_al.data_loaders.classification.rxrx1_data_loader import (
        RxRx1Dataset, build_eval_transform, build_stratified_order)
    import pandas as pd

    df = pd.read_csv(DATA_ROOT / "rxrx1_v1.0" / "metadata.csv")
    m = (df["dataset"] == "train") & (df["site"] == 1)
    tr_pos = np.where(m.values)[0]
    df_train = df.iloc[tr_pos].reset_index(drop=True)
    init_pos, rest_pos = build_stratified_order(df_train, n_per_class=1)
    perm = list(init_pos) + list(rest_pos)

    ds = RxRx1Dataset(DATA_ROOT, "train", transform=None, order=perm)      # 原始 PIL
    ds_t = RxRx1Dataset(DATA_ROOT, "train", transform=build_eval_transform(), order=perm)

    targets = np.array(ds.targets)
    counts = pd.Series(targets).value_counts()
    top_cls = counts.index[:8].tolist()
    print(f"检查 8 个类: {sorted(top_cls)}")

    idx_by_cls = {}
    for c in top_cls:
        pos = [int(i) for i in np.where(targets == c)[0]][:16]
        idx_by_cls[int(c)] = pos
        meta = ds.df.iloc[pos]
        print(f"  类 {c:5d}: n={len(pos):2d} | 实验={sorted(meta.experiment.unique())} "
              f"| 板={sorted(set(zip(meta.experiment, meta.plate)))[:3]} "
              f"| well_type={sorted(meta.well_type.unique())}")

    # ---- 网格图：8 类 x 4 样本 ----
    K, N = 8, 4
    tile = 128
    canvas = Image.new("RGB", (tile * N, tile * K), (0, 0, 0))
    for r, c in enumerate(sorted(top_cls)):
        for j in range(N):
            img, _ = ds[idx_by_cls[int(c)][j]]
            canvas.paste(img.resize((tile, tile)), (j * tile, r * tile))
    out = Path("/tmp/rxrx1_grid.png")
    canvas.save(out)
    print(f"\n网格图已保存: {out}  (行=类, 列=同类不同样本; 原始 256x256 已缩到 128)")

    # 同时保存「实例标准化后」的版本，看可视化是否退化
    canvas2 = Image.new("RGB", (tile * N, tile * K), (0, 0, 0))
    for r, c in enumerate(sorted(top_cls)):
        for j in range(N):
            t, _ = ds_t[idx_by_cls[int(c)][j]]      # (3,256,256) 标准化后
            a = t.numpy().transpose(1, 2, 0)
            a = (a - a.min()) / (a.max() - a.min() + 1e-8)     # 仅用于可视化
            im = Image.fromarray((a * 255).astype(np.uint8))
            canvas2.paste(im.resize((tile, tile)), (j * tile, r * tile))
    out2 = Path("/tmp/rxrx1_grid_standardized.png")
    canvas2.save(out2)
    print(f"标准化后网格图: {out2}")

    # ---- 相似度 / 重复检测 ----
    print("\n" + "=" * 78)
    print("类内 / 类间 像素相似度（原始 uint8，展平后余弦相似度）")
    print("=" * 78)
    vecs, labels = [], []
    for c in sorted(top_cls):
        for i in idx_by_cls[int(c)]:
            img, _ = ds[i]
            v = np.asarray(img).astype(np.float32).ravel()
            v = v / (np.linalg.norm(v) + 1e-8)
            vecs.append(v); labels.append(int(c))
    V = np.stack(vecs); L = np.array(labels)
    S = V @ V.T
    same = S[np.triu_indices(len(L), 1)][L[:, None] == L[None, :]]
    diff = S[np.triu_indices(len(L), 1)][L[:, None] != L[None, :]]
    print(f"  类内相似度: mean={same.mean():.4f}  max={same.max():.4f}  min={same.min():.4f}")
    print(f"  类间相似度: mean={diff.mean():.4f}  max={diff.max():.4f}  min={diff.min():.4f}")
    print(f"  区分度 (类内均值 - 类间均值) = {same.mean() - diff.mean():.4f}")

    # 重复图检测（md5）
    print("\n" + "=" * 78)
    print("重复图检测 (md5)")
    print("=" * 78)
    hashes = {}
    for c in sorted(top_cls):
        for i in idx_by_cls[int(c)]:
            p = ds.abs_paths[i]
            h = hashlib.md5(Path(p).read_bytes()).hexdigest()
            hashes.setdefault(h, []).append((int(c), p))
    dup = {h: v for h, v in hashes.items() if len(v) > 1}
    print(f"  唯一图 {len(hashes)} / 总 {len(vecs)}  -> 重复组 {len(dup)}")
    for h, v in list(dup.items())[:5]:
        print(f"    dup: {[(c, Path(p).name) for c, p in v]}")

    print("\n" + "=" * 78)
    print("原始像素统计（这 128 张）")
    print("=" * 78)
    arrs = []
    for c in sorted(top_cls):
        for i in idx_by_cls[int(c)][:4]:
            img, _ = ds[i]
            arrs.append(np.asarray(img).astype(np.float32) / 255.0)
    A = np.stack(arrs)
    print(f"  shape={A.shape}  mean={A.reshape(-1,3).mean(0).round(4).tolist()} "
          f"std={A.reshape(-1,3).std(0).round(4).tolist()}")
    print(f"  逐图 mean 范围: {A.reshape(len(A),-1,3).mean(1).min():.4f} ~ "
          f"{A.reshape(len(A),-1,3).mean(1).max():.4f}")
    print(f"  逐图 std 范围 : {A.reshape(len(A),-1,3).std(1).min():.4f} ~ "
          f"{A.reshape(len(A),-1,3).std(1).max():.4f}")


if __name__ == "__main__":
    main()
