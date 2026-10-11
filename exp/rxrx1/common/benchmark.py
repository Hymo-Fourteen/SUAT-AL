"""RxRx1 性能基准: PNG 解码速度 + ResNet18 前反向耗时.

用法:
    conda run -n joda python exp/rxrx1/common/benchmark.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

# exp/rxrx1/common/benchmark.py -> 仓库根（parents[3]=root）
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "wilds" / "rxrx1_v1.0"


def main():
    df = pd.read_csv(DATA_DIR / "metadata.csv")
    rng = np.random.default_rng(0)

    def paths(n):
        idx = rng.choice(len(df), size=n, replace=False)
        out = []
        for i in idx:
            r = df.iloc[i]
            out.append(DATA_DIR / "images" / r.experiment / f"Plate{r.plate}" / f"{r.well}_s{r.site}.png")
        return out

    # ---- 1. PNG 解码吞吐 (单进程, 模拟 num_workers=0) ----
    ps = paths(200)
    t0 = time.perf_counter()
    for p in ps:
        with Image.open(p) as im:
            im = im.convert("RGB")
            a = np.asarray(im)
    dt = time.perf_counter() - t0
    print(f"[IO]   解码 {len(ps)} 张 256x256 PNG 耗时 {dt:.2f}s -> {len(ps)/dt:.1f} img/s (单进程)")

    # ---- 2. 全局 mean/std (1000 张) 与逐图标准化对比 ----
    ps = paths(1000)
    sums = np.zeros(3)
    sq = np.zeros(3)
    n = 0
    per_img_mean, per_img_std = [], []
    for p in ps:
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB")).astype(np.float64) / 255.0
        sums += a.reshape(-1, 3).sum(0)
        sq += (a.reshape(-1, 3) ** 2).sum(0)
        n += a.shape[0] * a.shape[1]
        per_img_mean.append(a.reshape(-1, 3).mean(0))
        per_img_std.append(a.reshape(-1, 3).std(0))
    gmean = sums / n
    gstd = np.sqrt(sq / n - gmean ** 2)
    per_img_mean = np.array(per_img_mean)
    per_img_std = np.array(per_img_std)
    print(f"[STAT] 全局 mean={np.round(gmean, 4).tolist()} std={np.round(gstd, 4).tolist()}")
    print(f"[STAT] 逐图 mean 的分布: {np.round(per_img_mean.mean(0), 4).tolist()} "
          f"(std {np.round(per_img_mean.std(0), 4).tolist()})")
    print(f"[STAT] 逐图 std  的分布: {np.round(per_img_std.mean(0), 4).tolist()} "
          f"(std {np.round(per_img_std.std(0), 4).tolist()})")
    print(f"[STAT] 逐图标准化后均值≈0: {np.round(per_img_mean.mean(0), 4).tolist()}  -> 使用实例标准化更稳")

    # ---- 3. GPU 前反向吞吐 ----
    if not torch.cuda.is_available():
        print("[GPU]  CUDA 不可用, 跳过")
        return
    dev = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    from torchvision.models import resnet18, resnet50

    for name, fn, bs in [("resnet18", resnet18, 64), ("resnet50", resnet50, 64)]:
        try:
            m = fn(weights=None, num_classes=1139).to(dev)
        except TypeError:
            m = fn(pretrained=False, num_classes=1139).to(dev)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        x = torch.randn(bs, 3, 256, 256, device=dev)
        y = torch.randint(0, 1139, (bs,), device=dev)
        for _ in range(3):  # warmup
            opt.zero_grad(); crit(m(x), y).backward(); opt.step()
        torch.cuda.synchronize()
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad(); crit(m(x), y).backward(); opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ips = iters * bs / dt
        print(f"[GPU]  {name:9s} bs={bs} 256x256: {dt/iters*1000:.0f} ms/iter -> {ips:.0f} img/s (train)")
        del m, opt, x, y
        torch.cuda.empty_cache()

    print(f"[GPU]  {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
