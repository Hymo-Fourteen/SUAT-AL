"""诊断：确认 RxRx1 训练链路「有能力学习」。

背景：冒烟测试（1139 样本 × 2 epoch = 72 个优化步）train loss 停在 ln(1139)=7.0387 附近，
即模型只学到了「预测均匀分布」，没有判别信号。2 epoch 显然太少，但必须先排除
「pipeline 有 bug 导致永远学不动」这一可能，否则正式实验会白跑。

本脚本做两级诊断：
  A. 过拟合测试：拿极少样本（如 128 张 / 8 类），大幅训练。若不能把 train acc 拉到 ~1.0，
     说明链路有 bug（数据/标签/损失/梯度/归一化）。
  B. 真实任务趋势：用 1139 张初始集（1139 类），观察 train loss / acc 随 epoch 的走向。

用法:
    conda run -n joda python scripts/diagnose_rxrx1_learning.py --mode overfit
    conda run -n joda python scripts/diagnose_rxrx1_learning.py --mode trend --epochs 20
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path("/workspace/user/yuxuan/my_project/SUAT-AL")
sys.path.insert(0, str(ROOT / "JODA" / "src"))
DATA_ROOT = ROOT / "data" / "wilds"
N_CLASSES = 1139


def build():
    from joda_al.data_loaders.classification.rxrx1_data_loader import (
        RxRx1Dataset, build_eval_transform, build_stratified_order, build_train_transform)
    import pandas as pd

    df = pd.read_csv(DATA_ROOT / "rxrx1_v1.0" / "metadata.csv")
    m = (df["dataset"] == "train") & (df["site"] == 1)
    df_train = df.iloc[np.where(m.values)[0]].reset_index(drop=True)
    init_pos, rest_pos = build_stratified_order(df_train, n_per_class=1)
    perm = list(init_pos) + list(rest_pos)

    # 训练集带增强；评测集不带
    train_ds = RxRx1Dataset(DATA_ROOT, "train", transform=build_train_transform(), order=perm)
    eval_ds = RxRx1Dataset(DATA_ROOT, "train", transform=build_eval_transform(), order=perm)
    return train_ds, eval_ds, init_pos


def make_model(device, pretrained=True):
    from joda_al.models import torchResnet
    m = torchResnet.ResNet18(num_classes=N_CLASSES, pretrained=pretrained, progress=False)
    return m.to(device)


def device_of(force_cpu):
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    free, _ = torch.cuda.mem_get_info(0)
    if free > 8 * 1024 ** 3:
        return torch.device("cuda:0")
    print("  [INFO] GPU 显存不足，回落到 CPU")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_acc(model, ds, indices, device, bs=64):
    model.eval()
    loader = DataLoader(Subset(ds, indices), batch_size=bs, shuffle=False, num_workers=4)
    correct = total = 0
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        correct += (logits.argmax(1).cpu() == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def run_overfit(device, n_samples=128, epochs=60, lr=3e-3):
    """正确的过拟合测试：少类 + 每类多样本。

    ⚠️ 注意：不能简单取前 n 张 —— 分层顺序下前 128 张恰好是 128 个**不同**的类，
    那是 1-shot × 128 类问题，本身极难，无法区分「链路 bug」与「任务太难」。
    这里显式挑出样本数最多的 K 个类，每类取 M 张。
    """
    K_CLASSES, M_PER_CLASS = 8, 16
    print("=" * 78)
    print(f"A. 过拟合测试: {K_CLASSES} 类 x {M_PER_CLASS} 张 = {K_CLASSES*M_PER_CLASS} 张, "
          f"{epochs} epoch, lr={lr}")
    print("=" * 78)
    train_ds, eval_ds, init_pos = build()

    # 从整个池里挑样本数最多的 K 个类
    import pandas as pd
    targets = np.array(train_ds.targets)
    counts = pd.Series(targets).value_counts()
    top_cls = counts.index[:K_CLASSES].tolist()
    idx = []
    for c in top_cls:
        idx += [int(i) for i in np.where(targets == c)[0][:M_PER_CLASS]]
    labels = targets[idx]
    n_cls = len(np.unique(labels))
    print(f"  选中类别: {sorted(top_cls)}")
    print(f"  实际类别数: {n_cls}, 均匀猜测基线 acc = 1/{n_cls} = {1/n_cls:.4f}")

    model = make_model(device)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(Subset(train_ds, idx), batch_size=32, shuffle=True, num_workers=4)

    for ep in range(epochs):
        model.train()
        tot_loss = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * y.numel(); n += y.numel()
        if ep % 10 == 0 or ep == epochs - 1:
            acc = evaluate_acc(model, eval_ds, idx, device)
            print(f"  epoch {ep:3d}: train_loss={tot_loss/n:.4f}  train_acc={acc:.4f}")
    acc = evaluate_acc(model, eval_ds, idx, device)
    ok = acc > 0.8
    print(f"\n  最终 train_acc = {acc:.4f}  ->  {'✅ 链路可学习' if ok else '❌ 无法过拟合，链路有 bug'}")
    return ok


def run_trend(device, epochs=20, lr=1e-3, bs=64):
    print("=" * 78)
    print(f"B. 真实任务趋势: 1139 类 / 1139 张初始集, {epochs} epoch, lr={lr}, bs={bs}")
    print("=" * 78)
    train_ds, eval_ds, init_pos = build()
    idx = list(range(1139))
    print(f"  均匀猜测基线 acc = 1/1139 = {1/1139:.5f}")
    print(f"  均匀猜测基线 loss = ln(1139) = {np.log(1139):.4f}")

    model = make_model(device)
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(Subset(train_ds, idx), batch_size=bs, shuffle=True, num_workers=4)
    n_batches = len(loader)
    print(f"  每 epoch batch 数: {n_batches}")

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot_loss = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * y.numel(); n += y.numel()
        acc = evaluate_acc(model, eval_ds, idx, device)
        el = time.perf_counter() - t0
        print(f"  epoch {ep:3d}: train_loss={tot_loss/n:.4f}  train_acc={acc:.4f}  ({el:.0f}s)")
    print(f"\n  总耗时 {time.perf_counter()-t0:.0f}s ({device})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["overfit", "trend", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = device_of(a.cpu)
    print(f"device = {dev}")
    if a.mode in ("overfit", "both"):
        run_overfit(dev)
    if a.mode in ("trend", "both"):
        run_trend(dev, epochs=a.epochs)
