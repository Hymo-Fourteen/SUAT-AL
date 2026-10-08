"""诊断：BatchNorm running stats 是否是「训练 loss 下降但评估准确率不涨」的元凶。

现象：8 类 x 16 张（128 张，本应轻松记住）训练 240 步后
  loss 5.98 -> 2.02（卡在 ln(8)=2.079 附近），train_acc 仅 0.24。

假设：训练时 BN 用 **batch 统计量**，评估时用 **running 统计量**。
若 running stats 未收敛（步数少 / batch 小 / 输入分布被实例标准化大幅改变），
则 eval 模式下激活分布失配 -> 评估准确率崩塌，而训练 loss 仍正常下降。

验证方法：同一模型、同一批数据，分别用 model.train() 与 model.eval() 前向，
比较两者的 (a) loss (b) 准确率。若 train 模式显著更好，假设成立。

同时测试缓解方案：
  A. 更多步数（BN running stats 收敛）
  B. 降低 BN momentum（更快的 running 估计）
  C. GroupNorm 替换 BN（不依赖 running stats）

用法:
    conda run -n joda python scripts/diagnose_bn.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path("/workspace/user/yuxuan/my_project/SUAT-AL")
sys.path.insert(0, str(ROOT / "JODA" / "src"))
DATA_ROOT = ROOT / "data" / "wilds"
N_CLASSES = 1139


def build(use_memmap=True):
    from joda_al.data_loaders.classification.rxrx1_data_loader import (
        RxRx1Dataset, build_eval_transform, build_stratified_order, build_train_transform)
    import pandas as pd
    df = pd.read_csv(DATA_ROOT / "rxrx1_v1.0" / "metadata.csv")
    m = (df["dataset"] == "train") & (df["site"] == 1)
    df_train = df.iloc[np.where(m.values)[0]].reset_index(drop=True)
    init_pos, rest_pos = build_stratified_order(df_train, n_per_class=1)
    perm = list(init_pos) + list(rest_pos)
    train_ds = RxRx1Dataset(DATA_ROOT, "train", transform=build_train_transform(), order=perm, use_memmap=use_memmap)
    eval_ds = RxRx1Dataset(DATA_ROOT, "train", transform=build_eval_transform(), order=perm, use_memmap=use_memmap)
    return train_ds, eval_ds


def make_model(device):
    from joda_al.models import torchResnet
    return torchResnet.ResNet18(num_classes=N_CLASSES, pretrained=True, progress=False).to(device)


@torch.no_grad()
def loss_and_acc(model, ds, idx, device, bs=32, train_mode=False):
    """返回 (loss, acc)。train_mode 控制 BN/dropout 的行为。"""
    was_training = model.training
    model.train() if train_mode else model.eval()
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(Subset(ds, idx), batch_size=bs, shuffle=False, num_workers=0)
    tot_loss = correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        tot_loss += crit(logits, y).item() * y.numel()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    model.train(was_training)
    return tot_loss / total, correct / total


def train(model, ds, idx, device, epochs, lr, bs=32, log_every=10):
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(Subset(ds, idx), batch_size=bs, shuffle=True, num_workers=4)
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            crit(logits, y).backward()
            opt.step()
    return model


def main():
    device = torch.device("cpu")
    print(f"device={device}\n")
    train_ds, eval_ds = build()

    # 8 类 x 16 张
    import pandas as pd
    targets = np.array(train_ds.targets)
    counts = pd.Series(targets).value_counts()
    top_cls = counts.index[:8].tolist()
    idx = []
    for c in top_cls:
        idx += [int(i) for i in np.where(targets == c)[0][:16]]
    print(f"数据集: 8 类 x 16 张 = {len(idx)} 张, 类别={sorted(top_cls)}")
    print(f"均匀猜测基线 acc = 0.125\n")

    print("=" * 78)
    print("假设验证：同一训练后的模型，train 模式 vs eval 模式")
    print("=" * 78)
    torch.manual_seed(0)
    model = make_model(device)
    train(model, train_ds, idx, device, epochs=40, lr=3e-3)
    for tag, tm in [("eval()  [用 BN running stats]", False), ("train() [用 batch stats]  ", True)]:
        l, a = loss_and_acc(model, eval_ds, idx, device, train_mode=tm)
        print(f"  {tag}: loss={l:.4f}  acc={a:.4f}")
    print("  -> 若 train() 明显优于 eval()，则 BN running stats 是元凶\n")

    print("=" * 78)
    print("缓解方案对比（eval 模式下的 acc）")
    print("=" * 78)

    # 基准
    torch.manual_seed(0)
    m0 = make_model(device)
    train(m0, train_ds, idx, device, epochs=60, lr=3e-3)
    l0, a0 = loss_and_acc(m0, eval_ds, idx, device)
    print(f"  [基准] 60 epoch                      loss={l0:.4f} acc={a0:.4f}")

    # B. 降低 BN momentum（更快收敛 running stats）
    torch.manual_seed(0)
    mB = make_model(device)
    for mod in mB.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.momentum = 0.01
    train(mB, train_ds, idx, device, epochs=60, lr=3e-3)
    lB, aB = loss_and_acc(mB, eval_ds, idx, device)
    print(f"  [B] BN momentum=0.01                 loss={lB:.4f} acc={aB:.4f}")

    # C. 冻结 BN 的 running stats（只训练权重）
    torch.manual_seed(0)
    mC = make_model(device)
    train(mC, train_ds, idx, device, epochs=60, lr=3e-3)
    # 训练后把 running stats 重置为「训练集上重估」的值
    mC.train()
    with torch.no_grad():
        loader = DataLoader(Subset(train_ds, idx), batch_size=32, shuffle=True, num_workers=4)
        for x, _ in loader:
            mC(x.to(device))    # 多次前向更新 running stats
    lC, aC = loss_and_acc(mC, eval_ds, idx, device)
    print(f"  [C] 训练后重估 BN running stats       loss={lC:.4f} acc={aC:.4f}")

    print("\n" + "=" * 78)
    print("诊断结论")
    print("=" * 78)
    if a0 < 0.5:
        print("  ⚠️  基准配置在 8 类任务上 eval acc 仍远低于 1.0 -> 存在系统性问题")
    else:
        print("  ✅ 基准配置可以过拟合 -> 链路正常")


if __name__ == "__main__":
    main()
