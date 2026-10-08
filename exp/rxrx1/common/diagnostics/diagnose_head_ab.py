"""A/B 诊断：JODA 的 Resnet18T 头部设计是否是可学习性的瓶颈。

背景：8 类 x 16 张（128 张）用 JODA `Resnet18T` 训练 240 步后 train_acc 仅 0.28
（baseline 0.125），无法过拟合。数据已确认正常（可视化显示细胞结构清晰、
实例标准化保留内容）。

JODA 的 Resnet18T = ResNetCls(ResNet(fc->1000 ImageNet logits), ClassificationHead(1000->256->128->C))
即 **head 输入是 1000 维 ImageNet logits**，且带 3 层 p=0.3 dropout。

对照方案：
  A. JODA Resnet18T                 : MLP 头接 1000d ImageNet logits（现状）
  B. JODA ResNet18F (only_features) : MLP 头接 512d avgpool 特征
  C. torchvision resnet18 + 线性头   : 512d -> C 单层线性（最标准）
  D. C + 冻结 backbone（线性探针式）  : 只训线性头

同一份数据、同样步数。若 C/D 能过拟合并 A 不能，则问题在头部设计。

用法:
    conda run -n joda python scripts/diagnose_head_ab.py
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
K_CLASSES, M_PER_CLASS, N_CLASSES = 8, 16, 1139


def build():
    from joda_al.data_loaders.classification.rxrx1_data_loader import (
        RxRx1Dataset, build_eval_transform, build_stratified_order, build_train_transform)
    import pandas as pd
    df = pd.read_csv(DATA_ROOT / "rxrx1_v1.0" / "metadata.csv")
    m = (df["dataset"] == "train") & (df["site"] == 1)
    df_train = df.iloc[np.where(m.values)[0]].reset_index(drop=True)
    init_pos, rest_pos = build_stratified_order(df_train, n_per_class=1)
    perm = list(init_pos) + list(rest_pos)
    tr = RxRx1Dataset(DATA_ROOT, "train", transform=build_train_transform(), order=perm)
    ev = RxRx1Dataset(DATA_ROOT, "train", transform=build_eval_transform(), order=perm)
    return tr, ev


def pick_classes(ds):
    import pandas as pd
    t = np.array(ds.targets)
    top = pd.Series(t).value_counts().index[:K_CLASSES].tolist()
    idx = []
    for c in top:
        idx += [int(i) for i in np.where(t == c)[0][:M_PER_CLASS]]
    # 把类别重映射到 0..K-1
    remap = {int(c): i for i, c in enumerate(sorted(top))}
    lab = np.array([remap[int(t[i])] for i in idx])
    return idx, lab, sorted(int(c) for c in top)


class Relabel(torch.utils.data.Dataset):
    def __init__(self, ds, idx, lab):
        self.ds, self.idx, self.lab = ds, idx, lab

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x, _ = self.ds[self.idx[i]]
        return x, int(self.lab[i])


@torch.no_grad()
def acc(model, ds, device, bs=32):
    model.eval()
    correct = total = 0
    for x, y in DataLoader(ds, batch_size=bs, num_workers=0):
        x, y = x.to(device), y.to(device)
        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def run(name, model, ds_tr, ds_ev, device, epochs=100, lr=3e-3, freeze_backbone=False):
    opt_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(opt_params, lr=lr)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
    hist = []
    for ep in range(epochs):
        model.train()
        if freeze_backbone:
            # 冻结除最后一层外的 BN 统计更新
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        tot = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tot += loss.item() * y.numel(); n += y.numel()
        if ep % 20 == 0 or ep == epochs - 1:
            a = acc(model, ds_ev, device)
            hist.append((ep, tot / n, a))
            print(f"    ep{ep:3d}: train_loss={tot/n:.4f} train_acc={a:.4f}")
    return hist[-1][2]


def main():
    device = torch.device("cpu")
    tr, ev = build()
    idx, lab, cls = pick_classes(tr)
    print(f"device={device}")
    print(f"任务: {K_CLASSES} 类 x {M_PER_CLASS} 张 = {len(idx)} 张, 类别={cls}")
    print(f"均匀猜测基线 acc = {1/K_CLASSES:.4f}\n")
    ds_tr = Relabel(tr, idx, lab)
    ds_ev = Relabel(ev, idx, lab)

    from joda_al.models import torchResnet
    from torchvision.models import resnet18 as tv_resnet18

    results = {}

    print("=" * 78)
    print("A. JODA Resnet18T  (MLP 头接 1000d ImageNet logits, 3x dropout0.3)")
    print("=" * 78)
    torch.manual_seed(0)
    mA = torchResnet.ResNet18(num_classes=K_CLASSES, pretrained=True, progress=False).to(device)
    results["A_JODA_Resnet18T_logits_head"] = run("A", mA, ds_tr, ds_ev, device)

    print("\n" + "=" * 78)
    print("B. JODA ResNet18F  (MLP 头接 512d avgpool 特征)")
    print("=" * 78)
    torch.manual_seed(0)
    try:
        mB = torchResnet.ResNet18F(num_classes=K_CLASSES, pretrained=True, progress=False).to(device)
        results["B_JODA_ResNet18F_feat_head"] = run("B", mB, ds_tr, ds_ev, device)
    except Exception as e:
        print(f"    [SKIP] {type(e).__name__}: {e}")

    print("\n" + "=" * 78)
    print("C. torchvision resnet18 + 单层线性头 (512 -> C), 预训练")
    print("=" * 78)
    torch.manual_seed(0)
    mC = tv_resnet18(weights="IMAGENET1K_V1")
    mC.fc = nn.Linear(512, K_CLASSES)
    mC = mC.to(device)
    results["C_torchvision_linear_head"] = run("C", mC, ds_tr, ds_ev, device)

    print("\n" + "=" * 78)
    print("D. 同 C 但冻结 backbone（只训线性头）")
    print("=" * 78)
    torch.manual_seed(0)
    mD = tv_resnet18(weights="IMAGENET1K_V1")
    mD.fc = nn.Linear(512, K_CLASSES)
    for pname, p in mD.named_parameters():
        if not pname.startswith("fc."):
            p.requires_grad = False
    mD = mD.to(device)
    results["D_frozen_backbone_linear"] = run("D", mD, ds_tr, ds_ev, device, freeze_backbone=True)

    print("\n" + "=" * 78)
    print("汇总（最终 eval 模式 train_acc）")
    print("=" * 78)
    for k, v in sorted(results.items(), key=lambda kv: -kv[1]):
        flag = "✅" if v > 0.8 else ("△" if v > 0.4 else "❌")
        print(f"  {flag} {k:38s} {v:.4f}")
    print(f"\n  随机基线 = {1/K_CLASSES:.4f}")


if __name__ == "__main__":
    main()
