"""线性探针诊断：判断「预训练 backbone + 预处理」是否保留判别信息。

动机：过拟合诊断显示 loss 稳定下降（7.37 -> 3.16）但 train_acc 卡在 ~4.7%
（128 样本、240 个优化步、baseline 0.78%）。正常 ResNet18 应在几百步内记住 128 张图。
所以怀疑问题不在优化，而在「送入 head 的特征本身不具判别性」。

JODA 的 Resnet18T 把 **backbone 的 1000 维 ImageNet logits**（resnet.fc 输出）接到
3 层 MLP head。若这些 logits 对本任务近似常数，head 只能学类别先验 -> 极慢。

本脚本用「冻结 backbone + 线性分类器」直接检验特征质量，并对比四种预处理的差异：
  A. 逐图实例标准化（WILDS 官方）
  B. 全局常数标准化（用本数据集统计量）
  C. ImageNet 标准化
  D. 不标准化（仅 /255）

特征来源也对比两种：
  1. backbone avgpool 后的 512 维特征
  2. resnet.fc 输出的 1000 维 ImageNet logits（JODA Resnet18T 实际用的）

用法:
    conda run -n joda python scripts/probe_rxrx1_features.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/workspace/user/yuxuan/my_project/SUAT-AL")
sys.path.insert(0, str(ROOT / "JODA" / "src"))
DATA_ROOT = ROOT / "data" / "wilds"
N_CLASSES = 1139
N_TRAIN = 1139        # 与 AL 初始集一致
N_TEST = 3000         # 从池里另取，用于评估

MEAN = np.array([0.0221, 0.0626, 0.0395], dtype=np.float32)
STD = np.array([0.0461, 0.0643, 0.0378], dtype=np.float32)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RxRaw(Dataset):
    """返回原始 PIL，不做任何标准化，由外部按方案处理。"""

    def __init__(self, root, indices):
        import pandas as pd
        self.root = Path(root)
        df = pd.read_csv(self.root / "metadata.csv")
        self.df = df
        self.indices = list(indices)
        rel = df.apply(lambda r: f"images/{r.experiment}/Plate{r.plate}/{r.well}_s{r.site}.png", axis=1).values
        self.paths = [str(self.root / rel[i]) for i in self.indices]
        self.labels = [int(df["sirna_id"].values[i]) for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
        return a, self.labels[i]


def normalizer(name):
    if name == "instance":
        def f(a):  # a: (H,W,3) in [0,1]
            t = torch.from_numpy(a).permute(2, 0, 1)
            m = t.mean(dim=(1, 2), keepdim=True)
            s = t.std(dim=(1, 2), unbiased=False, keepdim=True)
            s = torch.where(s == 0, torch.ones_like(s), s)
            return (t - m) / s
        return f
    if name == "global":
        def f(a):
            t = torch.from_numpy(a).permute(2, 0, 1)
            return (t - torch.from_numpy(MEAN).view(3, 1, 1)) / torch.from_numpy(STD).view(3, 1, 1)
        return f
    if name == "imagenet":
        def f(a):
            t = torch.from_numpy(a).permute(2, 0, 1)
            return (t - torch.from_numpy(IMAGENET_MEAN).view(3, 1, 1)) / torch.from_numpy(IMAGENET_STD).view(3, 1, 1)
        return f
    if name == "none":
        return lambda a: torch.from_numpy(a).permute(2, 0, 1)
    raise ValueError(name)


@torch.no_grad()
def extract(backbone, ds, norm_name, device, bs=64, num_workers=8):
    f = normalizer(norm_name)
    feats_avg, feats_logits, labels = [], [], []
    loader = DataLoader(ds, batch_size=bs, num_workers=num_workers, shuffle=False)
    for a, y in loader:
        x = torch.stack([f(a[i].numpy()) for i in range(a.shape[0])]).to(device)
        # backbone: ResNet -> (logits(1000), pooled(512)?) 视实现而定，统一取中间量
        out = backbone(x)
        if isinstance(out, (tuple, list)):
            logits = out[0]
            pooled = out[1]
        else:
            logits = out
            pooled = None
        feats_logits.append(logits.cpu().numpy())
        if pooled is not None and pooled.ndim == 2:
            feats_avg.append(pooled.cpu().numpy())
        labels.append(np.asarray(y))
    return (np.concatenate(feats_avg) if feats_avg else None,
            np.concatenate(feats_logits),
            np.concatenate(labels))


def probe(F_tr, y_tr, F_te, y_te, tag):
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
    clf.fit(F_tr, y_tr)
    acc = clf.score(F_te, y_te)
    print(f"    {tag:34s} dim={F_tr.shape[1]:5d}  test_acc={acc:.4f}  "
          f"(={acc*1139:.1f}x 随机)")
    return acc


def main():
    device = torch.device("cpu")
    print(f"device={device}  (探针为证明性诊断, CPU 足够)")
    print(f"随机基线 acc = 1/{N_CLASSES} = {1/N_CLASSES:.5f}\n")

    # 与 AL 初始集一致的样本 + 另取测试样本
    import pandas as pd
    df = pd.read_csv(DATA_ROOT / "rxrx1_v1.0" / "metadata.csv")
    m = (df["dataset"] == "train") & (df["site"] == 1)
    tr_pos = np.where(m.values)[0]

    from joda_al.data_loaders.classification.rxrx1_data_loader import build_stratified_order
    df_train = df.iloc[tr_pos].reset_index(drop=True)
    init_pos, rest_pos = build_stratified_order(df_train, n_per_class=1)
    train_idx = [int(tr_pos[i]) for i in init_pos[:N_TRAIN]]
    test_idx = [int(tr_pos[i]) for i in rest_pos[:N_TEST]]
    print(f"探针训练集 {len(train_idx)} 张 / 测试集 {len(test_idx)} 张\n")

    ds_tr = RxRaw(DATA_ROOT / "rxrx1_v1.0", train_idx)
    ds_te = RxRaw(DATA_ROOT / "rxrx1_v1.0", test_idx)

    from joda_al.models import torchResnet
    # ResNet18base(only_features=False) -> 纯 ResNet，forward 返回 (out, outf, acts)
    backbone = torchResnet.ResNet18base(num_classes=1000, pretrained=True, progress=False,
                                        only_features=False).to(device).eval()
    print("backbone: ResNet18base(pretrained=ImageNet, num_classes=1000)")

    results = {}
    for norm_name in ["instance", "global", "imagenet", "none"]:
        print(f"\n  --- 预处理: {norm_name} ---")
        Favg_tr, Flog_tr, y_tr = extract(backbone, ds_tr, norm_name, device)
        Favg_te, Flog_te, y_te = extract(backbone, ds_te, norm_name, device)
        # 特征是否近似常数的检查
        print(f"    avgpool 特征 std(跨样本)= {Favg_tr.std(0).mean():.4f} "
              f"| ImageNet logits std(跨样本)= {Flog_tr.std(0).mean():.4f}")
        a1 = probe(Favg_tr, y_tr, Favg_te, y_te, "backbone avgpool 512d")
        a2 = probe(Flog_tr, y_tr, Flog_te, y_te, "resnet.fc 1000d (JODA 实际用)")
        results[(norm_name, "avgpool")] = a1
        results[(norm_name, "fc_logits")] = a2

    print("\n" + "=" * 78)
    print("结论汇总（test_acc）")
    print("=" * 78)
    print(f"{'预处理':<12}{'avgpool 512d':>16}{'fc 1000d':>16}")
    for n in ["instance", "global", "imagenet", "none"]:
        print(f"{n:<12}{results[(n,'avgpool')]:>16.4f}{results[(n,'fc_logits')]:>16.4f}")
    print(f"\n随机基线: {1/N_CLASSES:.5f}")
    best = max(results.items(), key=lambda kv: kv[1])
    print(f"最佳组合: {best[0][0]} + {best[0][1]} -> {best[1]:.4f}")
    if best[1] < 0.02:
        print("⚠️  所有组合都接近随机 -> 特征无判别性，需要改模型/预处理设计")
    else:
        print("✅ 存在明显优于随机的组合 -> backbone 特征有判别性")


if __name__ == "__main__":
    main()
