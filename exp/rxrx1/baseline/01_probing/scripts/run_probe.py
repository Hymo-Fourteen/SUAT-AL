#!/usr/bin/env python
"""01 · Probing — 冻结 DINOv3 特征的线性探针。

回答的问题：冻结的 DINOv3 ViT-B/16 特征，在 B60 的 696 个 InD 类别上是否可分？
自变量：输入归一化方式（imagenet / instance）。
参数、指标、判定规则见 `../design/protocol.md`；设计取舍见 `../design/rationale.md`。

用法::

    python exp/rxrx1/baseline/01_probing/scripts/run_probe.py \
        --norms imagenet instance --splits pool id_test ood_test --device auto

    # 复用已提取的特征，只重算分类器
    python exp/rxrx1/baseline/01_probing/scripts/run_probe.py --skip-extract

产物（默认写到 `01_probing/results/`）：
    features/<norm>_<split>.npz     特征 + 标签 + experiment 名
    probe_matrix.csv                 全部（归一化 × split）指标
    probe_matrix.md                  Markdown 表（供报告引用）
    run.log                          完整 stdout
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from exp.rxrx1.common.rxrx1_dataset import RxRx1ImageListDataset  # noqa: E402
from exp.rxrx1.common.splits import (  # noqa: E402
    image_rel_path,
    load_metadata,
    split_indices,
)

EXP_DIR = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "01_probing"
DATA_DIR = REPO_ROOT / "data" / "wilds" / "rxrx1_v1.0"
IND_CONFIG = REPO_ROOT / "exp" / "rxrx1" / "baseline" / "configs" / "ind696.json"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
def _rel(p: Path) -> str:
    """相对仓库根显示路径；不在仓库内则原样返回。

    `Path.relative_to` 在目标不在子路径下会抛 ValueError（例如 `--out /tmp/...`），
    而实验输出目录允许放在仓库外，所以不能直接用它格式化。
    （同 `exp/rxrx1/common/eval_offline.py` 的 `_rel`。）
    """
    p = Path(p)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


class Tee:
    """同时写 stdout 与文件，保证终端退出后仍有完整日志。"""

    def __init__(self, path: Path):
        self.path = path
        self.file = open(path, "w", encoding="utf-8")

    def write(self, text: str) -> None:
        sys.__stdout__.write(text)
        self.file.write(text)

    def flush(self) -> None:
        sys.__stdout__.flush()
        self.file.flush()

    def close(self) -> None:
        self.file.close()


# --------------------------------------------------------------------------- #
# 变换
# --------------------------------------------------------------------------- #
class Normalize_CHW:
    """PIL / ndarray / tensor -> 归一化后的 float32 CHW 张量。

    两种模式：
      * ``imagenet``  : DINOv3 官方预处理（固定 mean/std）
      * ``instance``  : 逐图逐通道标准化（RxRx1 惯用）
    """

    def __init__(self, mode: str):
        if mode not in ("imagenet", "instance"):
            raise ValueError(f"未知归一化方式: {mode!r}")
        self.mode = mode

    def __call__(self, image):
        from torchvision.transforms import functional as TF

        if isinstance(image, torch.Tensor):
            t = image.float()
            if t.dtype != torch.float32:
                t = t.float()
            if t.max() > 1.5:  # 假定是 0-255
                t = t / 255.0
        elif isinstance(image, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(image))
            if t.ndim == 3 and t.shape[-1] in (1, 3):
                t = t.permute(2, 0, 1)
            t = t.float()
            if t.max() > 1.5:
                t = t / 255.0
        else:  # PIL
            t = TF.pil_to_tensor(image).float() / 255.0

        if self.mode == "imagenet":
            return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
        mean = t.mean(dim=(1, 2), keepdim=True)
        std = t.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return (t - mean) / std


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def build_split_records(
    meta, indices: Sequence[int], lut: Dict[int, int]
) -> List[Tuple[str, int, str, str, str]]:
    """把 metadata 行索引转成 `RxRx1ImageListDataset` 需要的记录。

    只保留类别 ∈ InD696 的行；标签重映射为 ``0..695``。
    """
    records = []
    for i in indices:
        row = meta.iloc[int(i)]
        cid = int(row["sirna_id"])
        if cid not in lut:
            continue
        records.append(
            (
                str(DATA_DIR / image_rel_path(row)),
                lut[cid],
                "file",
                str(row["cell_type"]),
                str(row["experiment"]),
            )
        )
    return records


@torch.no_grad()
def extract_features(
    backbone, dataset, device, batch_size: int, num_workers: int
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (特征 [N,768] float32, 标签 [N] int64)。"""
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )
    feats, labels = [], []
    n_seen = 0
    total = len(dataset)
    t0 = time.time()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = backbone(x)
        f = out[1] if isinstance(out, (tuple, list)) else out
        feats.append(f.detach().float().cpu().numpy())
        labels.append(np.asarray(y, dtype=np.int64))
        n_seen += len(y)
        if n_seen % (batch_size * 20) < batch_size or n_seen == total:
            rate = n_seen / max(time.time() - t0, 1e-6)
            print(f"      {n_seen}/{total} ({rate:.0f} img/s)", flush=True)
    return np.concatenate(feats), np.concatenate(labels)


def l2_normalize(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norm, eps)


# --------------------------------------------------------------------------- #
# 分类器：投影头 + 线性头（v0.2）
# --------------------------------------------------------------------------- #
class ProjectionHead(nn.Module):
    """可训练的 MLP 投影头：``d_in → dims[0] → dims[1] → …``。

    与分类头的区别（协议 v0.2 §7.2）：
      * 投影头改变的是**特征空间的几何**（后续支持域 P/N 建在其输出上）
      * 分类头只是在给定几何上做线性划分
    因此两者在代码、日志与参数配置里必须分开命名。
    """

    def __init__(self, d_in: int, dims: Sequence[int], act: str = "gelu",
                 normalize: bool = False, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        prev = int(d_in)
        for d in dims:
            layers.append(nn.Linear(prev, int(d)))
            layers.append(nn.GELU() if act == "gelu" else nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = int(d)
        self.net = nn.Sequential(*layers)
        self.out_dim = prev
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        if self.normalize:
            z = torch.nn.functional.normalize(z, dim=1)
        return z


class ProbeModel(nn.Module):
    """投影头（可选，``proj_dims`` 为空则为 Identity）+ 线性分类头。"""

    def __init__(self, d_in: int, proj_dims: Sequence[int] | None,
                 num_classes: int, act: str = "gelu",
                 proj_normalize: bool = False, dropout: float = 0.0):
        super().__init__()
        proj_dims = list(proj_dims or [])
        if proj_dims:
            self.proj: nn.Module = ProjectionHead(
                d_in, proj_dims, act, proj_normalize, dropout)
            d_out = self.proj.out_dim          # type: ignore[attr-defined]
        elif dropout > 0:
            # 无投影时，把 dropout 直接作用在输入特征上
            self.proj = nn.Dropout(dropout)
            d_out = int(d_in)
        else:
            self.proj = nn.Identity()
            d_out = int(d_in)
        self.cls = nn.Linear(d_out, num_classes)
        self.proj_dims = proj_dims

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """返回投影后的特征 z'（建支持域用）。"""
        return self.proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cls(self.proj(x))


def train_probe(
    Xtr: np.ndarray, ytr: np.ndarray, num_classes: int, device,
    epochs: int, lr: float, weight_decay: float, batch_size: int, seed: int,
    proj_dims: Sequence[int] | None = None, act: str = "gelu",
    proj_normalize: bool = False, verbose: bool = True,
    optimizer: str = "adamw", dropout: float = 0.0,
    Xval: np.ndarray | None = None, yval: np.ndarray | None = None,
    eval_every: int = 5, patience: int = 3,
) -> Tuple[ProbeModel, Dict[str, float]]:
    """训练投影头+分类头。Xval/yval 非空时启用早停（按 val 准确率选最优 epoch）。"""
    torch.manual_seed(seed)
    model = ProbeModel(Xtr.shape[1], proj_dims, num_classes, act,
                       proj_normalize, dropout).to(device)
    n_proj = sum(p.numel() for p in model.proj.parameters())
    if verbose:
        print(f"      投影头 {list(proj_dims or []) or 'Identity'}  "
              f"参数={n_proj/1e3:.1f}K  分类头参数="
              f"{sum(p.numel() for p in model.cls.parameters())/1e3:.1f}K  "
              f"dropout={dropout}")
    opt_cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    ds = TensorDataset(
        torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    xv = torch.from_numpy(Xval).float().to(device) if Xval is not None else None
    yv = torch.from_numpy(yval).long().to(device) if yval is not None else None
    best_acc, best_state, best_ep, bad = -1.0, None, 0, 0

    for ep in range(1, epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss) * len(yb)
            correct += int((logits.argmax(1) == yb).sum())
            total += len(yb)

        if xv is not None and (ep % eval_every == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                vacc = float((model(xv).argmax(1) == yv).float().mean())
            if vacc > best_acc:
                best_acc, best_ep, bad = vacc, ep, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
            if verbose:
                print(f"      ep {ep:3d}  loss={loss_sum/total:.4f}  "
                      f"train={correct/total:.4f}  val={vacc:.4f}  "
                      f"best={best_acc:.4f}@{best_ep}", flush=True)
            if bad >= patience:
                print(f"      早停于 epoch {ep}（最优 val={best_acc:.4f} @ ep{best_ep}）")
                break
        elif verbose and (ep == 1 or ep % 20 == 0):
            print(f"      epoch {ep:3d}/{epochs}  loss={loss_sum / total:.4f}  "
                  f"train_acc={correct / total:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(f"      已回滚到最优 epoch {best_ep}（val={best_acc:.4f}）")
    model.eval()
    return model, {"best_val_acc": best_acc, "best_epoch": best_ep}


@torch.no_grad()
def embed_stats(model, X: np.ndarray, y: np.ndarray, device,
                batch_size: int = 4096, n_q: int = 1500) -> Dict[str, float]:
    """投影后特征 z' 的几何统计（协议 v0.2 §7.4）。"""
    Z = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
        Z.append(model.embed(xb).float().cpu().numpy())
    Z = np.concatenate(Z)
    Zn = l2_normalize(Z)
    aniso = float(np.linalg.norm(Z.mean(0)) / max(np.linalg.norm(Z, axis=1).mean(), 1e-9))
    rng = np.random.default_rng(0)
    qi = rng.choice(len(Zn), min(n_q, len(Zn)), replace=False)
    S = Zn[qi] @ Zn.T
    S[np.arange(len(qi)), qi] = -np.inf
    nn_idx = S.argmax(1)
    knn = float((y[nn_idx] == y[qi]).mean())
    Ss = Zn[qi] @ Zn[qi].T
    off = ~np.eye(len(qi), dtype=bool)
    return {
        "proj_dim": int(Z.shape[1]),
        "proj_aniso": aniso,
        "proj_cos_mean": float(Ss[off].mean()),
        "proj_knn1": knn,
    }


@torch.no_grad()
def predict(model, X: np.ndarray, device, batch_size: int = 4096) -> np.ndarray:
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def parse_proj_configs(spec: str) -> List[Tuple[str, Tuple[int, ...]]]:
    """解析 ``--proj-configs``：分号分隔多个配置，逗号分隔每层维度。

    例：``"linear;512,256;1024,256"`` →
        [("linear", ()), ("p512-256", (512,256)), ("p1024-256", (1024,256))]
    """
    out: List[Tuple[str, Tuple[int, ...]]] = []
    for raw in spec.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        if raw.lower() in ("linear", "none"):
            out.append(("linear", ()))
        else:
            dims = tuple(int(x) for x in raw.replace(" ", "").split(",") if x)
            out.append(("p" + "-".join(map(str, dims)), dims))
    return out


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, experiments: Sequence[str],
    num_classes: int,
) -> Dict[str, float]:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    labels = list(range(num_classes))
    acc = float((y_pred == y_true).mean())
    bal = float(balanced_accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, labels=labels,
                         average="macro", zero_division=0))

    per_exp: Dict[str, float] = {}
    exp_arr = np.asarray(experiments)
    for e in np.unique(exp_arr):
        m = exp_arr == e
        per_exp[str(e)] = float((y_pred[m] == y_true[m]).mean())

    recalls = []
    for c in labels:
        m = y_true == c
        if m.sum() == 0:
            continue
        recalls.append(float((y_pred[m] == c).mean()))

    return {
        "acc": acc,
        "balanced_acc": bal,
        "f1_macro": f1m,
        "acc_avg_exp": float(np.mean(list(per_exp.values()))),
        "acc_worst_exp": float(np.min(list(per_exp.values()))),
        "n_experiments": len(per_exp),
        "n_classes_present": len(recalls),
        "n_zero_recall": int(sum(1 for r in recalls if r == 0.0)),
        "recall_median": float(np.median(recalls)) if recalls else float("nan"),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norms", nargs="+", default=["imagenet", "instance"],
                    choices=["imagenet", "instance"])
    ap.add_argument("--splits", nargs="+", default=["pool", "id_test", "ood_test"],
                    choices=["pool", "id_test", "ood_val", "ood_test"])
    ap.add_argument("--early-stop", action="store_true",
                    help="用 --val-split（默认 ood_val）选最优 epoch 并回滚")
    ap.add_argument("--val-split", default="ood_val", choices=["ood_val"])
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=3,
                    help="连续 N 次评估无提升则早停")
    ap.add_argument("--model", default="DinoV3B")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=200,
                    help="默认 200：50 epoch 严重欠拟合（见 results/DIAGNOSIS.md）")
    ap.add_argument("--lr", type=float, default=1e-2,
                    help="默认 1e-2：1e-3 欠拟合")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="默认 0：L2 归一化后特征幅值极小(单维~0.036)，"
                         "wd=1e-4 会把权重压向 0，train_acc 从 46%% 崩到 3%%")
    ap.add_argument("--cls-batch-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optimizer", default="adamw", choices=["adam", "adamw"],
                    help="默认 adamw（解耦权重衰减）。Adam+L2 在 lr=1e-2 下会把"
                         "权重压到 0，详见 DIAGNOSIS.md")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--wd-grid", default=None,
                    help="逗号分隔的 weight_decay 网格，覆盖 --weight-decay")
    ap.add_argument("--dropout-grid", default=None,
                    help="逗号分隔的 dropout 网格，覆盖 --dropout")
    ap.add_argument("--proj-configs", default="linear;512,256",
                    help="分号分隔的投影头配置，逗号分隔层宽。"
                         "linear=无投影（v0.1 baseline）；默认 linear;512,256")
    ap.add_argument("--proj-act", default="gelu", choices=["gelu", "relu"])
    ap.add_argument("--proj-normalize", action="store_true",
                    help="对投影输出 z' 做 L2 归一化（默认关）")
    ap.add_argument("--verbose-train", action="store_true",
                    help="每 20 epoch 打印训练进度")
    ap.add_argument("--limit", type=int, default=0,
                    help="调试：每个 split 只取前 N 条（0=全量）")
    ap.add_argument("--use-memmap", default="auto",
                    choices=["auto", "on", "off"])
    ap.add_argument("--skip-extract", action="store_true",
                    help="复用 results/features 下已有特征")
    ap.add_argument("--out", default=str(EXP_DIR / "results"))
    args = ap.parse_args()
    args.proj_configs = parse_proj_configs(args.proj_configs)
    if not args.proj_configs:
        raise SystemExit("--proj-configs 为空")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    (out_dir / "features").mkdir(parents=True, exist_ok=True)

    log = Tee(out_dir / "run.log")
    sys.stdout = log
    try:
        return _run(args, out_dir)
    finally:
        sys.stdout = sys.__stdout__
        log.close()


def _run(args, out_dir: Path) -> int:
    import pandas as pd
    from joda_al.models import dinov3  # 延迟导入（需要 JODA/src 在 path 上）

    t_start = time.time()
    print("=" * 78)
    print("01 · Probing — 冻结特征线性探针")
    print("=" * 78)

    # ---- 设备 ---- #
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device={device}  model={args.model}")

    # ---- 类别与数据 ---- #
    ind = json.loads(IND_CONFIG.read_text(encoding="utf-8"))
    class_ids: List[int] = [int(c) for c in ind["class_ids"]]
    lut = {c: i for i, c in enumerate(class_ids)}
    num_classes = len(class_ids)
    print(f"InD 类别数={num_classes}（source: {_rel(IND_CONFIG)}）")

    meta = load_metadata(DATA_DIR)
    idx = split_indices(meta)
    print(f"metadata 行数={len(meta)}  splits={ {k: len(v) for k, v in idx.items()} }")

    datasets = {}
    splits_to_load = list(args.splits)
    if args.early_stop and args.val_split not in splits_to_load:
        splits_to_load.append(args.val_split)   # 验证集也要提特征
    for split_name in splits_to_load:
        recs = build_split_records(meta, idx[split_name], lut)
        if args.limit:
            recs = recs[: args.limit]
        datasets[split_name] = recs
        exps = len({r[4] for r in recs})
        print(f"  {split_name:9s} 样本={len(recs):6d}  experiment={exps}")

    # ---- backbone ---- #
    print(f"\n加载 backbone（冻结）…")
    backbone = getattr(dinov3, args.model)(
        num_classes=num_classes, pretrained=True, freeze_backbone=True).to(device)
    backbone.eval()
    print(f"  embDim={backbone.embDim}  可训练参数="
          f"{sum(p.numel() for p in backbone.parameters() if p.requires_grad)}")

    # ---- 逐配置提取 / 训练 / 评估 ---- #
    rows = []
    feat_cache: Dict[Tuple[str, str], Path] = {}
    wd_list = ([float(x) for x in args.wd_grid.split(",")]
               if args.wd_grid else [args.weight_decay])
    do_list = ([float(x) for x in args.dropout_grid.split(",")]
               if args.dropout_grid else [args.dropout])

    for norm in args.norms:
        transform = Normalize_CHW(norm)
        X_by_split: Dict[str, np.ndarray] = {}
        y_by_split: Dict[str, np.ndarray] = {}
        exp_by_split: Dict[str, Sequence[str]] = {}

        for split_name, recs in datasets.items():
            npz = out_dir / "features" / f"{norm}_{split_name}.npz"
            feat_cache[(norm, split_name)] = npz
            if args.skip_extract and npz.is_file():
                d = np.load(npz, allow_pickle=True)
                X_by_split[split_name] = d["X"]
                y_by_split[split_name] = d["y"]
                exp_by_split[split_name] = list(d["experiments"])
                print(f"\n[{norm}] {split_name}: 复用缓存 {npz.name} "
                      f"{X_by_split[split_name].shape}")
                continue

            print(f"\n[{norm}] 提取 {split_name} 特征 …")
            ds = RxRx1ImageListDataset(
                recs, image_root=DATA_DIR, sample_size=256,
                transform=transform, use_memmap=args.use_memmap)
            X, y = extract_features(
                backbone, ds, device, args.batch_size, args.num_workers)
            exps = [ds.experiments[i] for i in range(len(ds))]
            assert len(exps) == len(y), "experiment 列表与标签长度不一致"
            X_by_split[split_name] = X
            y_by_split[split_name] = y
            exp_by_split[split_name] = exps
            np.savez_compressed(npz, X=X, y=y,
                                experiments=np.array(exps, dtype=object))
            print(f"      -> {npz.name}  X={X.shape}  特征 std={X.std():.4f}")

        # 训练集固定为 pool
        if "pool" not in X_by_split:
            print(f"[{norm}] 缺少 pool split，无法训练，跳过")
            continue
        Xtr = l2_normalize(X_by_split["pool"])
        ytr = y_by_split["pool"]
        if args.early_stop:
            assert args.val_split in X_by_split, "早停需要 val split 的特征"
            Xval = l2_normalize(X_by_split[args.val_split])
            yval = y_by_split[args.val_split]
            print(f"  早停验证集 = {args.val_split}（{len(yval)} 样本，"
                  f"experiment={len(set(exp_by_split[args.val_split]))}）")
        else:
            Xval = yval = None

        for wd in wd_list:
            for do in do_list:
                for cfg_name, proj_dims in args.proj_configs:
                    tag = f"{cfg_name}|wd={wd:g}|do={do:g}"
                    print(f"\n[{norm}] {tag}  X={Xtr.shape} C={num_classes} "
                          f"opt={args.optimizer} epochs={args.epochs} lr={args.lr}")
                    model, info = train_probe(
                        Xtr, ytr, num_classes, device, args.epochs, args.lr,
                        wd, args.cls_batch_size, args.seed,
                        proj_dims=proj_dims, act=args.proj_act,
                        proj_normalize=args.proj_normalize,
                        verbose=args.verbose_train,
                        optimizer=args.optimizer, dropout=do,
                        Xval=Xval, yval=yval,
                        eval_every=args.eval_every, patience=args.patience)
                    ps = embed_stats(model, Xtr, ytr, device)
                    m_train = compute_metrics(
                        ytr, predict(model, Xtr, device),
                        exp_by_split["pool"], num_classes)

                    for split_name in args.splits:
                        if split_name == "pool":
                            continue  # 训练集不参与比较
                        Xe = l2_normalize(X_by_split[split_name])
                        ye = y_by_split[split_name]
                        pred = predict(model, Xe, device)
                        m = compute_metrics(ye, pred, exp_by_split[split_name],
                                            num_classes)
                        rows.append({"norm": norm, "proj": cfg_name,
                                     "wd": wd, "dropout": do,
                                     "best_epoch": info["best_epoch"],
                                     "best_val_acc": info["best_val_acc"],
                                     "split": split_name, "n_samples": len(ye),
                                     "train_acc": m_train["acc"], **ps, **m})
                        print(f"  [{cfg_name:12s} wd={wd:<6g} do={do:<4g} | "
                              f"{split_name:8s}] acc={m['acc']:.4f} "
                              f"bal={m['balanced_acc']:.4f} "
                              f"f1m={m['f1_macro']:.4f} zero={m['n_zero_recall']}")
                    print(f"      训练集 acc={m_train['acc']:.4f}  "
                          f"gap={m_train['acc'] - m['acc']:.4f}")

    # ---- 汇总 ---- #
    if not rows:
        print("\n没有产生任何结果")
        return 1

    df = pd.DataFrame(rows)
    csv_path = out_dir / "probe_matrix.csv"
    df.to_csv(csv_path, index=False)

    cols = ["norm", "proj", "split", "n_samples", "train_acc", "acc",
            "balanced_acc", "f1_macro", "acc_avg_exp", "acc_worst_exp",
            "n_zero_recall", "proj_dim", "proj_aniso", "proj_cos_mean",
            "proj_knn1"]
    cols = [c for c in cols if c in df.columns]
    md = ["# 01 · Probing 结果", "",
          "| " + " | ".join(cols) + " |",
          "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        md.append("| " + " | ".join(cells) + " |")
    md_path = out_dir / "probe_matrix.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print(df[cols].to_string(index=False))
    print("=" * 78)
    print(f"-> {_rel(csv_path)}")
    print(f"-> {_rel(md_path)}")
    print(f"总耗时 {(time.time() - t_start) / 60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT / "JODA" / "src"))
    raise SystemExit(main())
