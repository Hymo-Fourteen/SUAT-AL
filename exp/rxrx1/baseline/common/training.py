"""01/02/03 共用的训练循环与评估工具。

关键设计（均由 01 探针的实测结论驱动，见 `baseline/INDEX.md`）
--------------------------------------------------------------
1. **默认 AdamW**：经典 Adam 的 L2 在 `lr=1e-2` + L2 归一化特征下会按 η 的
   绝对量削减权重，0.036 量级的权重 4 步即归零。AdamW 解耦后 `-ηλw` 是比例衰减，
   安全。
2. **早停 + 回滚**：用独立的 val split 选最优 epoch，并把权重回滚到那一刻。
   01 探针里 gap 从 93 点降到 22 点，主要靠这个。
3. **L2 归一化输入特征**：稳定训练，但注意它使得 `weight_decay` 的相对强度被放大
   （见第 1 条）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import save_probe_checkpoint
from .classifier import ProbeModel
from .metrics import l2_normalize


def predict_logits(model: nn.Module, X: np.ndarray, device,
                   batch_size: int = 4096) -> np.ndarray:
    """返回原始 logits（新指标模块 `metrics.compute_metrics` 的输入）。"""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device,
            batch_size: int = 4096) -> np.ndarray:
    """返回预测类别（argmax over logits）。"""
    return predict_logits(model, X, device, batch_size).argmax(1)


@torch.no_grad()
def embed_stats(model: ProbeModel, X: np.ndarray, y: np.ndarray, device,
                batch_size: int = 4096, n_q: int = 1500) -> Dict[str, float]:
    """投影后特征 z' 的几何统计：各向异性、两两余弦、kNN top-1 同类命中率。"""
    Z = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
        Z.append(model.embed(xb).float().cpu().numpy())
    Z = np.concatenate(Z)
    Zn = l2_normalize(Z)
    aniso = float(np.linalg.norm(Z.mean(0))
                  / max(np.linalg.norm(Z, axis=1).mean(), 1e-9))
    rng = np.random.default_rng(0)
    qi = rng.choice(len(Zn), min(n_q, len(Zn)), replace=False)
    S = Zn[qi] @ Zn.T
    S[np.arange(len(qi)), qi] = -np.inf
    knn = float((y[S.argmax(1)] == y[qi]).mean())
    Ss = Zn[qi] @ Zn[qi].T
    off = ~np.eye(len(qi), dtype=bool)
    return {
        "proj_dim": int(Z.shape[1]),
        "proj_aniso": aniso,
        "proj_cos_mean": float(Ss[off].mean()),
        "proj_knn1": knn,
    }


def train_probe(
    Xtr: np.ndarray, ytr: np.ndarray, num_classes: int, device,
    epochs: int = 200, lr: float = 1e-2, weight_decay: float = 0.05,
    batch_size: int = 1024, seed: int = 0,
    proj_dims: Sequence[int] | None = (512, 256), act: str = "gelu",
    proj_normalize: bool = False, dropout: float = 0.6,
    optimizer: str = "adamw", verbose: bool = False,
    Xval: np.ndarray | None = None, yval: np.ndarray | None = None,
    eval_every: int = 5, patience: int = 4,
    save_path: str | Path | None = None,
    ckpt_meta: Dict | None = None,
) -> Tuple[ProbeModel, Dict[str, float]]:
    """训练分类器；``Xval/yval`` 非空时启用早停并按最优 val 回滚。

    Parameters
    ----------
    save_path : 非空时把 ckpt 写到该路径（schema 见 `common/checkpoint.py`）
    ckpt_meta : 写进 ckpt 的额外字段，目前支持 ``postprocess`` 与 ``provenance``；
                ``training`` / ``metrics`` / ``architecture`` 由本函数自己填

    Returns
    -------
    (model, info) —— info 含 ``best_val_acc`` / ``best_epoch`` / ``train_acc``。
    """
    torch.manual_seed(seed)
    model = ProbeModel(Xtr.shape[1], proj_dims, num_classes, act,
                       proj_normalize, dropout).to(device)
    opt_cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long()),
        batch_size=batch_size, shuffle=True)

    xv = torch.from_numpy(Xval).float().to(device) if Xval is not None else None
    yv = torch.from_numpy(yval).long().to(device) if yval is not None else None
    best_acc, best_state, best_ep, bad = -1.0, None, 0, 0
    last_train_acc = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        total = correct = 0
        loss_sum = 0.0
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
        last_train_acc = correct / max(total, 1)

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
                print(f"      ep {ep:3d} loss={loss_sum/total:.4f} "
                      f"train={last_train_acc:.4f} val={vacc:.4f} "
                      f"best={best_acc:.4f}@{best_ep}", flush=True)
            if bad >= patience:
                break
        elif verbose and (ep == 1 or ep % 20 == 0):
            print(f"      ep {ep:3d} loss={loss_sum/total:.4f} "
                  f"train={last_train_acc:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    info = {"best_val_acc": best_acc, "best_epoch": best_ep,
            "train_acc": last_train_acc}

    if save_path is not None:
        meta = dict(ckpt_meta or {})
        save_probe_checkpoint(
            model, save_path,
            postprocess=meta.get("postprocess"),
            training={"optimizer": optimizer, "lr": lr,
                      "weight_decay": weight_decay,
                      "batch_size": batch_size, "epochs": epochs,
                      "seed": seed, "eval_every": eval_every,
                      "patience": patience},
            metrics=info,
            provenance=meta.get("provenance"),
        )
    return model, info
