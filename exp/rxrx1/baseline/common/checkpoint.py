"""可训练权重的落盘 / 读取（schema 见 `format_version = 1`）。

存 ckpt 是为了什么
------------------
**不是**主要为了"复用省时间"——CPU probe 重训一次只要 5 分钟，且 seed 与数据
全固定时重训得到**逐位相同**的权重。真正值得存的是：

* **可审计**：报告里的每个数字都能 load 出权重重算一遍；
* **防静默错配**：``architecture`` 与 ``postprocess`` 与 ``state_dict`` 锁在同一个
  文件里，杜绝"用 ``center_l2`` 训的模型配 ``l2`` 特征推理"这类难查的 bug；
* **事后诊断**：不重训即可算 energy 打分、混淆矩阵、``embed_stats``；
* **交付物**：合作者拿到即可用。

schema（``format_version = 1``）
-------------------------------
::

    {
      "format_version": 1,
      "created_at": "2026-12-13T09:41:02+00:00",
      "model": {"state_dict": {...},
                "architecture": {"d_in": 768, "proj_dims": (512, 256),
                                  "num_classes": 1139, "activation": "gelu",
                                  "proj_normalize": False, "dropout": 0.6}},
      "postprocess": {"kind": "center_l2", "mu": ndarray(768,),
                      "fit_from": "train_site1", "n_fit": 40612},
      "training": {"optimizer": "adamw", "lr": 0.01, "weight_decay": 0.05,
                   "batch_size": 1024, "epochs": 200, "seed": 0,
                   "eval_every": 5, "patience": 4},
      "metrics": {"best_val_acc": 0.123, "best_epoch": 40, "train_acc": 0.456},
      "provenance": {"norm": "imagenet", "train_split": "train_site1",
                     "n_train": 40612}
    }

⚠️ **输出列 ≠ 全类空间的场景（02 / 03 只训子集）**
``compute_metrics`` 需要 ``out_to_full`` 把模型的输出列映射回 0..1138。
本版本 schema 没有这个字段，因此当 ``num_classes != 1139`` 时
:func:`save_probe_checkpoint` **直接报错**，而不是产出无法复现评估的 ckpt。
届时要么给 ``provenance`` 补 ``label_space``，要么把 ``format_version`` 升到 2。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from .classifier import ProbeModel

CKPT_FORMAT_VERSION = 1
N_CLASSES = 1139


# --------------------------------------------------------------------- 构造 --

def architecture_from_model(model: ProbeModel) -> Dict[str, Any]:
    """把 ``ProbeModel`` 的结构参数抽成可序列化的 dict。"""
    return {
        "d_in": int(model.d_in),
        "proj_dims": tuple(int(d) for d in model.proj_dims) if model.proj_dims
        else None,
        "num_classes": int(model.cls.out_features),
        "activation": str(model.act),
        "proj_normalize": bool(model.proj_normalize),
        "dropout": float(model.dropout),
    }


def build_probe_model(architecture: Dict[str, Any]) -> ProbeModel:
    """按 ckpt 里的 ``architecture`` 重建（未加载权重）。"""
    return ProbeModel(
        d_in=int(architecture["d_in"]),
        proj_dims=architecture["proj_dims"],
        num_classes=int(architecture["num_classes"]),
        act=str(architecture["activation"]),
        proj_normalize=bool(architecture["proj_normalize"]),
        dropout=float(architecture["dropout"]),
    )


# --------------------------------------------------------------------- 存取 --

def save_probe_checkpoint(
    model: ProbeModel,
    path: str | Path,
    *,
    postprocess: Dict[str, Any] | None = None,
    training: Dict[str, Any] | None = None,
    metrics: Dict[str, Any] | None = None,
    provenance: Dict[str, Any] | None = None,
) -> Path:
    """落盘一个 ``format_version=1`` 的 ckpt；返回实际写入路径。"""
    path = Path(path)
    arch = architecture_from_model(model)

    if arch["num_classes"] != N_CLASSES and "label_space" not in (provenance or {}):
        raise ValueError(
            f"num_classes={arch['num_classes']} != {N_CLASSES}，"
            "但 provenance 里没有 'label_space'（输出列 → 全类标签的映射）。\n"
            "缺了它，load 出来的模型无法复现 compute_metrics 的评估。\n"
            "要么补 provenance['label_space']，要么把 CKPT_FORMAT_VERSION 升到 2。")

    bundle: Dict[str, Any] = {
        "format_version": CKPT_FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "state_dict": {k: v.detach().cpu() for k, v in
                           model.state_dict().items()},
            "architecture": arch,
        },
        "postprocess": dict(postprocess or {}),
        "training": dict(training or {}),
        "metrics": dict(metrics or {}),
        "provenance": dict(provenance or {}),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, path)
    return path


def load_probe_checkpoint(
    path: str | Path, device="cpu"
) -> Tuple[ProbeModel, Dict[str, Any]]:
    """读 ckpt，返回 ``(model, bundle)``。``bundle['postprocess']`` 必须与
    评估时使用的后处理**一致**——这是本 schema 存在的核心目的。"""
    path = Path(path)
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    ver = bundle.get("format_version")
    if ver != CKPT_FORMAT_VERSION:
        raise ValueError(
            f"{path} 的 format_version={ver}，本代码只支持 "
            f"{CKPT_FORMAT_VERSION}")

    model = build_probe_model(bundle["model"]["architecture"])
    model.load_state_dict(bundle["model"]["state_dict"])
    model.to(device).eval()
    return model, bundle
