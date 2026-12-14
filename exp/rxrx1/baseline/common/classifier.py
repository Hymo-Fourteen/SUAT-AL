"""01/02/03 共用的分类器定义（backbone 之后的全部可训练部分）。

为什么要抽出到 `baseline/common/`
----------------------------------
JodaLite 与 Random 两臂必须在**完全相同的分类器与训练流程**下比较，
否则"两臂差异"会混入"训练方式不同"这个混杂因素。把分类器固定在这里，
两臂都从本模块构造，就能从代码层面保证一致。

结构（对应 `01_probing/design/protocol.md` v0.2 §7.2）
------------------------------------------------------
    z(768, frozen DINOv3) → 投影头 768→512→256 (GELU, dropout) → 分类头 256→C

投影头与分类头**都参与训练**；backbone 冻结。
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    """可训练 MLP 投影头：``d_in → dims[0] → dims[1] → …``，每层后接激活与 dropout。"""

    def __init__(self, d_in: int, dims: Sequence[int], act: str = "gelu",
                 normalize: bool = False, dropout: float = 0.0):
        super().__init__()
        if not dims:
            raise ValueError("ProjectionHead 需要非空的 dims")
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
    """投影头（可省略）+ 线性分类头。

    ``proj_dims`` 为空时不建投影，此时 dropout（若 >0）直接作用在输入特征上。
    """

    def __init__(self, d_in: int, proj_dims: Sequence[int] | None,
                 num_classes: int, act: str = "gelu",
                 proj_normalize: bool = False, dropout: float = 0.0):
        super().__init__()
        # 结构参数留在实例上，供 checkpoint 原样回放（见 common/checkpoint.py）
        self.d_in = int(d_in)
        self.act = str(act)
        self.proj_normalize = bool(proj_normalize)
        self.dropout = float(dropout)

        proj_dims = list(proj_dims or [])
        if proj_dims:
            self.proj: nn.Module = ProjectionHead(
                d_in, proj_dims, act, proj_normalize, dropout)
            d_out = self.proj.out_dim            # type: ignore[attr-defined]
        elif dropout > 0:
            self.proj = nn.Dropout(dropout)
            d_out = int(d_in)
        else:
            self.proj = nn.Identity()
            d_out = int(d_in)
        self.cls = nn.Linear(d_out, num_classes)
        self.proj_dims = proj_dims

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """投影后的特征 z'（支持域建在其上）。"""
        return self.proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cls(self.proj(x))


# 01 探针定下的默认配置（见 baseline/INDEX.md）
DEFAULT_PROJ_DIMS = (512, 256)
DEFAULT_DROPOUT = 0.6


def build_default_probe(d_in: int, num_classes: int,
                        dropout: float = DEFAULT_DROPOUT) -> ProbeModel:
    """按 01 探针的最优配置构造分类器（02/03 的默认）。"""
    return ProbeModel(d_in, DEFAULT_PROJ_DIMS, num_classes,
                      act="gelu", proj_normalize=False, dropout=dropout)
