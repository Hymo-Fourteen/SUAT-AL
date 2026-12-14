"""DINOv3 (ViT) backbone 的 JODA 适配。

为什么单独一个文件
------------------
`torchResnet.py` 里的模型全部是卷积网络（`forward` 返回 4 个 4D 特征图）。
DINOv3 是纯 Transformer，没有 stage 式空间金字塔，尾部也没有 `AdaptiveAvgPool2d`，
因此**无法复用** `ResNetCls`。这里提供结构等价、接口一致的包装。

JODA 的模型契约（必须严格遵守）
-------------------------------
    forward(x) -> (logits, features, [out1, out2, out3, out4])

* `logits`   : (N, C)，`use_softmax=True` 时为概率
* `features` : (N, D)，池化后的嵌入，供 `get_embedding_dim()` / BADGE 等使用
* 4 个中间层 : 原版 JODA 的 SISOMe/NAC 会用 hook 抓 Conv/Linear，
               这里显式提供 4 个 (N, D, h, w) 的伪特征图以保持形状契约。
               **JODA-lite 不使用这 4 个输出**；若要跑原版 NAC，需确认
               `get_layer_output_nac` 的 `layer_selection` 能命中这些层名
               （目前不能——它硬编码了 ResNet 的 5 个名字，见该函数第 820 行）。

关于输入尺寸
------------
DINOv3 的 patch size 是 **16**（DINOv2 是 14）。RxRx1 原图 256x256 = 16x16 个 patch，
**正好整除**，无需 resize 到 14 的倍数，这是相对 DINOv2 的一个实际便利。

关于权重缓存
------------
默认落在数据盘 `/data/yuxuan/models/hf_cache`（可用环境变量 `DINOV3_CACHE` 覆盖）。
timm 通过 huggingface_hub 下载 `.safetensors`，首次调用 `pretrained=True` 时联网。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# 权重要落在数据盘，不能落到 home（home 分区小）
_DEFAULT_CACHE = Path("/data/yuxuan/models/hf_cache")


def _ensure_cache() -> None:
    """把 huggingface_hub 的缓存目录指向数据盘（不改用户已显式设置的值）。"""
    if os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return
    if _DEFAULT_CACHE.parent.exists():
        _DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(_DEFAULT_CACHE)


# 变体名 -> timm 模型名。新增尺寸只改这里。
DINOV3_VARIANTS = {
    "DinoV3S": "vit_small_patch16_dinov3.lvd1689m",
    "DinoV3B": "vit_base_patch16_dinov3.lvd1689m",
    "DinoV3L": "vit_large_patch16_dinov3.lvd1689m",
}


class DinoV3Cls(nn.Module):
    """timm DINOv3 backbone + 单层线性分类头。

    Parameters
    ----------
    variant : str
        `DINOV3_VARIANTS` 的键（DinoV3S/B/L）。
    num_classes : int
        分类头输出维度。OSDAL 里它会随类提升逐轮增长。
    freeze_backbone : bool
        冻结 ViT 权重，只训练线性头。**阶段一 baseline 应设为 True**：
        JODA 的 AL 是每轮从零重训 200 epoch，ViT-B 全量微调在该预算下不可行。
        冻结后梯度仍可回传到输入与中间激活（原版 NAC 的 `kl_grad` 依赖这一点），
        只是不更新 ViT 参数。
    """

    def __init__(
        self,
        variant: str = "DinoV3B",
        num_classes: int = 10,
        use_softmax: bool = False,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        progress: bool = False,
    ) -> None:
        super().__init__()
        if variant not in DINOV3_VARIANTS:
            raise ValueError(
                f"未知 DINOv3 变体 {variant!r}，可选: {sorted(DINOV3_VARIANTS)}")

        _ensure_cache()
        try:
            import timm  # 延迟导入：timm 不可用时不影响 JODA 其它模型
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "使用 DINOv3 需要 timm>=1.0.31：pip install -U 'timm>=1.0.31'"
            ) from exc

        self.variant = variant
        self.timm_name = DINOV3_VARIANTS[variant]
        # num_classes=0 -> timm 返回池化后的特征向量 (N, D)
        self.backbone = timm.create_model(
            self.timm_name, pretrained=pretrained, num_classes=0,
            dynamic_img_size=True,
        )
        self.embDim = int(self.backbone.num_features)
        self.head = nn.Linear(self.embDim, num_classes)
        self.use_softmax = use_softmax
        self.freeze_backbone = bool(freeze_backbone)
        self.mc_dropout_active = False

        # DINOv3 的 token 序列 = [CLS] + register tokens + patch tokens
        self.n_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
        self.patch_size = 16
        self._variant_dim = self.embDim

        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    # ------------------------------------------------------------------ #
    # JODA 模型契约
    # ------------------------------------------------------------------ #
    def get_embedding_dim(self) -> int:
        return self.embDim

    def get_do_status(self) -> bool:
        return self.mc_dropout_active or self.training

    def set_dropout_status(self, status: bool) -> None:
        self.mc_dropout_active = status

    def get_loss_learning_features(self, size) -> List[Tuple[int, int]]:
        """ViT 是单一尺度：4 个位置返回同一个 patch 网格尺寸。"""
        h = max(1, int(size[0]) // self.patch_size)
        w = max(1, int(size[1]) // self.patch_size)
        return [(h, w)] * 4

    def train(self, mode: bool = True):
        """冻结 backbone 时强制其保持 eval。

        原因：ViT 的 DropPath / Dropout 在 train 模式下会随机置零，
        特征空间随之抖动，而支持域/energy 判据需要**确定性**的特征。
        线性头仍然正常跟随 train/eval。
        """
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _tokens_to_map(self, tokens: torch.Tensor) -> Optional[torch.Tensor]:
        """(N, T, D) -> (N, D, h, w)；T-len 不是完全平方数时返回 None。"""
        patch_tokens = tokens[:, self.n_prefix_tokens:, :]
        hw = patch_tokens.shape[1]
        side = int(round(hw ** 0.5))
        if side * side != hw:
            return None
        n, _, d = patch_tokens.shape
        return patch_tokens.transpose(1, 2).reshape(n, d, side, side)

    def forward(self, x: torch.Tensor):
        """返回 (logits, features, [out1..out4])，与 ResNet 家族同构。"""
        captured: List[torch.Tensor] = []
        hooks = []
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is not None and len(blocks) >= 4:
            # 取约 1/4、2/4、3/4、4/4 处的 block；只为满足形状契约，
            # JODA-lite 不消费这些中间层。
            n = len(blocks)
            for frac in (0.25, 0.5, 0.75, 1.0):
                idx = min(n - 1, max(0, int(round(n * frac)) - 1))
                hooks.append(
                    blocks[idx].register_forward_hook(
                        lambda _m, _i, out, _c=captured: _c.append(out))
                )
        try:
            feats = self.backbone(x)
        finally:
            for h in hooks:
                h.remove()

        logits = self.head(feats)
        if self.use_softmax:
            logits = F.softmax(logits, dim=-1)

        maps: List[torch.Tensor] = []
        for tok in captured[:4]:
            m = self._tokens_to_map(tok)
            if m is None:  # 非方形输入：退回用池化特征做 1x1 图
                m = feats.detach().view(feats.shape[0], -1, 1, 1)
            maps.append(m)
        while len(maps) < 4:  # 极端情况下补足 4 个
            maps.append(feats.detach().view(feats.shape[0], -1, 1, 1))

        return logits, feats, maps


# ---------------------------------------------------------------------- #
# 工厂函数（命名与 ResNet18FL / ResNet50FL 对齐，供 classification_model_factory 调用）
# ---------------------------------------------------------------------- #
def _dinov3(
    variant: str,
    num_classes: int,
    use_softmax: bool,
    pretrained: bool,
    progress: bool,
    freeze_backbone: bool,
) -> DinoV3Cls:
    return DinoV3Cls(
        variant=variant, num_classes=num_classes, use_softmax=use_softmax,
        pretrained=pretrained, freeze_backbone=freeze_backbone, progress=progress,
    )


def DinoV3S(num_classes=10, use_softmax=False, pretrained=True, progress=True,
            freeze_backbone=False):
    """ViT-S/16 (~21M)。"""
    return _dinov3("DinoV3S", num_classes, use_softmax, pretrained, progress,
                   freeze_backbone)


def DinoV3B(num_classes=10, use_softmax=False, pretrained=True, progress=True,
            freeze_backbone=False):
    """ViT-B/16 (~86M)。阶段一的默认 backbone。"""
    return _dinov3("DinoV3B", num_classes, use_softmax, pretrained, progress,
                   freeze_backbone)


def DinoV3L(num_classes=10, use_softmax=False, pretrained=True, progress=True,
            freeze_backbone=False):
    """ViT-L/16 (~300M)。"""
    return _dinov3("DinoV3L", num_classes, use_softmax, pretrained, progress,
                   freeze_backbone)
