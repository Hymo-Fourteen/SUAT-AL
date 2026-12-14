#!/usr/bin/env python
"""模型自检：确认某个 JODA 分类模型能被 RxRx1 实验一的全链路正确驱动。

为什么需要它
------------
换成新 backbone（如 ResNet18FL -> ResNet50FL）时，有五个**静默失败**的风险点，
它们大多不会直接抛错，而是给出错误的特征/指标：

1. 分类头结构：`get_layer_output_nac` 与 SISOMe 依赖哪些层能被 hook 到；
2. `embDim`：BADGE 用它预分配缓冲区，维度不符会**静默错位**；
3. `feature_sizes`：`lloss` 的 `GenericLossNet` 按模型名取键，缺键即 KeyError；
4. `layer_selection`：写死的 `Sequential-1/2/3` + `AdaptiveAvgPool2d-1`，
   一层都没命中就会让 SA 特征为空（`torch.cat([])` 崩）；
5. `sigmoids`：必须覆盖所有被保留的 4D 层，否则 `sig_alpha[layer]` KeyError；
   另外 `dataset` 不是 cifar10/100/imagenet 时若 `sigmoids` 为空会 UnboundLocalError。

用法::

    PYTHONPATH=JODA/src python exp/rxrx1/exp1_osal/scripts/check_model.py --model Resnet50FL
    PYTHONPATH=JODA/src python exp/rxrx1/exp1_osal/scripts/check_model.py --model Resnet18FL
    PYTHONPATH=JODA/src python exp/rxrx1/exp1_osal/scripts/check_model.py --model Resnet50FL --device cuda

退出码非 0 表示有断言失败。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from joda_al.models.classification.model_utils import classification_model_factory  # noqa: E402
from joda_al.Selection_Methods.Coverage_Based_Methods.Joda_logic import (  # noqa: E402
    get_layer_output_nac,
    get_model_layers,
)

# 必须与 Joda_logic.get_layer_output_nac 中硬编码的 layer_selection 保持一致
# （见 notes.md §2.23 第 4 条）。
LAYER_SELECTION = [
    "AdaptiveAvgPool2d-1",
    "Sequential-3",
    "Sequential-2",
    "Sequential-1",
    "Linear-1",
]
# 与 run.py 写进配置的 sigmoids 一致。
SIGMOIDS = {
    "AdaptiveAvgPool2d-1": 50,
    "Sequential-3": 10,
    "Sequential-2": 1,
    "Sequential-1": 0.005,
}
NUM_CLASSES = 6
IMAGE_SIZE = 256

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(f"  [{'ok' if cond else 'FAIL'}]   {msg}")
    if not cond:
        failures.append(msg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Resnet50FL")
    ap.add_argument("--pretrained", action="store_true", help="加载 ImageNet 权重（默认不加载，只看结构）")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    dataset_config = {"num_classes": args.num_classes}
    training_config = {
        "model": args.model,
        "pretrained": bool(args.pretrained),
        "loss_func": "OutlierExposure",
        "model_configuration": {"do_ratio": 0.0},
    }
    print(f"模型={args.model}  pretrained={args.pretrained}  device={device}  C={args.num_classes}")

    print("\n[1] 构建与基础信息")
    model = classification_model_factory(dataset_config, "Joda", training_config, device)
    is_vit = args.model.startswith("DinoV3")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params / 1e6:.1f} M")
    print(f"  顶层子模块: {[n for n, _ in model.named_children()]}")
    head = list(model.children())[-1]
    head_params = sum(p.numel() for p in head.parameters())
    print(f"  头部: {type(head).__name__}  参数量 {head_params / 1e3:.1f} K")
    check(head_params / 1e3 < 2100, f"头部为轻量单层线性头（{head_params / 1e3:.1f}K 参数，MLP 会远超此值）")
    check(model.get_embedding_dim() > 0, f"get_embedding_dim() = {model.get_embedding_dim()}")
    if is_vit:
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  可训练参数: {n_trainable / 1e3:.1f} K（冻结 backbone 时应≈头部）")
        check(n_trainable == head_params,
              f"冻结生效：可训练参数 {n_trainable} 应等于头部参数 {head_params}")
        check(model.train().backbone.training is False,
              "train() 后 backbone 仍为 eval（避免 DropPath 造成特征抖动）")

    print("\n[2] 前向（{0}x{0}）".format(IMAGE_SIZE))
    model.eval()
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.no_grad():
        out = model(x)
    check(isinstance(out, tuple) and len(out) == 3, f"forward 返回 3 元组（JODA 的 use='AL' 约定），实际 {type(out)}")
    logits, feat, feats = out
    print(f"  logits {tuple(logits.shape)}   pooled feature {tuple(feat.shape)}   stage 特征数 {len(feats)}")
    check(tuple(logits.shape) == (2, args.num_classes), "logits 形状 = (B, C)")
    check(feat.shape[1] == model.get_embedding_dim(),
          f"pooled 特征维度 {feat.shape[1]} == embDim {model.get_embedding_dim()}（BADGE 依赖）")
    spatial = [tuple(f.shape[2:]) for f in feats]
    channels = [int(f.shape[1]) for f in feats]
    print(f"  stage 通道: {channels}")
    if is_vit:
        patch = 16
        check(IMAGE_SIZE % patch == 0,
              f"输入边长 {IMAGE_SIZE} 能被 patch({patch}) 整除（否则 pos_embed 会插值，几何变形）")
        side = IMAGE_SIZE // patch
        check(spatial == [(side, side)] * 4,
              f"ViT 单尺度：4 个输出均为 {side}x{side}，实际 {spatial}")
    else:
        check(spatial == [(64, 64), (32, 32), (16, 16), (8, 8)],
              f"4 个 stage 空间尺寸 = {spatial}（应为 64/32/16/8，与 feature_sizes 一致）")

    print("\n[3] SA 特征提取（get_layer_output_nac + 硬编码 layer_selection）")
    nac_keys = list(get_model_layers(model, mode="nac").keys())
    shown = nac_keys if len(nac_keys) <= 8 else nac_keys[:8] + [f"...共 {len(nac_keys)} 个"]
    print(f"  nac 可选层: {shown}")
    if is_vit:
        # DINOv3 上 NAC 必然不可用。注意它的失效方式很隐蔽：
        #   get_layer_output_nac **不会抛错**——硬编码名单里的 "Linear-1" 恰好
        #   命中了 ViT 第一个 block 的 qkv 层（ViT 有 4*12+1=49 个 nn.Linear），
        #   于是函数返回一个只含 Linear 系的字典；而消费端
        #   `if "Linear" in layer_name and use_nac: continue` 会把它们全部跳过
        #   -> SA_batch 为空 -> torch.cat([]) 崩。
        # 所以这里断言的是「可用非 Linear 层数为 0」这个**根因**，而不是抛错。
        print("  ViT 结构：预期 NAC 不可用（JodaLite 跳过该步）")
        try:
            layer_out, _ = get_layer_output_nac(
                model, x[:1], dataset="rxrx1-ta", sigmoids=SIGMOIDS)
            kept = [k for k in layer_out if "Linear" not in k]
            check(len(kept) == 0,
                  f"无可用的非 Linear 层（实际 {kept}）—— SA 必为空，坐实 JodaLite 的必要性")
            if "Linear-1" in layer_out:
                print("  注意：返回的 'Linear-1' 是首个 block 的 qkv，不是分类头"
                      "（层名语义在 ViT 上完全错位）")
        except Exception as exc:  # noqa: BLE001
            check(True, f"NAC 直接抛错（{type(exc).__name__}: {str(exc)[:60]}）—— JodaLite 必要")
        print("  根因：硬编码 ResNet 层名 + 只处理 4D 张量 + sig_alpha 只认 cifar10/100/imagenet")
    else:
        model.eval()
        # 不加 no_grad：kl_grad 需要梯度
        layer_out, _ = get_layer_output_nac(
            model, x[:1], dataset="rxrx1-ta", sigmoids=SIGMOIDS
        )
        # 注意：get_layer_output_nac 内部已对 4D 层做了 output.mean((2,3))，
        # 所以返回的都是 2D (B, C)；这里只需按名字排除 Linear 层即可
        # （与 build_database 里 `if "Linear" in layer_name and use_nac: continue` 一致）。
        kept = [k for k in layer_out if "Linear" not in k]
        sa_channels = sum(int(layer_out[k].shape[1]) for k in kept)
        print(f"  命中的非 Linear 层: {kept}  ->  SA 通道数 {sa_channels}"
              f"（形状 {[tuple(layer_out[k].shape) for k in kept]}）")
        check(len(kept) > 0, "layer_selection 至少命中一个非 Linear 层（否则 SA 特征为空 -> torch.cat([]) 崩）")
        missing = [k for k in kept if k not in SIGMOIDS]
        check(not missing, f"sigmoids 覆盖所有保留的非 Linear 层（缺: {missing}）")
        check(set(kept) <= set(LAYER_SELECTION), "命中的层都在 Joda_logic 硬编码的 layer_selection 里")

    print("\n[4] feature_sizes（lloss 的 GenericLossNet 用）")
    from exp.rxrx1.common.rxrx1_dataset import feature_sizes

    fs = feature_sizes(IMAGE_SIZE)
    check(args.model in fs, f"feature_sizes 含键 {args.model!r}")
    if args.model in fs:
        check(len(fs[args.model]) == 4, f"feature_sizes[{args.model}] = {fs[args.model]}（4 个 stage）")

    print("\n" + "=" * 62)
    if failures:
        print(f"失败 {len(failures)} 项")
        return 1
    print(f"{args.model} 自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
