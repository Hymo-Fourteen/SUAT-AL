"""从 ModelScope（国内可达镜像）获取 ImageNet 预训练 ResNet18 权重，
转换为 torchvision 格式并放到 JODA 期望的离线目录。

背景：
  JODA 的 `torchResnet._resnet` 使用
      load_state_dict_from_url(url, model_dir="../Model_Weights")
  注意 model_dir 是**相对路径**，因此只要把文件放到
      <cwd>/../Model_Weights/resnet18-f37072fd.pth
  即可完全离线加载（torch.hub 会先查本地文件，命中则不发起网络请求）。

本机网络：download.pytorch.org 不可达；清华 PyPI 镜像与 ModelScope 可达。

用法:
    conda run -n joda python scripts/fetch_resnet18_weights.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path("/workspace/user/yuxuan/my_project/SUAT-AL")
TARGET_DIR = ROOT / "Model_Weights"                      # 对应 JODA 的 "../Model_Weights"
TARGET = TARGET_DIR / "resnet18-f37072fd.pth"

# ModelScope 上 timm 的 ResNet18 ImageNet 权重（A1 recipe）
MS_REPO = "timm/resnet18.a1_in1k"
MS_FILE = "model.safetensors"
MS_URL = (f"https://www.modelscope.cn/api/v1/models/{MS_REPO}/repo"
          f"?Revision=master&FilePath={MS_FILE}")

CACHE = Path("/tmp/resnet18_a1.safetensors")


def download():
    if CACHE.exists() and CACHE.stat().st_size > 40_000_000:
        print(f"[SKIP] 已下载: {CACHE} ({CACHE.stat().st_size/1e6:.1f} MB)")
        return
    import urllib.request
    print(f"[INFO] 下载 {MS_URL}")
    urllib.request.urlretrieve(MS_URL, CACHE)
    print(f"[OK] {CACHE} ({CACHE.stat().st_size/1e6:.1f} MB)")


def main():
    download()

    from safetensors.torch import load_file
    sd = load_file(str(CACHE))
    print(f"[INFO] safetensors 键数: {len(sd)}")
    for k in list(sd)[:5]:
        print(f"    {k}: {tuple(sd[k].shape)}")

    # 与 torchvision resnet18 的键集合对比
    from torchvision.models import resnet18 as tv_resnet18
    ref = tv_resnet18(weights=None, num_classes=1000)
    ref_keys = set(ref.state_dict().keys())
    got_keys = set(sd.keys())

    missing = sorted(ref_keys - got_keys)
    extra = sorted(got_keys - ref_keys)
    print(f"[INFO] torchvision 参考键数: {len(ref_keys)}")
    print(f"[INFO] missing ({len(missing)}): {missing[:10]}")
    print(f"[INFO] extra   ({len(extra)}): {extra[:10]}")

    if missing or extra:
        print("[WARN] 键不完全一致，尝试容错加载 (strict=False)")

    # 用 torchvision 结构做一次真实加载校验
    m = tv_resnet18(weights=None, num_classes=1000)
    res = m.load_state_dict(sd, strict=False)
    print(f"[INFO] 加载结果: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")

    # 只保留 torchvision 期望的键，并按 torchvision 原始 checkpoint 的格式保存
    clean = {k: v for k, v in sd.items() if k in ref_keys}
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(clean, TARGET)
    print(f"[OK] 写出 {TARGET} ({TARGET.stat().st_size/1e6:.1f} MB), 键数 {len(clean)}")

    # ---- 端到端验证：JODA 的 Resnet18T 能否离线加载 ----
    print("\n=== 验证 JODA Resnet18T 离线加载 ===")
    sys.path.insert(0, str(ROOT / "JODA" / "src"))
    import os
    os.chdir(ROOT / "JODA")          # 使 "../Model_Weights" 解析到 ROOT/Model_Weights
    from joda_al.models import torchResnet
    try:
        model = torchResnet.ResNet18(num_classes=1139, pretrained=True, progress=False)
        n = sum(p.numel() for p in model.parameters())
        print(f"[OK] ResNet18T(pretrained=True) 离线加载成功, 参数量 {n/1e6:.2f}M")
        print(f"     结构: {type(model).__name__}(resnet={type(model.resnet).__name__}, "
              f"head={type(model.clsmodel).__name__})")
        # 注意 ResNet18T 返回 ResNetCls 复合体，backbone 在 .resnet 下
        conv1_w = model.resnet.conv1.weight.detach()
        fc_w = model.resnet.fc.weight.detach()
        print(f"     resnet.conv1.weight: mean={conv1_w.mean():.6f} std={conv1_w.std():.6f}")
        print(f"     resnet.fc.weight   : shape={tuple(fc_w.shape)} (ImageNet 1000 类)")
        print(f"     clsmodel.linear3   : shape={tuple(model.clsmodel.linear3.weight.shape)} (-> 1139 类)")
        # 与**下载的预训练权重**比对（ref 是随机初始化模型，不能作为参照）
        same_c = torch.allclose(conv1_w, sd["conv1.weight"].float(), atol=1e-6)
        same_f = torch.allclose(fc_w, sd["fc.weight"].float(), atol=1e-6)
        print(f"     与下载的 ImageNet 权重逐元素一致: conv1={same_c}, fc={same_f}")
        if not (same_c and same_f):
            raise RuntimeError("预训练权重未正确加载!")
        # 反向确认：pretrained=False 时应为随机初始化
        m2 = torchResnet.ResNet18(num_classes=1139, pretrained=False, progress=False)
        diff = not torch.allclose(m2.resnet.conv1.weight.detach(), sd["conv1.weight"].float(), atol=1e-6)
        print(f"     pretrained=False 与之不同(应为 True): {diff}")
        if not diff:
            raise RuntimeError("pretrained=False 竟与预训练权重相同, 逻辑异常")

        # 真实前向 + 256x256 输入
        model.eval()
        x = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            logits, feats, _ = model(x)
        print(f"     前向: 输入 {tuple(x.shape)} -> logits {tuple(logits.shape)}, "
              f"features {tuple(feats.shape)}")
        assert logits.shape == (2, 1139), logits.shape
        print("[OK] 前向形状正确")
    except Exception as e:
        print(f"[FAIL] JODA 加载失败: {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
