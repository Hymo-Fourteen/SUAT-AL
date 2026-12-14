"""在 checkpoint 上离线补算 RxRx1 实验的指标。

为什么需要离线评测
------------------
JODA 每轮只输出一个 `test_acc`/`test_f1`（对应配置里 `data_config.eval_split` 选中的
那一份 split）。而实验一/实验二都需要**同时**看同分布与域偏移两侧：

* 实验二：``acc_ood``（主指标，`ood_test`）+ ``acc_id``（`id_test`）+
  ``gen_gap = acc_id - acc_ood`` + ``worst_celltype``；
* 实验一：另加 selection precision / 发现类数（那些由 JODA 直接写进
  `stats_file.csv`）。

标签映射注意（2026-10-11 修复）
------------------------------
OSDAL（发现类逐轮提升）实验里，模型的输出索引 = 类在 ``ind_classes`` 列表中的
位置（``AlteredDataset.set_map`` 规则：初始 ``[0..I-1]``，其后按每轮提升顺序追加），
**不是**原始标签——直接 ``pred == label`` 会把所有提升类都算错。本模块从
`log.txt` 的 "New classes: [...]" 记录重建逐轮映射（并以 `scenario_log.json`
的类数做交叉验证）；无提升记录时按 standard 场景处理（标签=输出索引）。

本模块不 import `joda_al`（模型构造在需要时惰性导入），因此划分与数据部分的逻辑
可以脱离 JODA 单测。

用法::

    # 单个实验目录
    python exp/rxrx1/common/eval_offline.py \
        --exp exp/rxrx1/exp2_domain_shift/results/exp2_random_main_s0

    # 多 seed 一起（自动聚合 mean±std 并出曲线）
    python exp/rxrx1/common/eval_offline.py \
        --glob 'exp/rxrx1/exp2_domain_shift/results/exp2_random_main_s*' \
        --out exp/rxrx1/exp2_domain_shift/results/_offline
"""

from __future__ import annotations

import argparse
import ast
import glob as globlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp.rxrx1.common.rxrx1_dataset import (  # noqa: E402
    RxRx1ImageListDataset,
    split_records,
)
from exp.rxrx1.common.transforms import EVAL_TRANSFORM  # noqa: E402


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def pick_device(requested: str, need_gb: float = 8.0) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        if requested == "cuda":
            return torch.device("cuda:0")
        try:
            free, _ = torch.cuda.mem_get_info(0)
            if free > need_gb * 1024 ** 3:
                return torch.device("cuda:0")
        except Exception:
            pass
    print("  [INFO] GPU 不可用或显存不足，回落到 CPU")
    return torch.device("cpu")


def build_model(model_name: str, num_classes: int, pretrained: bool = False):
    """按名重建**结构一致**的模型。

    ⚠️ 必须与训练时的 `model` 严格对应，否则 state_dict 键不匹配会静默加载失败：
      Resnet18T  -> ResNetCls(ResNet, ClassificationHead)  键: resnet.*, clsmodel.linear{,2,3}.*
      Resnet18F  -> 同上（但 head 输入 512d 特征）
      Resnet18FL -> ResNetCls(ResNet, LinearHead)          键: resnet.*, clsmodel.linear.*
      Resnet50FL -> 同上，但 backbone 为 Bottleneck[3,4,6,3]（2048d 特征）
      DinoV3S/B/L-> DinoV3Cls(timm ViT + nn.Linear)        键: backbone.*, head.*
    """
    # 惰性导入：本模块在无 JODA 时仍可 import；真正建模型时才把仓库自带的
    # JODA/src 加入 sys.path —— 调用方不需要额外设置 PYTHONPATH=JODA/src。
    joda_src = REPO_ROOT / "JODA" / "src"
    if str(joda_src) not in sys.path:
        sys.path.insert(0, str(joda_src))
    from joda_al.models import torchResnet, dinov3  # noqa: E402

    factory = {
        "Resnet18T": lambda: torchResnet.ResNet18(
            num_classes=num_classes, pretrained=pretrained, progress=False),
        "Resnet18F": lambda: torchResnet.ResNet18F(
            num_classes=num_classes, pretrained=pretrained, progress=False),
        "Resnet18FL": lambda: torchResnet.ResNet18FL(
            num_classes=num_classes, pretrained=pretrained, progress=False),
        "Resnet50FL": lambda: torchResnet.ResNet50FL(
            num_classes=num_classes, pretrained=pretrained, progress=False),
        "Resnet34": lambda: torchResnet.ResNet34(
            num_classes=num_classes, pretrained=pretrained, progress=False),
    }
    # DINOv3：离线评测只重建结构再载入 checkpoint，**不要**触发预训练下载
    # （pretrained=False 避免无网环境下卡在 HF 请求）。
    for _variant in dinov3.DINOV3_VARIANTS:
        factory[_variant] = (
            lambda v=_variant: getattr(dinov3, v)(
                num_classes=num_classes, pretrained=False,
                freeze_backbone=True, progress=False))
    if model_name not in factory:
        raise NotImplementedError(f"离线评测不支持的模型: {model_name}")
    return factory[model_name]()


def _infer_num_classes(sd) -> "int | None":
    """从 state_dict 推断分类头类别数。

    必须这样做：OSDAL 里每轮都有新类被提升为 InD，**头部的输出维度逐轮增长**
    （冒烟实测 6 → 10），离线评测若固定用初始类别数建模型，后面几轮的
    checkpoint 会直接 size mismatch。
    """
    head = [k for k in sd if k.startswith("clsmodel.") and k.endswith(".weight")]
    if not head:
        return None
    if len(head) == 1:  # LinearHead（Resnet18FL）：仅 clsmodel.linear.weight
        return int(sd[head[0]].shape[0])
    for k in head:      # ClassificationHead（Resnet18T/F）：linear3 是输出层
        if "linear3" in k:
            return int(sd[k].shape[0])
    return None


def load_checkpoint(path: Path, device, model_name: str, num_classes: int):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        sd = ck["model_state_dict"]
        sd = sd["task"] if "task" in sd else next(iter(sd.values()))
    else:
        sd = ck
    inferred = _infer_num_classes(sd)
    if inferred is not None and inferred != num_classes:
        print(f"    [INFO] 按 checkpoint 推断类别数 {num_classes} -> {inferred}")
        num_classes = inferred
    model = build_model(model_name, num_classes)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"    [WARN] missing keys: {len(missing)} 例如 {list(missing)[:3]}")
    # 大量缺失通常意味着 model_name 与实际训练不符 —— 此时指标会全错，必须显式报错
    if len(missing) > 0.5 * len(sd):
        raise RuntimeError(
            f"{path.name}: {len(missing)}/{len(sd)} 个键未加载，"
            f"model_name={model_name} 很可能与实际训练用的模型不一致"
        )
    return model.to(device).eval()


def model_name_from_run(run_dir: Path, default: str = "Resnet18FL") -> str:
    """从 run 目录的 `arg_config.json` 读训练时用的骨干名。

    为什么不能硬编码
    ----------------
    checkpoint 只是「键名 -> 张量」的字典，**不包含架构信息**。所以
    `load_checkpoint` 必须先用 `build_model(model_name, C)` 建出同构网络，
    再按「键名 + 形状」逐个匹配。

    ResNet-18FL 与 ResNet-50FL 的键名和形状都不同：
      BasicBlock[2,2,2,2] / layer1.0.conv1 = (64,64,3,3) / head 512->C
      Bottleneck[3,4,6,3] / layer1.0.conv1 = (256,64,1,1) / head 2048->C
    用错的架构建网会直接 `size mismatch` 失败（`strict=False` 只容忍缺失/多余键，
    **不容忍形状不符**）。所以分析脚本不能写死 "Resnet18FL"。
    """
    cfg_path = Path(run_dir) / "arg_config.json"
    if cfg_path.exists():
        try:
            model = json.loads(cfg_path.read_text(encoding="utf-8")).get("model")
            if model:
                return str(model)
        except Exception:
            pass
    return default


def find_checkpoints(exp_dir: Path) -> dict:
    """返回 {cycle: checkpoint 路径}。

    `verbosity > 2` 时 JODA 会把每轮 checkpoint 复制为 `checkpoint_<cycle>.model`；
    循环结束后的最终训练只写 `checkpoint.model`（对应 cycle = 轮数）。
    """
    per_cycle = {}
    for p in sorted(exp_dir.glob("checkpoint_*.model")):
        try:
            per_cycle[int(p.stem.split("_")[-1])] = p
        except ValueError:
            continue
    final = exp_dir / "checkpoint.model"
    if final.exists():
        per_cycle[len(per_cycle)] = final
    return per_cycle


def read_stats(exp_dir: Path):
    """读 stats_file.csv。该文件**每轮都会重复写一行表头**，必须过滤。"""
    p = exp_dir / "stats_file.csv"
    if not p.exists():
        return None
    raw = pd.read_csv(p, dtype=str)
    mask = raw.apply(lambda r: r.get("test_acc") == "test_acc", axis=1)
    df = raw[~mask].reset_index(drop=True)
    for c in ("loss", "val_acc", "test_acc", "test_f1"):
        if c in df.columns:
            df[c] = df[c].apply(_first_float)
    return df


def _first_float(v):
    try:
        if isinstance(v, str) and v.strip().startswith("["):
            return float(ast.literal_eval(v)[0])
        return float(v)
    except Exception:
        return float("nan")


@torch.no_grad()
def predict(model, dataset, device, batch_size=128, num_workers=8):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=(device.type == "cuda"))
    preds, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(np.asarray(y))
    return np.concatenate(preds), np.concatenate(labels)


def _make_lut(classes) -> np.ndarray:
    lut = np.full(4096, -1, dtype=np.int64)
    for i, c in enumerate(classes):
        lut[int(c)] = i
    return lut


def build_label_to_output_luts(exp_dir: Path, n_ind: int):
    """按 ``AlteredDataset.set_map`` 规则重建「原始标签 -> 模型输出索引」映射。

    输出索引 = 类在 ``ind_classes`` 列表中的位置：初始 ``[0..n_ind-1]``，
    之后每一轮把当轮提升类按其出现在 ``log.txt`` 的 "New classes: [...]"
    顺序追加。返回 ``(luts, has_promotions)``：

    * ``luts[k]`` 对应 cycle=k 的 checkpoint（0..轮数-1），最后一个键
      （=轮数）对应最终 ``checkpoint.model``；
    * 找不到任何提升记录时返回 ``({}, False)``（standard 场景，标签=索引）。
    """
    log_path = exp_dir / "log.txt"
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    events = [
        [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        for m in re.finditer(r"New classes: \[([^\]]*)\]", text)
    ]
    if not events:
        return {}, False

    luts = {}
    classes = list(range(n_ind))
    luts[0] = _make_lut(classes)
    for k, ev in enumerate(events, start=1):
        classes = classes + ev
        luts[k] = _make_lut(classes)

    # 交叉验证：scenario_log.json 每轮保存的 ind_classes 长度应与重建一致
    sl = exp_dir / "scenario_log.json"
    if sl.exists():
        try:
            cycles = json.loads(sl.read_text(encoding="utf-8")).get("cycles", {})
            for k, state in cycles.items():
                ind = state.get("dataset_config", {}).get("ind_classes")
                n_built = int((luts[int(k)] >= 0).sum()) if int(k) in luts else None
                if ind is not None and n_built is not None and len(ind) != n_built:
                    print(f"  [WARN] cycle {k}: scenario_log 已知类数 {len(ind)} "
                          f"!= 日志重建 {n_built}（映射可能过时）")
        except Exception as exc:  # pragma: no cover
            print(f"  [WARN] scenario_log 交叉验证跳过: {exc}")
    return luts, True


def compute_metrics(preds, labels, cell_types, lut=None, experiments=None):
    """严格口径指标：先把标签映射到模型输出索引（set_map 规则）再比较。

    * ``lut=None`` 表示 standard 场景（标签=输出索引）；
    * 不可映射的类（未发现）恒判错，并通过哨兵索引计入 balanced/macro
      类别集（这些类的召回=0，符合协议 §3.7 的全类严格口径）。

    分组口径（⚠️ 容易混淆，2026-10-26 专门拆名）
    ----------------------------------------------
    WILDS 官方对 RxRx1 的分组维度是 ``experiment``，但它报告的 ``acc_avg``
    **不是**“各组准确率的平均”——源码 `metric.py:_compute` 里 ``_avg`` 是
    ``element_wise_metrics.mean()``，即 **pooled（微平均）**。真正用到分组的是
    ``acc_worst``（``worst(group_metrics[counts>0])``）。

    为避免同名不同义，本函数拆成三个明确的名字：

    +----------------+------------------------------------------+
    | 键 | 语义 |
    +================+==========================================+
    | ``acc`` / | 全体样本微平均（= WILDS ``acc_avg`` 的语义）|
    | ``acc_pooled`` | |
    +----------------+------------------------------------------+
    | ``acc_avg_exp``| 各 experiment 准确率的**算术平均**（组织等权）|
    | ``acc_worst_exp``| 最差 experiment 的准确率（= WILDS ``acc_worst``）|
    | ``acc_avg_celltype`` / ``acc_worst_celltype`` | 同上，但按 cell_type 分组 |
    +----------------+------------------------------------------+

    所以：**不要**把 ``acc_avg_celltype`` / ``acc_avg_exp`` 当成 WILDS 的
    ``acc_avg``；只有 ``acc`` / ``acc_pooled`` 与它同义。
    """
    labels_arr = np.asarray(labels)
    mapped = lut[labels_arr] if lut is not None else labels_arr.astype(np.int64)
    hit = (preds == mapped) & (mapped >= 0)
    labels_ext = mapped.astype(np.int64).copy()
    neg = mapped < 0
    if neg.any():
        uniq = np.unique(labels_arr[neg])
        base = (int(lut.max()) + 1) if lut is not None else (int(labels_arr.max()) + 1)
        sentinel = {int(c): base + i for i, c in enumerate(uniq)}
        labels_ext[neg] = [sentinel[int(c)] for c in labels_arr[neg]]
    per_group = {}
    for g in np.unique(cell_types):
        m = cell_types == g
        per_group[str(g)] = float(hit[m].mean())
    pooled = float(hit.mean())
    res = {
        "acc": pooled,
        "acc_pooled": pooled,
        "acc_covered": float(hit[mapped >= 0].mean()) if (mapped >= 0).any() else float("nan"),
        "f1_macro": float(f1_score(labels_ext, preds, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(labels_ext, preds)),
        "acc_worst_celltype": float(min(per_group.values())),
        "acc_avg_celltype": float(np.mean(list(per_group.values()))),
    }
    res.update({f"acc_ct_{k}": v for k, v in sorted(per_group.items())})

    if experiments is not None:
        exp_arr = np.asarray(experiments)
        per_exp = {}
        for g in np.unique(exp_arr):
            m = exp_arr == g
            per_exp[str(g)] = float(hit[m].mean())
        res["acc_avg_exp"] = float(np.mean(list(per_exp.values())))
        res["acc_worst_exp"] = float(min(per_exp.values()))
        res["n_experiments"] = len(per_exp)
        res.update({f"acc_exp_{k}": v for k, v in sorted(per_exp.items())})
    return res


def per_class_recall(preds, labels, lut, classes, class_names, role_of):
    """逐类召回表（长表，仅包含测试集中**实际出现**的类）。

    为什么单独统计它：``balanced_acc`` 是这些召回值的**均值**，会把分布形状抹平。
    在 AL 场景下常见「少数类召回 0.5、绝大多数类召回 0」的双峰，均值会把它伪装成
    「均匀地差」。未发现的类 ``lut[c] == -1``，召回恒为 0（与严格口径一致）。
    """
    labels_arr = np.asarray(labels)
    mapped = lut[labels_arr] if lut is not None else labels_arr.astype(np.int64)
    rows = []
    for cid in classes:
        m = labels_arr == cid
        n = int(m.sum())
        if n == 0:
            continue
        tgt = int(mapped[m][0])
        correct = int(((preds == tgt) & m).sum()) if tgt >= 0 else 0
        rows.append(
            {
                "class_id": int(cid),
                "sirna": class_names.get(int(cid), ""),
                "role": role_of.get(int(cid), ""),
                "n_test": n,
                "n_correct": correct,
                "recall": correct / n,
            }
        )
    return pd.DataFrame(rows)


def recall_summary(df):
    """逐类召回分布的摘要（分位数 + 两个关键计数）。"""
    if df is None or not len(df):
        return {}
    r = df["recall"].to_numpy()
    return {
        "n_classes": int(len(r)),
        "med": float(np.median(r)),
        "p10": float(np.percentile(r, 10)),
        "p90": float(np.percentile(r, 90)),
        "n_zero": int((r == 0).sum()),
        "n_ge50": int((r >= 0.5).sum()),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _rel(p: Path) -> str:
    """相对仓库根显示路径；不在仓库内则原样返回。

    `Path.relative_to` 在目标不在子路径下会抛 ValueError（例如 `--out /tmp/...`），
    而评测输出目录完全允许放在仓库外，所以不能直接用它格式化。
    """
    p = Path(p)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def evaluate_experiment(exp_dir: Path, device, out_dir: Path):
    print(f"\n{'=' * 78}\n实验: {exp_dir.name}\n{'=' * 78}")
    cfg_path = exp_dir / "arg_config.json"
    if not cfg_path.exists():
        print("  [SKIP] 找不到 arg_config.json")
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    model_name = cfg.get("model", "Resnet18T")
    data_config = cfg.get("data_config", {}) or {}
    split_file = data_config.get("split_file")
    image_root = Path(data_config.get("image_root") or cfg.get("dataset_path"))
    if not split_file or not Path(split_file).is_file():
        print(f"  [SKIP] 划分文件不可用: {split_file}")
        return None
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    sample_size = int(data_config.get("image_size", 256))
    ind_ids = list(split["class_roles"]["ind_original_class_ids"])
    disc_ids = list(split["class_roles"]["discovery_original_class_ids"])
    n_ind = len(ind_ids)
    class_names = {int(k): v for k, v in (split.get("class_names") or {}).items()}
    role_of = {int(c): "InD" for c in ind_ids}
    role_of.update({int(c): "Discovery" for c in disc_ids})
    target_classes = [int(c) for c in ind_ids] + [int(c) for c in disc_ids]
    luts, has_promotions = build_label_to_output_luts(exp_dir, n_ind)
    if has_promotions:
        print(f"  提升记录 {len(luts) - 1} 轮；标签→输出索引按 set_map 规则映射")
    else:
        print("  未发现提升记录：按 standard 场景处理（标签=输出索引）")

    cks = find_checkpoints(exp_dir)
    if not cks:
        print("  [SKIP] 未找到 checkpoint（需要 verbosity>2 才会保留每轮 checkpoint）")
        return None
    print(f"  模型={model_name}  划分={split['meta']['name']}  "
          f"checkpoint 轮={sorted(cks)}  设备={device}")

    # 两份评测集都建一次（记录构造很轻，图片是惰性读的）
    evals = {}
    for name in ("id_test", "ood_test"):
        recs = split_records(split, image_root, name, sample_size=sample_size)
        ds = RxRx1ImageListDataset(recs, image_root=image_root,
                                   sample_size=sample_size, transform=EVAL_TRANSFORM,
                                   use_memmap=data_config.get("use_memmap", "auto"))
        evals[name] = ds
        print(f"    {name}: {len(ds)} 张，{len(set(ds.targets))} 类，"
              f"cell_type={sorted(set(ds.cell_types))}")

    num_classes = int(cfg.get("num_classes") or split["meta"]["counts"]["I"])
    l0 = int(split["meta"]["counts"]["L0"])
    query = int(cfg.get("query_size", 0))
    stats = read_stats(exp_dir)
    joda_curve = {} if stats is None else {
        i: float(stats.iloc[i]["test_acc"]) for i in range(len(stats))
    }
    eval_split = data_config.get("eval_split", "id_test")

    rows = []
    per_class_frames = []
    for cycle in sorted(cks):
        n_labeled = l0 + cycle * query
        print(f"\n  cycle {cycle}: {cks[cycle].name}  n_labeled={n_labeled}")
        model = load_checkpoint(cks[cycle], device, model_name, num_classes)
        row = {
            "experiment": exp_dir.name, "cycle": cycle, "n_labeled": n_labeled,
            "model": model_name,
            "joda_test_acc": joda_curve.get(cycle, float("nan")),
            "joda_eval_split": eval_split,
        }
        lut = luts.get(cycle, luts[max(luts)]) if has_promotions else None
        for split_name, prefix in (("ood_test", "ood"), ("id_test", "id")):
            ds = evals[split_name]
            preds, labels = predict(model, ds, device, batch_size=128)
            m = compute_metrics(preds, labels, np.array(ds.cell_types), lut,
                                experiments=np.array(ds.experiments))
            row.update({f"{prefix}_{k}": v for k, v in m.items()})
            pc = per_class_recall(preds, labels, lut, target_classes, class_names, role_of)
            for k, v in recall_summary(pc).items():
                row[f"{prefix}_rec_{k}"] = v
            if len(pc):
                pc.insert(0, "split", split_name)
                pc.insert(0, "cycle", cycle)
                per_class_frames.append(pc)
            cts = {k.replace("acc_ct_", ""): round(v, 4)
                   for k, v in m.items() if k.startswith("acc_ct_")}
            print(f"    [{split_name:8s}] acc(pooled)={m['acc']:.4f} "
                  f"avg_exp={m['acc_avg_exp']:.4f} worst_exp={m['acc_worst_exp']:.4f} "
                  f"worst_ct={m['acc_worst_celltype']:.4f} f1={m['f1_macro']:.4f} "
                  f"recall(med={row.get(f'{prefix}_rec_med', float('nan')):.3f}, "
                  f"zero={row.get(f'{prefix}_rec_n_zero', -1)})")
            print(f"              per_cell_type={cts}")
        row["gen_gap"] = row["id_acc"] - row["ood_acc"]
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{exp_dir.name}.csv", index=False)
    print(f"\n  -> 写出 {_rel(out_dir / (exp_dir.name + '.csv'))}")
    if per_class_frames:
        pc_df = pd.concat(per_class_frames, ignore_index=True)
        pc_path = out_dir / f"{exp_dir.name}_per_class_recall.csv"
        pc_df.to_csv(pc_path, index=False)
        print(f"  -> 逐类召回 {_rel(pc_path)} "
              f"({pc_df['cycle'].nunique()} 轮 × {pc_df['split'].nunique()} split × "
              f"{pc_df['class_id'].nunique()} 类，共 {len(pc_df)} 行)")
    return df


def make_plots(all_df: pd.DataFrame, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[WARN] 跳过绘图: {exc}")
        return
    # 标签用英文：容器里 matplotlib 默认字体不含 CJK 字形，中文会渲染成方框并刷屏告警
    cols = [("ood_acc", "OOD test acc (main)"), ("id_acc", "ID test acc"),
            ("ood_acc_worst_celltype", "OOD worst cell_type"),
            ("ood_f1_macro", "OOD macro F1"), ("gen_gap", "ID - OOD gap")]
    cols = [(c, t) for c, t in cols if c in all_df.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4.2))
    for ax, (col, title) in zip(np.atleast_1d(axes), cols):
        g = all_df.groupby("n_labeled")[col]
        mean, std = g.mean(), g.std().fillna(0.0)
        ax.plot(mean.index, mean.values, marker="o")
        if (std > 0).any():
            ax.fill_between(mean.index, mean - std, mean + std, alpha=0.25)
        ax.set_xlabel("n labeled")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("RxRx1 exp2 - active learning curve", fontsize=13)
    fig.tight_layout()
    path = out_dir / "al_curve.png"
    fig.savefig(path, dpi=140)
    print(f"[OK] 曲线: {_rel(path)}")


def resolve_path(p) -> Path:
    """相对路径优先按 CWD 解析，其次按仓库根解析（两种调用方式都能用）。"""
    p = Path(p)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (REPO_ROOT / p).resolve()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", action="append", default=[], help="实验结果目录（可多次）")
    ap.add_argument("--glob", default=None, help="用通配符批量选实验目录")
    ap.add_argument("--out", default="exp/rxrx1/exp2_domain_shift/results/_offline")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    exps = [resolve_path(p) for p in args.exp]
    if args.glob:
        exps += [resolve_path(p) for p in sorted(globlib.glob(args.glob))]
    if not exps:
        print("请用 --exp 或 --glob 指定实验目录", file=sys.stderr)
        return 2

    device = pick_device(args.device)
    out_dir = resolve_path(args.out)

    dfs = []
    for e in exps:
        d = evaluate_experiment(e, device, out_dir)
        if d is not None:
            dfs.append(d)
    if not dfs:
        print("没有产生任何结果", file=sys.stderr)
        return 1

    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(out_dir / "all_cycles.csv", index=False)
    keys = [c for c in ("ood_acc", "id_acc",
                        "ood_acc_avg_exp", "ood_acc_worst_exp",
                        "ood_acc_worst_celltype", "ood_f1_macro", "gen_gap",
                        "ood_rec_n_zero", "id_rec_n_zero") if c in all_df.columns]
    print(f"\n{'=' * 78}\n汇总（按 n_labeled 取均值）\n{'=' * 78}")
    print(all_df.groupby("n_labeled")[keys].mean().round(4).to_string())
    print(f"\n实验目录数: {all_df['experiment'].nunique()}")
    make_plots(all_df, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
