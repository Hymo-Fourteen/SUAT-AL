"""JODA-lite：energy 排序 + 类平衡（**不依赖 NAC 特征增强**）。

为什么需要这个文件
------------------
原版 `JodaQuery` 的选择分数是论文 Eq.3：

    m(x) = min(m_avg, 1) * E(x) + max(1 - m_avg, 0) * Q(x)

其中 ``Q`` 来自 SISOMe 的 NAC（Neuron Activation Coverage）覆盖增益，而 NAC 依赖
`Joda_logic.get_layer_output_nac`，该函数有三处只对 CNN 成立的前提：

1. **层名硬编码**（`Joda_logic.py:820` 直接赋值，函数参数 `layer_selection` 被覆盖）:
   ``["AdaptiveAvgPool2d-1", "Sequential-3", "Sequential-2", "Sequential-1", "Linear-1"]``
2. **只对 4D 张量做增强**：``if len(output.size()) == 4`` 才执行
   `kl_grad` + 空间平均 + `sigmoid` 锐化；ViT 的中间层是 3D ``(N, tokens, D)``，
   会整体跳过，退化成「原始激活直接拼接」（值域无界）。
3. **陡峭度表按数据集写死**：``sig_alpha`` 只认 cifar10 / cifar100 / imagenet，
   其它字符串直接 `NameError`。

在 DINOv3（ViT/16）上这三条同时不成立，`SA_batch` 会退化为空列表并在
``torch.cat([])`` 处崩溃。因此本模块**只保留 JODA 与 NAC 无关的部分**：

* energy ``E(x) = -logsumexp(logits)``（与 `Joda_logic.get_energy_score` 一致）
* energy 上的 Youden-J 最优阈值过滤（语义同 `estimate_ood_threshold` +
  `get_ind_candidate_mask`，`sep_metric="energy"`）
* Eq.(4) 类平衡项（同 `apply_class_balance`）

⚠️ 命名纪律：这**不是**论文原版 JODA。实验记录与报告中必须写作 ``JodaLite``，
不可与 ``Joda`` 混称。二者的唯一差异就是选择分数里有没有 ``Q`` 项。

配置键（沿用 JODA 现有语义）
---------------------------
``acl_balancing``       Bool，是否启用 Eq.(4) 类平衡
``apply_ood_filter``    Bool，是否启用能量阈值过滤
``sep_metric``          只支持 ``"energy"``（其它值已由本实现固定为 energy）
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from sklearn.metrics import roc_curve
from tqdm import tqdm

from joda_al.Selection_Methods.query_method_def import QueryMethod
from joda_al.Selection_Methods.Coverage_Based_Methods.Joda_logic import (
    get_energy_score,
)
from joda_al.utils.logging_utils.log_writers import gl_info


def _as_batch(batch):
    """把 DataLoader 的一个 batch 规范化成 (data, label)。

    JODA 的池 loader 一般返回 ``(tensor, label)``；个别数据集返回嵌套 tuple。
    """
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        data, label = batch
        if isinstance(data, (tuple, list)):
            data = data[0]
        return data, label
    raise TypeError(f"无法识别的 batch 结构: {type(batch)}")


@torch.no_grad()
def _scan_pool(model, loader, device, desc: str):
    """遍历一个池，返回 energy / 预测标签 / 真实标签（全部 CPU 张量）。"""
    energies, preds, trues = [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        data, label = _as_batch(batch)
        data = data.to(device, non_blocking=True)
        out = model(data)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        energies.append(get_energy_score(logits).detach().float().cpu())
        preds.append(logits.argmax(dim=1).detach().cpu())
        trues.append(torch.as_tensor(label).detach().cpu().long())
    if not energies:
        empty = torch.empty(0)
        return empty, empty.long(), empty.long()
    return (torch.cat(energies), torch.cat(preds), torch.cat(trues))


def _fit_energy_threshold(
    energies: torch.Tensor,
    true_labels: torch.Tensor,
    num_class: int,
    scenario: str,
) -> Optional[float]:
    """在 labeled 池上拟合能量阈值（Youden-J），语义对齐 JODA。

    正类（要过滤掉的）：
      * ``osal``          -> near-OOD，即 ``num_class <= label``（D 类，标记 1）
      * 其它（extending） -> far-OOD，即 ``label < 0``（标记 2）

    与 `JodaLogic.estimate_ood_threshold` 一致：若 labeled 池中正负两类不同时
    存在，返回 ``None``（= 不做任何过滤）。这正是 RxRx1 无 far-OOD 时的情形。
    """
    if scenario == "osal":
        positive = (true_labels >= num_class).float()
    else:
        positive = (true_labels < 0).float()
    if torch.unique(positive).numel() < 2:
        gl_info("[JodaLite] OOD threshold omitted: labeled pool lacks both "
                "InD and the target OOD subset")
        return None
    fpr, tpr, thresholds = roc_curve(positive.numpy(), energies.numpy())
    j = tpr - fpr
    best = float(thresholds[int(j.argmax())])
    gl_info(f"[JodaLite] energy threshold = {best:.6f} "
            f"(J={float(j.max()):.4f}, n_pos={int(positive.sum())})")
    return best


class EnergyBalanceQuery(QueryMethod):
    """energy + 类平衡的开放集主动学习选择器（JODA 去掉 NAC 后的形态）。"""

    keywords = ["JodaLite", "EnergyBalance"]

    def __init__(self, method, *args, **kwargs):
        gl_info(f"Method used:\n{method}")

    def query(
        self,
        models,
        handler,
        dataset_handler,
        config: Dict,
        query_size: int,
        device,
        labeled_idx_set: Optional[List[int]] = None,
        unlabeled_idx_set: Optional[List[int]] = None,
        *arg,
        **kwargs,
    ) -> Tuple[List, List]:
        model = models["task"]
        model.eval()

        cfg = config if isinstance(config, dict) else dict(config)
        num_class = int(dataset_handler.dataset_config["num_classes"])
        use_balancing = bool(cfg.get("acl_balancing", True))
        apply_ood_filter = bool(cfg.get("apply_ood_filter", True))
        scenario = str(cfg.get("data_scenario", "standard"))

        if unlabeled_idx_set is None:
            unlabeled_idx_set = list(dataset_handler.current_unlabeled_idcs)

        # ---------------- 1) labeled 池：校准分布与类计数 ---------------- #
        labeled_loader = dataset_handler.get_labeled_pool_loader(labeled_idx_set)
        lab_e, lab_pred, lab_true = _scan_pool(
            model, labeled_loader, device, "JodaLite/labeled")

        eps = float(torch.finfo(torch.float32).eps)
        if lab_e.numel() == 0:
            raise RuntimeError("[JodaLite] labeled pool 为空，无法校准 energy")
        energy_mean = float(lab_e.mean())
        energy_std = max(float(lab_e.std()), eps)
        class_counts = torch.bincount(lab_pred, minlength=num_class)[:num_class].float()
        labeled_pool_size = int(lab_pred.numel())
        # Eq.(4) 的缩放系数取 labeled 上分数（此处为 energy）的标准差
        final_std = energy_std
        gl_info(f"[JodaLite] labeled={labeled_pool_size} "
                f"energy(mean={energy_mean:.3f}, std={energy_std:.3f})")

        threshold = None
        if apply_ood_filter:
            threshold = _fit_energy_threshold(lab_e, lab_true, num_class, scenario)

        # ---------------- 2) unlabeled 池：打分 ---------------- #
        unlabeled_loader = dataset_handler.get_unlabeled_pool_loader(unlabeled_idx_set)
        unl_e, unl_pred, _ = _scan_pool(
            model, unlabeled_loader, device, "JodaLite/unlabeled")
        if unl_e.numel() == 0:
            raise RuntimeError("[JodaLite] unlabeled pool 为空")

        score = (unl_e - energy_mean) / energy_std
        if use_balancing and labeled_pool_size > 0:
            share = class_counts[unl_pred] * num_class / labeled_pool_size
            score = score - final_std * (share - 1.0)

        keep = torch.ones(unl_e.numel(), dtype=torch.bool)
        if threshold is not None:
            keep = unl_e < threshold
            gl_info(f"[JodaLite] OOD filter kept {int(keep.sum())}/{unl_e.numel()}")

        kept_pos = torch.nonzero(keep, as_tuple=False).squeeze(1)
        if kept_pos.numel() == 0:
            raise RuntimeError(
                "[JodaLite] energy filtering removed every unlabeled candidate; "
                "inspect the fitted threshold"
            )
        order = torch.argsort(score[kept_pos], descending=True)

        n_take = min(int(query_size), kept_pos.numel())
        chosen_local = kept_pos[order[:n_take]]
        gains = score[chosen_local].tolist()
        # loader 顺序 -> 全局池索引
        indices = [int(unlabeled_idx_set[i]) for i in chosen_local.tolist()]

        gl_info(f"[JodaLite] selected {len(indices)}/{query_size} "
                f"(candidates kept: {int(keep.sum())}/{unl_e.numel()}) "
                f"max score={gains[0]:.4f} min score={gains[-1]:.4f}")

        if len(gains) < query_size:
            gl_info(f"[JodaLite] only {len(gains)} candidates available "
                    f"for the requested {query_size}")
        return gains, indices
