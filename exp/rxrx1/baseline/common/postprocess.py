"""特征后处理：L2 / 去均值 / 去均值 + L2 /（预留）白化。

为什么要单独成模块
------------------
同一份 DINOv3 特征，去不去掉全局均值方向会让下游结果差一个量级
（实测各向异性 0.89–0.91，见 `feature_extraction/rationale.md`）。
所以它必须是一个**显式声明、可复现、可审计**的配置，而不是散落在各实验脚本里
的一行 ``X = X - X.mean(0)``。

两阶段接口
----------
``fit_postprocess(X_fit, kind, fit_from=...)``
    只在**训练侧特征**上估参数（μ）。**绝不碰 val/test**。
``apply_postprocess(X, state)``
    用固定的 state 变换任意特征；train/val/test 必须用同一份 state。

"μ 从哪里估"由**各实验协议**决定，本模块不写死：

=============== ================================== ==============================
实验           ``fit_from``                       理由
=============== ================================== ==============================
快速验证 /       ``train_site1``                    与训练集一致，最严格
``measure_norms``
``03`` A 臂      ``train_all``（81,224）            冻结骨架全量训练，μ 应反映全部训练数据
``02``（AL）     ``train_site1`` 全 pool，逐轮固定    若用"当前已标注集"逐轮估 μ，
                                                   坐标轴每轮漂移，曲线不可比
=============== ================================== ==============================

``kind`` 一览
-------------
``l2``          x / ‖x‖                    —— 现状默认，兼容已有结果
``center``      x − μ                      —— 只去均值（不归一化尺度）
``center_l2``   (x − μ) / ‖x − μ‖          —— 推荐；DINOv2/v3 线性探针标准做法
``whiten``      ZCA 白化                   —— **未实现**（D4 消融预留）

注意
----
``center`` 与 ``center_l2`` 的输入尺度不同（前者 ‖x−μ‖ ≈ 4.8，后者 = 1.0），
所以两者的差异里混有"有效学习率变化"的成分。若要严格分离"中心化"与
"尺度归一化"两个因素，应同时看 ``l2`` 与 ``center_l2``（两者尺度相同）。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .metrics import l2_normalize

POSTPROCESS_KINDS = ("l2", "center", "center_l2", "whiten")

# kind -> 是否需要估 μ
_NEEDS_MU = {"l2": False, "center": True, "center_l2": True, "whiten": True}


def _check_kind(kind: str) -> str:
    if kind not in POSTPROCESS_KINDS:
        raise ValueError(f"未知 kind={kind!r}；可用 {POSTPROCESS_KINDS}")
    return kind


def fit_postprocess(
    X_fit: np.ndarray,
    kind: str = "l2",
    *,
    fit_from: Optional[str] = None,
    shrinkage: float = 0.0,
) -> Dict[str, Any]:
    """在**训练侧特征**上估计后处理参数，返回可序列化的 state。

    Parameters
    ----------
    X_fit : (N, d) 训练特征（**原始**，即缓存里的 ``X``，未做任何后处理）
    kind : 见模块文档
    fit_from : 溯源标签（如 ``"train_all"``），写进报告与 ckpt
    shrinkage : 仅 ``whiten`` 用（协方差收缩系数），当前未实现

    Returns
    -------
    dict —— 键：``kind`` / ``mu`` / ``fit_from`` / ``n_fit`` / ``shrinkage``
    """
    kind = _check_kind(kind)
    X = np.asarray(X_fit)
    if X.ndim != 2:
        raise ValueError(f"X_fit 必须是 (N, d)，实际 {X.shape}")

    state: Dict[str, Any] = {
        "kind": kind,
        "mu": None,
        "fit_from": fit_from,
        "n_fit": int(X.shape[0]),
        "shrinkage": float(shrinkage),
    }

    if _NEEDS_MU[kind]:
        # float64 累积：40k 行 float32 直接 average 会损失末几位
        state["mu"] = np.asarray(X.mean(axis=0, dtype=np.float64).astype(np.float32))

    if kind == "whiten":
        raise NotImplementedError(
            "kind='whiten' 尚未实现（D4 消融预留）。落地时需要协方差的 "
            "逆平方根，并会在 ckpt 的 postprocess 里多一个键，"
            "届时把 format_version 升到 2。")

    return state


def apply_postprocess(X: np.ndarray, state: Dict[str, Any]) -> np.ndarray:
    """用固定 state 变换特征。返回 float32、**新数组**（不改调用方的 X）。"""
    kind = _check_kind(state["kind"])
    X = np.asarray(X)

    if kind == "l2":
        return l2_normalize(X).astype(np.float32)

    mu = state["mu"]
    if mu is None:
        raise ValueError(f"kind={kind!r} 需要 state['mu']，但它是 None")
    mu = np.asarray(mu, dtype=np.float32)
    if mu.shape[0] != X.shape[1]:
        raise ValueError(
            f"μ 维度 {mu.shape[0]} 与特征维度 {X.shape[1]} 不匹配"
            f"（是否把不同 norm 的特征与 μ 混用了？）")

    Xc = X.astype(np.float32) - mu
    if kind == "center":
        return Xc
    return l2_normalize(Xc).astype(np.float32)      # center_l2


def describe_postprocess(state: Dict[str, Any]) -> Dict[str, Any]:
    """给报告用的可读摘要（不含数据相关量，数据相关量由调用方补）。"""
    mu = state.get("mu")
    return {
        "kind": state["kind"],
        "fit_from": state.get("fit_from"),
        "n_fit": state.get("n_fit"),
        "mu_norm": None if mu is None else float(np.linalg.norm(mu)),
    }
