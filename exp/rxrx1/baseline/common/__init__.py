"""baseline 实验族共用的组件。

模块划分
--------
* :mod:`.classifier` —— 投影头 + 线性分类头（结构固定，各实验臂共用）
* :mod:`.training`   —— 训练循环（AdamW / dropout / 早停回滚）、预测、几何统计
* :mod:`.metrics`    —— **指标（严格实现 `baseline/METRICS.md` 的 E1–E12）**
* ``build_features.py`` —— 特征缓存脚本（同目录，独立可执行）

指标口径
--------
所有指标名必须符合 ``{split}/{measure}_{agg}_{class_space}``；本包导出的函数
只产出 ``measure_agg_class_space`` 形式的键（`split` 由调用方作为独立列写入）。
唯一口径来源：``exp/rxrx1/baseline/METRICS.md``。
"""

from .checkpoint import (  # noqa: F401
    CKPT_FORMAT_VERSION,
    architecture_from_model,
    build_probe_model,
    load_probe_checkpoint,
    save_probe_checkpoint,
)
from .classifier import (  # noqa: F401
    DEFAULT_DROPOUT,
    DEFAULT_PROJ_DIMS,
    ProbeModel,
    ProjectionHead,
    build_default_probe,
)
from .metrics import (  # noqa: F401
    CLASS_SPACES,
    anisotropy,
    compute_metrics,
    knn_metrics,
    l2_normalize,
    legacy_metrics,
    size_tiers,
    softmax,
)
from .postprocess import (  # noqa: F401
    POSTPROCESS_KINDS,
    apply_postprocess,
    describe_postprocess,
    fit_postprocess,
)
from .training import (  # noqa: F401
    embed_stats,
    predict,
    predict_logits,
    train_probe,
)

__all__ = [
    "CKPT_FORMAT_VERSION", "architecture_from_model", "build_probe_model",
    "load_probe_checkpoint", "save_probe_checkpoint",
    "DEFAULT_DROPOUT", "DEFAULT_PROJ_DIMS", "ProbeModel", "ProjectionHead",
    "build_default_probe",
    "CLASS_SPACES", "anisotropy", "compute_metrics", "knn_metrics",
    "l2_normalize", "legacy_metrics", "size_tiers", "softmax",
    "POSTPROCESS_KINDS", "apply_postprocess", "describe_postprocess",
    "fit_postprocess",
    "embed_stats", "predict", "predict_logits", "train_probe",
]
