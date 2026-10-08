"""RxRx1-WILDS 数据集加载器（JODA 适配层）。

设计要点（均由实测与框架阅读得出，详见 doc/rxrx1_random_action_log.md）:

1. **基础预处理烘焙进 Dataset**：`ToTensor + 逐图实例标准化`。
   原因：JODA 的 `TransformSubset(TransformDataset(pool, eval_tf), idx, train_tf)`
   是**顺序组合**（train_tf(eval_tf(img))）。若把 ToTensor/标准化放进 eval transform map，
   会被应用两次。因此经 eval transform map 返回 `{"transform": None}`，
   只让 train transform map 追加数据增强（作用在已标准化的 tensor 上）。

2. **逐图实例标准化**是 WILDS 官方 RxRx1 协议，也是本数据集的必需项：
   全局 mean 仅 [0.022, 0.063, 0.040]，且逐图 mean 的标准差(0.030) > 全局均值本身。
   用 ImageNet 归一化会直接训崩。

3. **索引空间与 metadata.csv 行序对齐**，因此可直接使用预构建的 memmap 缓存
   （见 scripts/build_rxrx1_memmap.py）。

4. **初始标注集按类分层且跨实验轮转**：1139 类各取 1 张，
   第 c 类取自第 (c mod n_experiments) 个实验，保证 batch 多样性。

5. `unlabeled_idcs` **必须返回 list-of-lists**：框架的
   `DatasetScenarioConverter.convert_task_to_pool_dataset()` 会对它执行
   `list(itertools.chain(*unlabeled_idcs))` 完成展平。返回扁平 `list[int]` 会抛
   `TypeError: 'int' object is not iterable`。
   （展平后的扁平 list 才能被 `RandomQuery` 的 `random.sample` 使用。）
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

# --------------------------------------------------------------------------- #
# 常量与路径
# --------------------------------------------------------------------------- #

N_CLASSES = 1139
IMG_SHAPE = (256, 256, 3)
DTYPE = np.uint8
ITEM_BYTES = int(np.prod(IMG_SHAPE)) * np.dtype(DTYPE).itemsize

# 四划分 -> metadata 的 dataset 列取值 + site 过滤（等价于 WILDS official split）
_SPLIT_SPEC = {
    "train":   ("train", 1),
    "id_test": ("train", 2),
    "val":     ("val", None),
    "test":    ("test", None),
}


def _resolve_data_dir(dataset_path: str) -> Path:
    """支持三种传法: 指向 rxrx1_v1.0 目录 / 指向 wilds 根目录 / 指向项目根。

    返回**绝对路径**，避免因 cwd 变化导致后续缓存/图片路径解析错位。
    """
    p = Path(dataset_path)
    for cand in (p / "rxrx1_v1.0", p):
        if (cand / "metadata.csv").exists():
            return cand.resolve()
    raise FileNotFoundError(
        f"在 {dataset_path} 下找不到 metadata.csv。"
        "请把 dataset_path 指向 wilds 根目录（内含 rxrx1_v1.0）或直接指向 rxrx1_v1.0。"
    )


# --------------------------------------------------------------------------- #
# 变换
# --------------------------------------------------------------------------- #

class InstanceStandardize:
    """逐图、逐通道零均值单位方差标准化（WILDS 官方 RxRx1 预处理）。

    输入须为 (C,H,W) 的 float tensor。等价于 WILDS 的:
        mean = x.mean(dim=(1,2)); std = x.std(dim=(1,2)); std[std==0] = 1
        x = F.normalize(x, mean, std)
    """

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(x):
            raise TypeError(f"InstanceStandardize 需要 tensor 输入, 收到 {type(x)}")
        if x.ndim != 3:
            raise ValueError(f"InstanceStandardize 需要 (C,H,W) 输入, 收到 {tuple(x.shape)}")
        x = x.float()
        # 与 WILDS 一致：按 (H,W) 统计，每个通道独立
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), unbiased=False, keepdim=True)
        std = torch.where(std == 0, torch.ones_like(std), std)
        return (x - mean) / std

    def __repr__(self) -> str:  # pragma: no cover - 仅用于日志
        return "InstanceStandardize()"


class RandomRot90:
    """随机 90° 整数倍旋转（0/90/180/270），WILDS RxRx1 训练增强。

    支持 PIL Image 与 (C,H,W) tensor —— 细胞显微图旋转不变，且 90° 倍数
    不会引入插值伪影。
    """

    def __init__(self, p: float = 1.0):
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x
        k = int(torch.randint(0, 4, (1,)).item())
        if k == 0:
            return x
        if torch.is_tensor(x):
            return torch.rot90(x, k, dims=(1, 2))
        if isinstance(x, Image.Image):
            # PIL rotate 为逆时针，torch.rot90 为逆时针，方向一致
            return x.rotate(90 * k, expand=False)
        raise TypeError(f"RandomRot90 不支持的类型: {type(x)}")

    def __repr__(self) -> str:  # pragma: no cover
        return f"RandomRot90(p={self.p})"


def build_train_transform() -> T.Compose:
    """训练变换：基础预处理(ToTensor+实例标准化) + 增强。

    注意顺序：增强作用于标准化后的 tensor；`torch.rot90` / `RandomHorizontalFlip`
    对 tensor 的几何效果与对 PIL 完全一致，因此等价于 WILDS 的
    「先增强 PIL 再 ToTensor+标准化」。
    """
    return T.Compose([
        T.ToTensor(),
        InstanceStandardize(),
        RandomRot90(p=1.0),
        T.RandomHorizontalFlip(p=0.5),
    ])


def build_eval_transform() -> T.Compose:
    """评测变换：仅基础预处理，无增强。"""
    return T.Compose([
        T.ToTensor(),
        InstanceStandardize(),
    ])


# --------------------------------------------------------------------------- #
# 数据集
# --------------------------------------------------------------------------- #

class RxRx1Dataset(Dataset):
    """RxRx1 单划分数据集，返回 `(图像 tensor, int 标签)`。

    与 JODA 的约定保持一致：
      - `targets` 为 **list[int]**（`PropertySubset.targets` 需要按位置索引）
      - `get_class_counts(index)` 供 `get_cls_counts()` 调用
      - `__getitem__` 已完成基础预处理，返回 tensor
    """

    def __init__(
        self,
        root: Path,
        split: str,
        transform=None,
        order: Optional[Sequence[int]] = None,
        use_memmap: bool = True,
        metadata: Optional[pd.DataFrame] = None,
    ):
        if split not in _SPLIT_SPEC:
            raise ValueError(f"未知 split: {split}. 可选 {list(_SPLIT_SPEC)}")
        self.root = _resolve_data_dir(str(root))
        self.split = split
        self.transform = transform

        df = metadata if metadata is not None else pd.read_csv(self.root / "metadata.csv")
        self._df_all = df

        ds_col, site = _SPLIT_SPEC[split]
        mask = df["dataset"] == ds_col
        if site is not None:
            mask &= df["site"] == site
        self.base_indices = np.where(mask.values)[0]          # metadata.csv 行号

        # order: 该划分内部的位置序列。允许是**子集**（用于 smoke/小池变体），
        # 也允许是完整排列（用于把分层初始集排到最前面）。
        self.order = np.arange(len(self.base_indices)) if order is None else np.asarray(order, dtype=np.int64)
        if len(self.order) > len(self.base_indices):
            raise ValueError(f"order 长度 {len(self.order)} 超过划分大小 {len(self.base_indices)}")
        if len(self.order) and (self.order.min() < 0 or self.order.max() >= len(self.base_indices)):
            raise ValueError(
                f"order 取值越界: [{self.order.min()}, {self.order.max()}] "
                f"应在 [0, {len(self.base_indices) - 1}]"
            )
        self.gidx = self.base_indices[self.order]             # 每个位置 -> 全局行号

        # ⚠️ 必须用 self.gidx 取 metadata，使其与 targets / abs_paths 的**顺序一致**。
        # 早期版本这里误用 base_indices（基础顺序），导致 self.df 与 targets 错位
        # —— 训练不受影响（用的是 targets/paths），但按位置查 metadata
        # （如按 cell_type 分组评估、统计样本来自哪些实验）会得到错误结果。
        self.df = df.iloc[self.gidx].reset_index(drop=True)

        # targets 必须是 list（不是 ndarray），下游用 `self.dataset.targets[i]` 索引
        self.targets: List[int] = [int(v) for v in df["sirna_id"].values[self.gidx]]

        # 图片路径
        rel = df.apply(
            lambda r: f"images/{r.experiment}/Plate{r.plate}/{r.well}_s{r.site}.png",
            axis=1,
        ).values
        self.rel_paths = rel[self.gidx]
        self.abs_paths = [str(self.root / p) for p in self.rel_paths]

        # memmap 缓存（可选）
        self._mm = None
        self._mm_pid = None
        self.mmap_path: Optional[Path] = None
        self._cache_hit = False
        if use_memmap:
            idx_file = self.root / "cache" / "index.json"
            mm_file = self.root / "cache" / "rxrx1_256x256x3_uint8.mmap"
            if idx_file.exists() and mm_file.exists():
                info = json.loads(idx_file.read_text())
                expect = info["total_bytes"]
                if mm_file.stat().st_size == expect and info["n"] == len(df):
                    self.mmap_path = mm_file
                    self._cache_hit = True
                else:
                    print(f"[RxRx1Dataset] 缓存尺寸/条目不符, 回退直接解码 PNG: {mm_file}")
            else:
                print(f"[RxRx1Dataset] 未找到 memmap 缓存, 回退直接解码 PNG "
                      f"({self.root / 'cache'}) —— 这会极慢, 建议先跑 scripts/build_rxrx1_memmap.py")

    # ---------------- 缓存访问（每个 worker 进程各自持有映射） ----------------

    def _get_mm(self):
        pid = __import__("os").getpid()
        if self._mm is None or self._mm_pid != pid:
            self._mm = np.memmap(self.mmap_path, dtype=DTYPE, mode="r",
                                 shape=(len(self._df_all),) + IMG_SHAPE)
            self._mm_pid = pid
        return self._mm

    # ---------------- Dataset 协议 ----------------

    def __len__(self) -> int:
        return len(self.gidx)

    def __getitem__(self, i: int):
        g = int(self.gidx[i])
        if self._cache_hit:
            arr = np.asarray(self._get_mm()[g])
            img = Image.fromarray(arr)
        else:
            with Image.open(self.abs_paths[i]) as im:
                img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]

    # ---------------- JODA 需要的接口 ----------------

    def get_class_counts(self, index: Sequence[int]) -> np.ndarray:
        values, counts = np.unique(np.array(self.targets)[np.asarray(index)], return_counts=True)
        return counts

    def get_labels(self, index: Sequence[int]) -> List[int]:
        return [self.targets[i] for i in index]

    # 便于离线评估/调试
    @property
    def metadata(self) -> pd.DataFrame:
        return self.df

    @property
    def cache_hit(self) -> bool:
        return self._cache_hit


# --------------------------------------------------------------------------- #
# 分层初始集
# --------------------------------------------------------------------------- #

def build_stratified_order(
    df_split: pd.DataFrame,
    n_per_class: int = 1,
    seed: int = 0,
) -> Tuple[List[int], List[int]]:
    """构造「每类 n_per_class 张、跨实验轮转」的初始集，返回 (初始位置, 其余位置)。

    第 c 类优先取自第 (c mod E) 个实验（E 为该划分内的实验数），
    使初始集不会集中在单一 batch。

    注意：本函数**不使用随机性**（`seed` 仅为将来扩展保留）。
    因此跨 seed 的初始标注集完全相同，seed 之间的差异**只来自查询阶段的随机采样**，
    这样对比最干净。
    """
    y = df_split["sirna_id"].values
    exp = df_split["experiment"].values
    classes = np.unique(y)
    experiments = np.unique(exp)
    E = len(experiments)
    if E == 0:
        raise ValueError("划分内没有实验")

    picked: List[int] = []
    used = set()
    for ci, c in enumerate(classes):
        cand = [int(i) for i in np.where(y == c)[0]]
        exp_order = [experiments[(ci + j) % E] for j in range(E)]
        got = 0
        # 优先按实验轮转取，保证跨 batch 多样性
        for e in exp_order:
            if got >= n_per_class:
                break
            avail = [i for i in cand if exp[i] == e and i not in used]
            for i in avail[: n_per_class - got]:
                used.add(i)
                picked.append(i)
                got += 1
        # 兜底：目标实验已用尽时任取未用过的
        if got < n_per_class:
            avail = [i for i in cand if i not in used]
            for i in avail[: n_per_class - got]:
                used.add(i)
                picked.append(i)
                got += 1

    rest = [i for i in range(len(df_split)) if i not in used]
    return picked, rest


# --------------------------------------------------------------------------- #
# JODA loader 入口
# --------------------------------------------------------------------------- #

def _feature_sizes():
    """256x256 输入、torchvision 风格 ResNet(stride-2 stem + maxpool) 的各阶段空间尺寸。"""
    try:
        from joda_al.data_loaders.classification.load_classification_dataset import set_feature_size
    except Exception:  # 单独导入本模块做测试时的兜底
        def set_feature_size(a, b, c):
            return {"Resnet18": a, "Resnet18T": b, "Resnet34": a, "Resnet34T": b,
                    "Resnet50": a, "Resnet50T": b, "Resnet18C": a, "Resnet18Cls": a}
    fs = [64, 32, 16, 8]
    return set_feature_size(fs, fs, fs)


def _get_seed(config) -> int:
    """从 JODA Config / ConfigMap / 普通对象 / dict 中稳健地取出 seed。"""
    for getter in (
        lambda: config.experiment_config["seed"],
        lambda: config.experiment_config.get("seed"),
        lambda: config["seed"],
        lambda: config.get("seed"),
    ):
        try:
            v = getter()
            if v is not None:
                return int(v)
        except Exception:
            continue
    return 0


def load_rxrx1(dataset: Dict, config, order: int = 1):
    """JODA `load_classification_dataset` 的 RxRx1 分支。

    返回:
        (training_pool, label_idx, unlabeled_idcs, validation_set, test_set,
         dataset_config, DatasetScenarioConverter())
    其中 label_idx / unlabeled_idcs 是 **training_pool 内部的位置**，
    与 cifar 分支语义一致（前 N 个位置为已标注）。
    """
    from joda_al.data_loaders.DatasetScenarioConverter import DatasetScenarioConverter

    name = dataset["name"]
    root = _resolve_data_dir(dataset["path"])
    seed = _get_seed(config)
    use_memmap = bool(dataset.get("use_memmap", True))

    df = pd.read_csv(root / "metadata.csv")

    # ---- 划分 ----
    ds_col, site = _SPLIT_SPEC["train"]
    train_mask = df["dataset"] == ds_col
    train_mask &= df["site"] == site
    df_train = df.iloc[np.where(train_mask.values)[0]].reset_index(drop=True)

    # ---- smoke 变体：缩小池子 + 缩小 val/test，便于在 CPU 上快速迭代 ----
    # 注意：smoke 的数字**不可**与完整实验比较，仅用于验证链路是否跑通。
    smoke = ("test" in name or "smoke" in name)
    if smoke:
        init_pos, rest_pos = build_stratified_order(df_train, n_per_class=1, seed=seed)
        rest_pos = list(rest_pos)[:2000]          # 仅保留 2000 张未标注用于快速验证
    else:
        init_pos, rest_pos = build_stratified_order(df_train, n_per_class=1, seed=seed)

    def _subsample(n, cap, seed_=0):
        """确定性等距子采样（保持划分内的原始顺序）。"""
        if not smoke or n <= cap:
            return list(range(n))
        stride = n / float(cap)
        return [min(int(i * stride), n - 1) for i in range(cap)]

    n_init = len(init_pos)
    perm = list(init_pos) + list(rest_pos)        # 初始标注集排到最前面

    n_val_total = int(((df["dataset"] == "val")).sum())
    n_test_total = int(((df["dataset"] == "test")).sum())
    val_order = _subsample(n_val_total, 1500) if smoke else None
    test_order = _subsample(n_test_total, 3000) if smoke else None

    print(f"[load_rxrx1] name={name} root={root}")
    print(f"[load_rxrx1] train 划分 {len(df_train)} 张 -> 初始标注 {n_init} 张(1/类, 跨实验轮转) "
          f"+ 未标注 {len(rest_pos)} 张 = 池 {len(perm)} 张")

    train_ds = RxRx1Dataset(root, "train", transform=build_eval_transform(),
                            order=perm, use_memmap=use_memmap, metadata=df)
    val_ds = RxRx1Dataset(root, "val", transform=build_eval_transform(),
                          order=val_order, use_memmap=use_memmap, metadata=df)
    test_ds = RxRx1Dataset(root, "test", transform=build_eval_transform(),
                           order=test_order, use_memmap=use_memmap, metadata=df)

    print(f"[load_rxrx1] val={len(val_ds)}  test(OOD)={len(test_ds)}  "
          f"memmap={'ON' if train_ds.cache_hit else 'OFF(直接解码)'}"
          + ("  [SMOKE: val/test 已子采样]" if smoke else ""))

    # 一致性自检：类别覆盖 + 真实标签范围
    lab = np.array(train_ds.targets)[:n_init]
    print(f"[load_rxrx1] 初始集覆盖 {len(np.unique(lab))}/{N_CLASSES} 类, "
          f"涉及 {df_train.iloc[init_pos]['experiment'].nunique()} 个实验")

    label_idx: List[int] = list(range(n_init))
    # ⚠️ 框架契约：`DatasetScenarioConverter.convert_task_to_pool_dataset` 执行
    #      unlabeled_idx = list(itertools.chain(*unlabeled_idcs))
    # 因此 unlabeled_idcs **必须是 list-of-lists**（每个元素可迭代）。
    # 若返回扁平 list[int]，`chain(*flat)` 会把 int 当可迭代对象，直接
    # 抛 TypeError: 'int' object is not iterable。
    # 这里用单元素嵌套，展平后得到一个扁平的 list[int] 供 random.sample 使用。
    # （与 cifar 分支的 "-ls" 变体写法一致）
    unlabeled_idcs: List[List[int]] = [list(range(n_init, len(perm)))]

    from joda_al.data_loaders.dataset_lib import PropertySubset

    # 与 cifar 分支保持一致的返回约定：返回**裸**数据集，
    # 由 load_classification_dataset() 统一套 TransformDataset(eval transform)。
    # 我们的 eval transform 注册为 None（见 load_classification_dataset 改动处），
    # 因此那一层是 passthrough，不会重复标准化。
    training_pool = PropertySubset(train_ds, list(range(len(perm))))

    dataset_config = {
        "num_classes": N_CLASSES,
        "feature_sizes": _feature_sizes(),
        "encoding_dimension": 32,
        "sample_size": (256, 256),
    }
    return (training_pool, label_idx, unlabeled_idcs, val_ds, test_ds,
            dataset_config, DatasetScenarioConverter())
