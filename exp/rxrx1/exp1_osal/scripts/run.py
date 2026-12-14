#!/usr/bin/env python
"""实验一（RxRx1-OSDAL）的统一启动脚本。

为什么需要一个脚本而不是手写 YAML
--------------------------------
1. **路径可移植**：配置里只写相对仓库根的路径，本脚本解析成绝对路径后再交给
   JODA（历史配置写死了某台机器的 `/home/yuxuan/...`，换机器即失效）。
2. **`ind_classes` 是派生的**：实验一的 InD 类有 696 个，写进 YAML 是一行巨型
   列表且容易与冻结的划分文件不一致。本脚本从 `data_config.split_file` 读出
   `class_roles.ind_original_class_ids` 自动生成，**保证与划分文件永远一致**。
3. **cwd 必须是 `JODA/`**：`torchResnet` 用 `load_state_dict_from_url(...,
   model_dir="../Model_Weights")` 这个**相对路径**找 ImageNet 权重，所以必须
   从 `JODA/` 目录启动。本脚本固定这一点。
4. 运行时把**解析后的完整配置**写进 `results/<tag>/config.resolved.yml`，
   保证「配置 → 结果」可追溯。

用法::

    # 冒烟（smoke 小划分 I=6/D=4 + 噪声 far-OOD，GPU 分钟级）
    python exp/rxrx1/exp1_osal/scripts/run.py --smoke --method Joda

    # 正式（696 类 OSDAL，9 cycle；far-OOD 由划分文件决定，见 protocols/p1b_filter_with_ood.md §2）
    python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --seed 0

    # 收敛验证（单 cycle 30 epoch，前置阶段③）
    python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --cycles 1 \
        --num-epochs 30 --tag exp1_joda_B60_conv30_s0

    # H1′ 对照臂（2x2 中另外两格）
    python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --no-filter
    python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --lambda-oe 0.0

    # 只看解析结果不执行
    python exp/rxrx1/exp1_osal/scripts/run.py --smoke --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
EXP_DIR = REPO_ROOT / "exp" / "rxrx1" / "exp1_osal"
JODA_DIR = REPO_ROOT / "JODA"
DATA_DIR = REPO_ROOT / "data" / "wilds" / "rxrx1_v1.0"

# 方法名 -> JODA 的 method_type（须与 Selection_Methods 注册表一致）
METHODS = {
    "Joda": "Joda",
    # JodaLite = JODA 去掉 NAC 特征增强，只保留 energy 排序 + Eq.(4) 类平衡。
    # 原因：NAC 依赖 get_layer_output_nac 的三处 CNN 假设（硬编码层名、
    # 只处理 4D 张量、sig_alpha 只认 cifar10/100/imagenet），在 ViT 上跑不通。
    # 详见 JODA/src/joda_al/Selection_Methods/Coverage_Based_Methods/energy_balance.py
    "JodaLite": "JodaLite",
    "Random": "Random",
    "Ent": "LogitEntropy",
    "Badge": "Badge",
    "CoreSet": "CoreSet",
    "LLoss": "lloss",
    "LfOSA": "LfOSA",
}


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="冒烟模式（smoke_s0 小划分）")
    mode.add_argument("--scheme", choices=["B60", "B50", "A60"],
                      help="正式实验的类别划分方案（对应 configs/splits/<scheme>_s<split-seed>.json）")
    ap.add_argument("--split-seed", type=int, default=0, help="划分文件的 seed 后缀（默认 0）")
    ap.add_argument("--method", default="Joda", choices=sorted(METHODS))
    ap.add_argument("--seed", type=int, default=0, help="JODA 运行 seed（选择/训练的 RNG）")
    ap.add_argument("--tag", default=None,
                    help="实验目录名；默认 exp1_<method>_<smoke|scheme>_s<seed>")
    ap.add_argument("--model", default="DinoV3B",
                    help="模型（默认 DinoV3B：冻结的 DINOv3 ViT-B/16 + 单层线性头）。"
                         "可选 DinoV3S / DinoV3L / Resnet50FL / Resnet18FL；"
                         "历史 ResNet18 结果用 --model Resnet18FL 复现。"
                         "换模型前先跑 scripts/check_model.py 自检")
    ap.add_argument("--freeze-backbone", dest="freeze_backbone", action="store_true",
                    default=True,
                    help="DINOv3 专用：冻结 ViT，只训线性头（默认开启）")
    ap.add_argument("--no-freeze-backbone", dest="freeze_backbone",
                    action="store_false",
                    help="DINOv3 专用：解冻 ViT 全量微调（代价极高，一般不用于 AL 循环）")
    ap.add_argument("--cycles", type=int, default=None)
    ap.add_argument("--query-size", type=int, default=None)
    ap.add_argument("--num-epochs", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--expanding-th", type=int, default=None, help="新类提升阈值 t_e")
    ap.add_argument("--eval-frequency", type=int, default=None,
                    help="每几个 epoch 评估一次（I/O 大户；正式默认 5）")
    ap.add_argument("--lambda-oe", type=float, default=0.5, dest="lambda_oe",
                    help="OE 损失权重；0.0 == 事后启发式过滤臂（protocols/p1b_filter_with_ood.md E1-2）")
    ap.add_argument("--no-filter", dest="apply_ood_filter", action="store_false", default=True,
                    help="关闭 OOD 过滤（protocols/p1b_filter_with_ood.md E1-3/E1-10 臂）")
    ap.add_argument("--no-balancing", dest="acl_balancing", action="store_false", default=True,
                    help="关闭 Eq.(4) 类平衡（E1-4 消融）")
    ap.add_argument("--eval-split", default="id_test", choices=["id_test", "ood_test"],
                    help="交给 JODA 的 test_set（另一份离线补算；实验一默认 id_test）")
    ap.add_argument("--memmap", default="auto", choices=["auto", "on", "off"],
                    help="memmap 预解码缓存策略（默认 auto；on=强制，缺缓存报错）")
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--verify-files", dest="verify_files", action="store_true", default=None,
                    help="校验所有图片文件存在（默认：冒烟开、正式关）")
    ap.add_argument("--no-verify-files", dest="verify_files", action="store_false")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--force", action="store_true",
                    help="目标实验目录已存在时，改名为 .bak-<时间戳> 后继续")
    ap.add_argument("--dry-run", action="store_true", help="只写出解析后的配置")
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# 配置构建
# --------------------------------------------------------------------------- #
def _model_tag(model: str) -> str:
    """模型名 -> 实验目录用的短标识（Resnet18FL -> r18fl，Resnet50FL -> r50fl）。

    为什么目录名必须带骨干：历史 tag（`exp1_<method>_b60_s<seed>`）不包含模型名，
    换骨干跑到同一个 tag 会覆盖/撞上旧结果（2026-10-20 已实际发生过：
    ResNet-50 的跑写进了 ResNet-18 的 tag）。
    """
    m = model.lower()
    if m.startswith("resnet"):
        return "r" + m[len("resnet"):]
    if m.startswith("dinov3"):
        # DinoV3B -> dv3b（保留尺寸字母，便于与 dv3s/dv3l 区分）
        return "d" + m[len("dino"):]
    return m


def build_config(args) -> dict:
    """组装完整的 JODA 配置（experiment_config + training_config）。"""
    if args.smoke:
        split_name = f"smoke_s{args.split_seed}"
        default_tag = f"exp1_{args.method.lower()}_smoke_{_model_tag(args.model)}_s{args.seed}"
    else:
        split_name = f"{args.scheme}_s{args.split_seed}"
        default_tag = (f"exp1_{args.method.lower()}_{args.scheme.lower()}_"
                       f"{_model_tag(args.model)}_s{args.seed}")
    split_file = EXP_DIR / "configs" / "splits" / f"{split_name}.json"
    if not split_file.is_file():
        raise FileNotFoundError(
            f"找不到划分文件 {split_file}\n"
            f"请先运行: python "
            f"{EXP_DIR.relative_to(REPO_ROOT)}/scripts/make_splits.py"
        )
    split = json.loads(split_file.read_text(encoding="utf-8"))
    ind_ids = split["class_roles"]["ind_original_class_ids"]
    disc_ids = split["class_roles"]["discovery_original_class_ids"]
    n_ind = len(ind_ids)
    if n_ind != int(split["meta"]["counts"]["I"]):
        raise ValueError("划分文件自相矛盾：I 与 ind_original_class_ids 长度不一致")
    l0 = int(split["meta"]["counts"]["L0"])
    far_spec = split.get("far_ood")

    # 冒烟 / 正式两档默认值（均可被 CLI 覆盖）
    if args.smoke:
        cycles = args.cycles if args.cycles is not None else 2
        query_size = args.query_size if args.query_size is not None else 200
        num_epochs = args.num_epochs if args.num_epochs is not None else 5
        num_workers = args.num_workers if args.num_workers is not None else 0
        batch_size = args.batch_size if args.batch_size is not None else 8
        expanding_th = args.expanding_th if args.expanding_th is not None else 2
        eval_frequency = args.eval_frequency if args.eval_frequency is not None else 1
        verify_files = True if args.verify_files is None else args.verify_files
    else:
        cycles = args.cycles if args.cycles is not None else 9
        query_size = args.query_size if args.query_size is not None else 1000
        num_epochs = args.num_epochs if args.num_epochs is not None else 100
        num_workers = args.num_workers if args.num_workers is not None else 8
        # batch 保持 32：
        #   1) 与已完成的 ResNet18 臂口径一致，便于对比（换模型时不应同时换 batch）；
        #   2) 本机 /dev/shm 已从 2 GB 变为 189 GB，旧的 SIGBUS 约束已不适用，
        #      但共享 GPU 上保守一些更安全（见 notes.md §2.26.2 与阶段报告）。
        batch_size = args.batch_size if args.batch_size is not None else 32
        expanding_th = args.expanding_th if args.expanding_th is not None else 5
        eval_frequency = args.eval_frequency if args.eval_frequency is not None else 5
        verify_files = False if args.verify_files is None else args.verify_files

    # 快速失败：batch_size > L0 会因 drop_last=True 产生 0 个 batch
    # → train_epoch 里 ZeroDivisionError（见 notes.md §2.23 第 1 条）
    if batch_size > l0:
        raise ValueError(
            f"batch_size={batch_size} > 初始标注集 L0={l0}：DataLoader 用了 "
            f"drop_last=True，会产生 0 个 batch 并触发 ZeroDivisionError。"
        )

    tag = args.tag or default_tag

    experiment_config = {
        # 注意："rxrx1-ta" 是**必需**的命名：dataset_comb_name 会拼成
        # "rxrx1-ta-ta"，再靠最长前缀匹配回落到 trans_map 里的 "rxrx1-ta"。
        "dataset": "rxrx1-ta",
        "dataset_path": str(DATA_DIR),
        "method_type": METHODS[args.method],
        "query_scenario": "Pool",
        "base": "Pool",
        "strategy": "retrain",
        "task": "classification",
        "engine": "pytorch",
        "static_configuration": "ta",
        "size": "full",
        "root_folder": str(EXP_DIR / "results"),
        "experiment_folder": tag,
        "cycles": cycles,
        "query_size": query_size,
        "is_percent": False,
        "overlap": 0,
        "over_selection": 2.0,
        "seed": args.seed,
        "verbosity": 3,          # >2 才会复制每轮 checkpoint，供离线补算指标
        "opensetmode": "All",
        "store_tsne": False,
        "store_image": False,
        "new_model_eval": False,
        # ★ OSDAL 场景（I + D + O 三族）。危险默认值必须显式覆盖：
        #   data_scenario 默认 "standard"；far_dataset 默认 "random"（会走 stock
        #   噪声分支往池里塞噪声）；expanding_th 默认 100（RxRx1 永远提不了类）。
        "data_scenario": "osal-extending",
        "ind_classes": list(range(n_ind)),   # 从划分文件派生；真实 sirna_id 在 split_file 里
        "near_classes": [],
        "far_classes": [-1],
        "far_dataset": "None",
        "expanding_th": expanding_th,
        "data_config": {
            "split_file": str(split_file),
            "image_root": str(DATA_DIR),
            "image_size": 256,
            "verify_files": verify_files,
            "use_memmap": args.memmap,
            "eval_split": args.eval_split,
        },
    }

    training_config = {
        # ★ 必须与 experiment_config 保持一致：真实派发读 experiment_config
        #（AbstractCycles.py:62、pytorch_engine.py:59/228），但写 arg_config.json
        # 时 training_config 的默认值 "lloss" 会遮蔽真值（见 exp2 notes §5.1）。
        "method_type": METHODS[args.method],
        "model": args.model,
        "model_configuration": {
            "do_ratio": 0.0,
            # DINOv3 专用：冻结 ViT backbone，只训练线性头。
            # 非 DINOv3 模型会忽略该键（工厂函数不接受它）。
            "freeze_backbone": bool(args.freeze_backbone),
        },
        "pretrained": bool(args.pretrained),
        "pretrained_backbone": False,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "optimizer": "Adam",
        "lr": 0.001,
        "wdcay": 0.00001,
        "momentum": 0.9,
        # 论文口径的 poly 衰减（JODA 的 PolyLR：max_iter 由引擎按
        # len(pool) x num_epochs 自动设置；实际每 epoch step 一次，衰减很缓）
        "scheduler": {"type": "poly"},
        "early_stopping": "val_acc",
        "patience": 5,
        "eval_frequencey": eval_frequency,
        "cls_weights": None,
        # OE：只作用于 label<0 的 far-OOD（triplet_mode=triplet）；
        # lambda_oe=0.0 时严格退化为 InD 上的纯 CE，且不会崩（见 notes.md §2.26.3）
        "loss_func": "OutlierExposure",
        "triplet_mode": "triplet",
        "lambda_oe": float(args.lambda_oe),
        "coverage_method": "DSC",
        "coverage_hyper": 0.75,
        "coverage_al": "incremental",
        "surprise_strategy": "surprise",
        "gain_mode": "energy",
        "use_pca": False,
        "seperator": "metric",
        "sep_metric": "energy",
        "acl_balancing": bool(args.acl_balancing),
        "apply_ood_filter": bool(args.apply_ood_filter),
        # 必须显式给出：get_layer_output_nac 只对 cifar10/cifar100/imagenet 有
        # 内置 sig_alpha，rxrx1-ta 会 UnboundLocalError。当前沿用 cifar100 那套，
        # **未经调优**（见 notes.md §2.24 N1）
        "sigmoids": {
            "AdaptiveAvgPool2d-1": 50,
            "Sequential-3": 10,
            "Sequential-2": 1,
            "Sequential-1": 0.005,
        },
        # 显式归位其余默认项，避免默认值意外生效
        "warm_up": False,
        "epoch_start": 0,
        "epoch_loss": 100,
        "train_loss": False,
        "head_loss_features": False,
        "train_loss_detached": False,
        "aux_loss": False,
        "softmax": False,
        "store_predictions": False,
        "ensemble": False,
        "load_from_checkpoint": "",
    }

    return {
        "experiment_config": experiment_config,
        "training_config": training_config,
        "_meta": {
            "method": args.method,
            "model": args.model,
            "tag": tag,
            "smoke": bool(args.smoke),
            "split_name": split_name,
            "n_ind_classes": n_ind,
            "n_disc_classes": len(disc_ids),
            "L0": l0,
            "far_ood": far_spec,
            "lambda_oe": float(args.lambda_oe),
            "apply_ood_filter": bool(args.apply_ood_filter),
            "acl_balancing": bool(args.acl_balancing),
            "memmap": args.memmap,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


def write_yaml(config: dict, path: Path) -> None:
    try:
        import yaml
    except ImportError:
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, allow_unicode=True, sort_keys=False, default_flow_style=False)


# --------------------------------------------------------------------------- #
# 启动
# --------------------------------------------------------------------------- #
def main() -> int:
    args = parse_args()
    config = build_config(args)
    meta = config["_meta"]
    tag = config["experiment_config"]["experiment_folder"]
    result_dir = Path(config["experiment_config"]["root_folder"]) / tag

    # 防重跑护栏：目录里只有 dry-run 留下的配置文件不算“跑过”；
    # 一旦有 stats / checkpoint / 场景状态，就必须显式处理，否则会撞上
    # JODA 的 '-failed' 改名坑（见 notes.md §2.23 第 2 条）。
    has_run_outputs = (
        (result_dir / "stats_file.csv").exists()
        or (result_dir / "scenario_state.json").exists()
        or any(result_dir.glob("checkpoint*.model"))
    )
    if has_run_outputs:
        if args.force:
            backup = result_dir.with_name(
                f"{tag}.bak-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            result_dir.rename(backup)
            print(f"[警告] 目标目录已存在，已改名备份: {backup.name}")
        else:
            print(f"[中止] 实验目录已存在且非空: {result_dir}\n"
                  f"        直接重跑会撞上 JODA 的 '-failed' 改名坑（见 notes.md §2.23 第 2 条）；\n"
                  f"        请删除该目录、换 --tag，或加 --force 备份后继续。")
            return 2

    resolved = result_dir / "config.resolved.yml"
    write_yaml(config, resolved)
    print(f"[配置] 写出 {resolved.relative_to(REPO_ROOT)}")
    print(f"       方法={meta['method']} 模型={meta['model']} 划分={meta['split_name']} "
          f"(I={meta['n_ind_classes']}, D={meta['n_disc_classes']}, L0={meta['L0']})")
    print(f"       cycles={config['experiment_config']['cycles']} "
          f"query={config['experiment_config']['query_size']} "
          f"epochs={config['training_config']['num_epochs']} "
          f"batch={config['training_config']['batch_size']} "
          f"workers={config['training_config']['num_workers']} "
          f"lambda_oe={meta['lambda_oe']} filter={meta['apply_ood_filter']}")
    print(f"       far-OOD={meta['far_ood']}  memmap={meta['memmap']}")

    if args.dry_run:
        print("[dry-run] 不执行。")
        return 0

    # JODA 的 CLI 入口读 YAML；用解析后的副本，保证与上面打印的完全一致
    cli_config = result_dir / "config.for_joda.yml"
    write_yaml({k: v for k, v in config.items() if k != "_meta"}, cli_config)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(JODA_DIR / "src")
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        sys.executable,
        str(JODA_DIR / "src" / "joda_al" / "start_active_learning.py"),
        "--config-path", str(cli_config),
    ]
    print(f"[执行] cwd={JODA_DIR}")
    proc = subprocess.run(cmd, cwd=str(JODA_DIR), env=env)
    print(f"[完成] exit={proc.returncode}  结果目录 {result_dir.relative_to(REPO_ROOT)}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
