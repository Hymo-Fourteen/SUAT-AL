#!/usr/bin/env python
"""实验二（跨批次域偏移纯 AL）的统一启动脚本。

为什么需要一个脚本而不是直接 `--config-path`
--------------------------------------------
1. **路径可移植**：配置里只写相对仓库根的路径，本脚本解析成绝对路径后再交给 JODA。
   （远程原始配置写的是某台机器的 `/home/yuxuan/...`，换机器就会失效。）
2. **`ind_classes` 是派生的**：实验二的 InD 类有 1,139 个，写进 YAML 会变成一行巨型
   列表且容易与冻结的划分文件不一致。本脚本从 `data_config.split_file` 读出
   `class_roles.ind_original_class_ids` 自动生成，**保证与划分文件永远一致**。
3. **cwd 必须是 `JODA/`**：`torchResnet` 用 `load_state_dict_from_url(..., 
   model_dir="../Model_Weights")` 这个**相对路径**找 ImageNet 权重，所以必须从
   `JODA/` 目录启动。本脚本固定这一点。
4. 运行时把**解析后的完整配置**写进 `results/<tag>/config.resolved.yml`，
   保证「配置 → 结果」可追溯。

用法::

    # 冒烟（24 类纯 InD，CPU 分钟级）
    python exp/rxrx1/exp2_domain_shift/scripts/run.py --smoke --method Random

    # 正式（1139 类，3 seeds）
    for s in 0 1 2; do
      python exp/rxrx1/exp2_domain_shift/scripts/run.py --method Random --seed $s
    done

    # 只看解析结果不执行
    python exp/rxrx1/exp2_domain_shift/scripts/run.py --method Random --dry-run
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
EXP_DIR = REPO_ROOT / "exp" / "rxrx1" / "exp2_domain_shift"
JODA_DIR = REPO_ROOT / "JODA"
DATA_DIR = REPO_ROOT / "data" / "wilds" / "rxrx1_v1.0"

# 方法名 -> JODA 的 method_type（须与 Selection_Methods 注册表一致）
METHODS = {
    "Random": "Random",
    "Ent": "LogitEntropy",
    "Joda": "Joda",
    "Badge": "Badge",
    "CoreSet": "CoreSet",
    "LLoss": "lloss",
    "LfOSA": "LfOSA",
}


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--method", default="Random", choices=sorted(METHODS),
                    help="AL 方法（默认 Random：本实验的基线）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None,
                    help="实验目录名；默认 exp2_<method>_<smoke|main>_s<seed>")
    ap.add_argument("--smoke", action="store_true", help="用纯 InD 冒烟划分")
    ap.add_argument("--model", default="Resnet18FL",
                    help="模型（默认 Resnet18FL：单层线性头，见 notes.md §收敛缺陷）")
    ap.add_argument("--cycles", type=int, default=None)
    ap.add_argument("--query-size", type=int, default=None)
    ap.add_argument("--num-epochs", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dry-run", action="store_true", help="只写出解析后的配置")
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# 配置构建
# --------------------------------------------------------------------------- #
def build_config(args) -> dict:
    """组装完整的 JODA 配置（experiment_config + training_config）。"""
    split_name = f"pure_smoke_s{args.seed}" if args.smoke else f"pure_s{args.seed}"
    split_file = EXP_DIR / "configs" / "splits" / f"{split_name}.json"
    if not split_file.is_file():
        raise FileNotFoundError(
            f"找不到划分文件 {split_file}\n"
            f"请先运行: python "
            f"{EXP_DIR.relative_to(REPO_ROOT)}/scripts/make_splits_exp2.py"
        )
    split = json.loads(split_file.read_text(encoding="utf-8"))
    ind_ids = split["class_roles"]["ind_original_class_ids"]
    n_ind = len(ind_ids)
    if n_ind != int(split["meta"]["counts"]["I"]):
        raise ValueError("划分文件自相矛盾：I 与 ind_original_class_ids 长度不一致")

    # 冒烟参数
    if args.smoke:
        cycles = args.cycles if args.cycles is not None else 2
        query_size = args.query_size if args.query_size is not None else 120
        num_epochs = args.num_epochs if args.num_epochs is not None else 3
        num_workers = args.num_workers if args.num_workers is not None else 0
        batch_size = 16
        eval_frequency = 1
    else:
        cycles = args.cycles if args.cycles is not None else 9
        query_size = args.query_size if args.query_size is not None else n_ind
        num_epochs = args.num_epochs if args.num_epochs is not None else 30
        num_workers = args.num_workers if args.num_workers is not None else 8
        # ★ batch 必须 <=32：本机 /dev/shm 仅 2.0 GB，worker 经共享内存传 batch。
        #   batch=64 时 训练+验证 两个 loader 峰值 ≈1.6 GB，几轮后耗尽 → SIGBUS。
        #   32 时 ≈0.8 GB，实测可稳定跑完（见 notes.md §5 第 11 条）。
        batch_size = 32
        eval_frequency = 5

    tag = args.tag or f"exp2_{args.method.lower()}_{'smoke' if args.smoke else 'main'}_s{args.seed}"

    experiment_config = {
        # 注意："rxrx1-ta" 是**必需**的命名：dataset_comb_name 会拼成
        # "rxrx1-ta-ta"，靠最长前缀匹配命中 trans_map 里的 "rxrx1-ta"。
        # 用裸 "rxrx1" 会拼成 "rxrx1-standard"，匹配不到任何变换。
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
        "over_selection": 1.0,
        "seed": args.seed,
        "verbosity": 3,          # >2 才会复制每轮 checkpoint，供离线补算指标
        "opensetmode": "InD",
        # ★ 纯 AL：不构造 near/far，过滤器自动跳过（见 design.md §3.2）
        "data_scenario": "standard",
        "ind_classes": list(range(n_ind)),   # 从划分文件派生
        "near_classes": [],
        "far_classes": [],                   # 无 far-OOD；loader 允许 []
        "expanding_th": 100,
        "store_tsne": False,
        "store_image": False,
        "plot_ind_ood": False,
        "new_model_eval": False,
        "data_config": {
            "split_file": str(split_file),
            "image_root": str(DATA_DIR),
            "image_size": 256,
            "verify_files": False,
            # ★ 实验二主指标 acc_ood 用 ood_test；id_test 由离线评测补算
            "eval_split": "ood_test",
        },
    }

    training_config = {
        # ★ 必须与 experiment_config 保持一致：
        #   真实派发读 experiment_config["method_type"]（AbstractCycles.py:62、
        #   pytorch_engine.py:59/228），但训练循环会把两张表合并成 full_config
        #   （start_active_learning.py:59-60）并写进 arg_config.json —— 而
        #   training_config.method_type 的默认值是 "lloss"，会遮蔽正确值，
        #   导致结果被误记为 lloss 方法。两处都写死即可。
        "method_type": METHODS[args.method],
        "model": args.model,
        "pretrained": bool(args.pretrained),
        "pretrained_backbone": False,
        "model_configuration": {},
        "loss_func": "CrossEntropy",
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "optimizer": "Adam",
        "lr": 0.001,
        "wdcay": 0.00001,
        "momentum": 0.9,
        "scheduler": {"type": "MultiStep", "gamma": 0.1},
        # MultiStep 每 epoch step 一次；按 num_epochs 的 60% / 87% 设拐点
        "milestones": sorted({max(1, int(num_epochs * 0.6)),
                              max(2, int(num_epochs * 0.87))}),
        # 禁用早停 -> 固定 epoch，保证各方法/各轮训练量一致，曲线可比
        # （EARLY_STOPPING_METRICS 不含 "none"）
        "early_stopping": "none",
        "patience": 100,
        "eval_frequencey": eval_frequency,
        "cls_weights": None,
        # 纯 AL 用不到 OSDAL 的组件，显式归位以免默认值意外生效
        "apply_ood_filter": False,
        "acl_balancing": True,
        "triplet_mode": "off",
        "lambda_oe": 0.5,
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
            "smoke": bool(args.smoke),
            "split_name": split_name,
            "n_ind_classes": n_ind,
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
    tag = config["experiment_config"]["experiment_folder"]
    result_dir = Path(config["experiment_config"]["root_folder"]) / tag

    resolved = result_dir / "config.resolved.yml"
    write_yaml(config, resolved)
    print(f"[配置] 写出 {resolved.relative_to(REPO_ROOT)}")
    print(f"       方法={args.method}  模型={args.model}  划分={config['_meta']['split_name']}")
    print(f"       InD 类={config['_meta']['n_ind_classes']}  cycles={config['experiment_config']['cycles']}  "
          f"query={config['experiment_config']['query_size']}  epochs={config['training_config']['num_epochs']}")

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

    # 注：本机 /dev/shm 只有 2.0 GB，而 DataLoader worker 靠它把 batch 传给主进程
    # （batch=64 时 3x256x256 float32 = 786 KB/样本 → 64x768KB ≈ 50 MB/批，
    #  workers=8 x prefetch 2 = 786 MB/loader；训练与验证两个 loader 同时活着
    #  ≈ 1.6 GB，几轮后耗尽 → worker 被 SIGBUS 杀死）。
    # 不能改用 torch 的 file_system 共享策略：它把共享张量写到根目录下的
    # /torch_<pid>_* 文件，而容器里 / 不可写。
    # ⇒ 只能用 batch_size 把占用降到安全区间（见 build_config 的 batch_size 注释）。

    cmd = [
        sys.executable,
        str(JODA_DIR / "src" / "joda_al" / "start_active_learning.py"),
        "--config-path", str(cli_config),
    ]
    print(f"[执行] cwd={JODA_DIR}  {' '.join(cmd[:2] + ['...'])}")
    proc = subprocess.run(cmd, cwd=str(JODA_DIR), env=env)
    print(f"[完成] exit={proc.returncode}  结果目录 {result_dir.relative_to(REPO_ROOT)}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
