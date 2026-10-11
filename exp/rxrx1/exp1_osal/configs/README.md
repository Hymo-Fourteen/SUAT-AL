# exp1 · 配置目录说明

## 目录内容

```
configs/
├── README.md          # 本文件
└── splits/            # ★ 冻结的划分文件（纳入版本控制）
    ├── smoke_s0.json      # 冒烟方案（I=6 / D=4 + 噪声 far-OOD 200 张）
    ├── B60_s0.json        # 主方案 B：控制类 + treatment 60% → I=696 / D=443
    ├── B50_s0.json        # 并列主方案：        控制类 + treatment 50% → I=585 / D=554
    └── A60_s0.json        # 对照方案 A（论文式连续 60%）      → I=683 / D=456
```

## 为什么没有 `*.yml` 运行配置

实验一的完整运行配置由 `scripts/run.py` **程序化生成**
（2026-10-09 起；原 `exp1_smoke.yml` 已废弃并移除，改由 run.py 统一构建）：

| 原因 | 说明 |
|---|---|
| `ind_classes` 是派生的 | InD 类有 696 个；`run.py` 从 `splits/*.json` 的 `class_roles` 读取并注入，保证与冻结划分永远一致 |
| 路径要跨机器可移植 | 历史配置写死 `/home/yuxuan/...`（另一台机器）；`run.py` 以**仓库根**为基准解析 |
| 可追溯 | 每次运行把**解析后的完整配置**写到 `results/<tag>/config.resolved.yml`，与结果同目录一一对应 |
| 危险默认值集中覆盖 | `data_scenario`、`far_dataset`、`expanding_th`、`sigmoids`、`method_type` 等必须显式给出的键，集中在 run.py 一处，不易漏配 |

## 常用命令

```bash
# 冒烟（I=6/D=4，GPU 分钟级）
python exp/rxrx1/exp1_osal/scripts/run.py --smoke --method Joda

# 正式（主方案 B60，9 cycle；far-OOD 由划分文件决定，见 protocol §3.3）
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --seed 0

# H1′ 对照臂（2x2 的另外几格）
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --no-filter      # 关闭过滤
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --lambda-oe 0.0  # 关闭 OE（事后启发式过滤臂）
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --no-balancing   # 关闭 Eq.(4) 类平衡

# 只解析配置不执行
python exp/rxrx1/exp1_osal/scripts/run.py --scheme B60 --dry-run

# 离线补算 ood_test / gen_gap / worst_celltype（checkpoint 由 verbosity>2 保留）
python exp/rxrx1/common/eval_offline.py \
    --glob 'exp/rxrx1/exp1_osal/results/exp1_joda_B60_s*' \
    --out exp/rxrx1/exp1_osal/results/_offline
```

## 划分文件字段速查

| 字段 | 含义 |
|---|---|
| `meta.name` | 划分名（`B60_s0` 等），写进 `dataset_config.split_name` 便于追溯 |
| `meta.counts.I / D` | InD / Discovery 类数 |
| `meta.counts.L0` | 初始标注集大小 = `initial_per_class × I` |
| `class_roles.ind_original_class_ids` | **InD 的真实 sirna_id**（B 族 = 31 控制类 + treatment 前 60%） |
| `class_roles.discovery_original_class_ids` | Discovery 类（真实 sirna_id） |
| `initial_labeled` | 类 id → 该类初始标注样本的相对路径（**确定性**，与全局 RNG 无关） |
| `far_ood` | far-OOD 描述；B/A 族当前为 `null`（等 §3.3 预检选出 O 后用 `make_splits.py --far-ood dir ...` 重生成） |

> ⚠️ **不要手改划分文件。** 它们由 `make_splits.py` 确定性生成；
> 手改会破坏「配置 → 结果」的可追溯性，也会让已跑完的实验失去可比性。
> 需要新设定时请新增一份方案，而不是改旧的。
