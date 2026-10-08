# exp2 · 配置目录说明

## 目录内容

```
configs/
├── README.md          # 本文件
└── splits/            # ★ 冻结的划分文件（纳入版本控制）
    ├── pure_s0.json       # 方案 pure，seed 0   —— 正式实验
    ├── pure_s1.json       # 方案 pure，seed 1
    ├── pure_s2.json       # 方案 pure，seed 2
    └── pure_smoke_s0.json # 方案 pure_smoke     —— CPU 冒烟
```

## 为什么没有 `*.yml` 运行配置

实验二的完整运行配置由 `scripts/run.py` **程序化生成**，而不是手写 YAML：

| 原因 | 说明 |
|---|---|
| `ind_classes` 是派生的 | 实验二的 InD 类有 **1,139** 个，写进 YAML 是一行巨型列表，且容易与冻结的划分文件不一致。`run.py` 直接从 `splits/*.json` 的 `class_roles` 读取并注入 |
| 路径要跨机器可移植 | 写死绝对路径（如 `/home/yuxuan/...`）换机器就失效。`run.py` 以**仓库根**为基准解析 |
| 可追溯 | 每次运行把**解析后的完整配置**写到 `results/<tag>/config.resolved.yml`，与结果同目录、一一对应 |

## 常用命令

```bash
# 生成/重生成划分（改了划分就等于换了实验设定，正式实验后不应再动）
python exp/rxrx1/exp2_domain_shift/scripts/make_splits_exp2.py

# 冒烟（24 类纯 InD，GPU 约 1 分钟）
python exp/rxrx1/exp2_domain_shift/scripts/run.py --smoke --method Random

# 正式（1139 类，3 seeds）
for s in 0 1 2; do
  python exp/rxrx1/exp2_domain_shift/scripts/run.py --method Random --seed $s
done

# 只解析配置不执行
python exp/rxrx1/exp2_domain_shift/scripts/run.py --method Random --dry-run

# 离线补算 acc_id / gen_gap / worst_celltype
python exp/rxrx1/common/eval_offline.py \
    --glob 'exp/rxrx1/exp2_domain_shift/results/exp2_random_main_s*' \
    --out exp/rxrx1/exp2_domain_shift/results/_offline
```

## 划分文件字段速查

| 字段 | 含义 |
|---|---|
| `meta.name` | 划分名（`pure_s0` 等），写进 `dataset_config.split_name` 便于追溯 |
| `meta.counts.L0` | 初始标注集大小 = `initial_per_class × I` |
| `meta.counts.pool_images` | 池规模 |
| `class_roles.ind_original_class_ids` | **InD 的真实 sirna_id**（实验二 = 全部 1,139 个）|
| `class_roles.discovery_original_class_ids` | Discovery 类（实验二为 **空**）|
| `initial_labeled` | 类 id → 该类初始标注样本的相对路径（**确定性**，与全局 RNG 无关）|
| `far_ood` | far-OOD 描述（实验二为 `null`）|

> ⚠️ **不要手改划分文件。** 它们由 `make_splits_exp2.py` 确定性生成；
> 手改会破坏「配置 → 结果」的可追溯性，也会让已跑完的实验失去可比性。
> 需要新设定时请新增一份方案，而不是改旧的。
