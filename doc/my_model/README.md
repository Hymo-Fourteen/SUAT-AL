# 自研主动学习框架 · 理论文档

本目录存放**自研框架**（区别于 JODA 等外部方法）的设计记录与理论推导。

## 目录结构

```
doc/my_model/
├── README.md                    ← 本文件
└── support_region/              ← 框架：「特征空间正负支持域 + 健康度 + 重建」
    ├── 01_setup.md              ← 问题设定、三层结构、符号
    ├── 02_definitions.md        ← 核心对象（θ, P, N, Th, τ, Φ）的定义
    ├── 03_derivations.md        ← 理论推导（命题 1–9）
    ├── 04_healthiness.md        ← 健康度、两种策略、重建
    ├── 05_expansion.md          ← 支持域扩张如何驱动查询（含 Th 探索）
    └── 06_open_questions.md     ← 未闭合的问题 / 待拍板的分歧
```

## 阅读顺序

1. [`01_setup.md`](support_region/01_setup.md)
2. [`02_definitions.md`](support_region/02_definitions.md)
3. [`03_derivations.md`](support_region/03_derivations.md) ← **理论部分**
4. [`04_healthiness.md`](support_region/04_healthiness.md)
5. [`05_expansion.md`](support_region/05_expansion.md)
6. [`06_open_questions.md`](support_region/06_open_questions.md)

## 内容标签（**必须遵守**）

框架还在设计当中，本目录同时存放已定与未定的内容。每一条都标了来源：

| 标签 | 含义 |
|---|---|
| 【定义】 | 用户明确给出、可作为推导前提 |
| 【推导】 | 由定义推出的结论（附证明） |
| 【提案】 | 为补齐推导而提出的候选形式化，**尚未经用户确认** |
| 【待定】 | 尚未决定，汇总在 `06_open_questions.md` |

> **不要把【提案】【待定】的内容当作结论引用。**

## 来源

- 框架提出：用户（2026-12-02 交接说明；2026-12-03 补充解释）
- 原始记录：
  - [`doc/devlog/2026-12-06/2026-12-03_交接文档理解与待确认.md`](../devlog/2026-12-06/2026-12-03_交接文档理解与待确认.md)
  - [`doc/devlog/2026-12-06/2026-12-03.md`](../devlog/2026-12-06/2026-12-03.md) §阶段二
- 整理：2026-12-14

## 与其他文档的关系

| 文档 | 关系 |
|---|---|
| `exp/rxrx1/baseline/` | 本框架的**对照基线**（JodaLite / Random） |
| `exp/rxrx1/baseline/METRICS.md` | 指标口径（框架的指标**尚未定义**，见 06） |
| `doc/devlog/` | 时间线与决策脉络 |
