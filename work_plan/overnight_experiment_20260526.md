# Overnight Experiment Plan — 2026-05-26

## Context

Orbit Wars 项目经过白天的多轮实验（8 GPU 通宵修复、ACP 联赛、Selector 消融），积累了 328K 条专家轨迹和若干待解决问题。今晚通宵实验的目标是：修复 Selector V2、封装新资源智能体、训练 BC 模型、跑全量联赛排名，最大化实验产出。

**硬件**: 1x H100 80GB, 192 CPU cores, 1.8TB RAM

**时间**: 20:00 → 08:00 (12h)

**运行目录**: `runs/overnight_20260526_200000/`

## 四个阶段

```
20:00  Phase 1: 修复 + 封装 (1h, CPU)
21:00  ┌─ Phase 2: 全量联赛 (1.5h, CPU 8 workers) ─┐
21:00  └─ Phase 3: BC 训练 (5h, GPU) ───────────────┘  并行!
02:00  Phase 4: 评估 + Dashboard (2h, GPU+CPU)
04:00  Buffer / 重跑
08:00  结束
```

### Phase 1: 修复与封装 (20:00–21:00, 1h)

**1a. 修复 Selector V2** (`agents/selector_v2_agent.py`)

症状: ELO 955, vs heuristic/robust/selector 全 0%

根因分析: `_select_actions()` 中 shot validator 过于激进 + `combined < 0.2` 阈值太高, 6 个专家的所有动作被过滤掉, agent 返回空 moves

修复:
- 降低阈值 `0.2 → 0.05`
- 增加最低动作数保护: 过滤后动作数 < `ceil(n_planets/3)` 时，回退到 robust 专家原始输出
- 验证: 5 场 smoke test vs heuristic (winrate > 20% 即修复成功)

**1b. 封装 P0 资源为 Zoo Agent**（thin wrapper 模式）

| 资源 | Zoo 路径 | 签名 |
|------|----------|------|
| marco_dg_v3.py | `agents/zoo/marco_dg_v3_agent.py` | `agent(obs, config=None)` |
| launch_safety_heuristic.py | `agents/zoo/launch_safety_agent.py` | `agent(obs)` |
| v5_adaptive_rollout.py | `agents/zoo/v5_adaptive_agent.py` | `agent(obs)` |

rule_ml_hybrid_validator.py 有 base64 嵌入式权重，封装可能失败，若失败则跳过。

**1c. 创建联赛配置**

18 agent × 20 games/pair = 3060 场比赛，覆盖: 全部 Zoo（10个）+ selector v1/v2 + 7 个消融变体 + ppo + bc + random + baseline

写入 `configs/comprehensive_league.yaml`

### Phase 2: 全量联赛 (21:00–22:30, 1.5h, CPU)

与 Phase 3 **并行运行**（联赛用 CPU workers，BC 训练用 GPU，互不冲突）

创建 `scripts/run_single_league.sh`:
- 8 CPU workers 分片
- `CUDA_VISIBLE_DEVICES=""` 避免 GPU 占用
- 输出: `match_results.csv`, `elo_ratings.csv`, `winrate_matrix.csv`, `league_summary.md`

预计 ~1.1h (3060 场 ÷ 8 workers × ~10s/场)

### Phase 3: BC 训练 (21:00–02:00, 5h, GPU)

使用 328K 条 merged traces 训练 4 个 BC 变体:

| 变体 | 数据 | 样本量 | 预计耗时 |
|------|------|--------|----------|
| bc_full | 全部 traces | 328K | 2h |
| bc_heuristic | heuristic traces | 78K | 1h |
| bc_robust | robust traces | 91K | 1h |
| bc_selector | selector traces | 160K | 1.5h |

参数: epochs=30, batch=128, hidden=128, lr=1e-3, device=cuda

输出: `jobs/{variant}/bc_best.pt`, `bc_metrics.json`

### Phase 4: 评估 + Dashboard (02:00–04:00, 2h)

- 每个 BC 模型 vs 4 个对手（random, heuristic, robust, selector），20 场/对
- 收集 ELO 排名、胜率矩阵、BC 训练指标
- 生成 `overnight_summary.md` 汇总报告

## 输出清单

```
runs/overnight_20260526_200000/
├── league/
│   ├── match_results.csv       (3060+ 行)
│   ├── elo_ratings.csv         (18 agent 排名)
│   ├── winrate_matrix.csv      (18×18 矩阵)
│   └── league_summary.md
├── jobs/
│   ├── bc_full/bc_best.pt, bc_metrics.json
│   ├── bc_heuristic/bc_best.pt, bc_metrics.json
│   ├── bc_robust/bc_best.pt, bc_metrics.json
│   └── bc_selector/bc_best.pt, bc_metrics.json
├── eval/
│   └── {variant}/ vs 4 opponents
└── overnight_summary.md
```

## 应急预案

- **Phase 2 超时(>2h)**: 减少到 14 agent 或 10 games/pair
- **BC 训练 loss=Infinity**: 检查空 class，降低 `class_weight_scale`，或加 loss clamp
- **资源冲突**: Phase 2 league workers 已设 `CUDA_VISIBLE_DEVICES=""`，理论上 GPU/CPU 隔离
- **全部失败**: 至少完成 Phase 1 (修复 V2) + Phase 2 (联赛排名) = 核心知识收益

## 关键文件

| 文件 | 操作 |
|------|------|
| `agents/selector_v2_agent.py` | 编辑 — 修复投票阈值 |
| `agents/zoo/marco_dg_v3_agent.py` | 新建 — zoo wrapper |
| `agents/zoo/launch_safety_agent.py` | 新建 — zoo wrapper |
| `agents/zoo/v5_adaptive_agent.py` | 新建 — zoo wrapper |
| `configs/comprehensive_league.yaml` | 新建 — 18 agent 联赛配置 |
| `scripts/run_single_league.sh` | 新建 — 单 GPU 并联跑器 |
| `src/imitation/train_bc.py` | 可能编辑 — loss clamp fix |

## 验证步骤

1. Phase 1 后: import 所有新 agent，跑 V2 smoke test
2. Phase 2 后: 检查 `match_results.csv` 行数 ≥ 3060
3. Phase 3 后: `grep "Best val_acc" jobs/*/train.log`
4. Phase 4 后: 所有 eval summary 文件存在
