# Orbit Wars — 星际争霸 Kaggle 竞赛项目

基于 Kaggle Orbit Wars 竞赛的强化学习与多智能体博弈系统。项目经过多轮社区资源收割、智能体封装、联赛评估和训练管线建设，已经形成了一套完整的研发基础设施。

---

## 目录结构

```
orbit_wars/
├── agents/              # 智能体实现（21个自有 + 10个 zoo）
│   └── zoo/             #   从 Kaggle 社区提取的高分智能体
├── src/                 # 核心 Python 源码
│   ├── rl/              #   PPO 强化学习训练管线
│   ├── league/          #   联赛运行器（Round-Robin + ELO）
│   ├── imitation/       #   行为克隆（BC）训练管线
│   ├── selector/        #   Shot 验证器
│   ├── traces/          #   专家轨迹录制与分析
│   └── from_notebooks/  #   从 Kaggle notebook 提取的脚本
│       ├── agent_zoo/
│       ├── resource_harvest/
│       ├── resource_harvest_extra/
│       └── replay_mining/
├── configs/             # 联赛配置 YAML
├── scripts/             # 自动化脚本（25个）
├── notebooks/           # Kaggle 原始 notebook（14个）
│   ├── agent_zoo/
│   ├── resource_harvest/
│   ├── resource_harvest_extra/
│   ├── replay_mining/
│   └── tools/
├── docs/                # 项目文档（18个）
├── data/                # 竞赛数据、专家轨迹
│   └── traces/
├── checkpoints/         # 训练好的模型权重
│   ├── bc/              #   BC 模型
│   └── orbit_wars_ppo/  #   PPO 模型
├── runs/                # 实验输出
│   ├── single_gpu_sprint_20260525_141558/
│   ├── overnight_8gpu_selector_20260526_024716/  ← 已修复聚合
│   ├── resource_integration_20260526_070352/
│   ├── acp_leagues_20260526_101630/              ← 3 次迭代
│   ├── acp_leagues_20260526_105758/
│   └── acp_leagues_20260526_115800/              ← 最终版
├── results/             # 评估结果（联赛、诊断、BC 评估）
├── replays/             # 游戏回放 JSON
├── logs/                # 运行日志
├── submissions/         # Kaggle 提交占位
└── .kaggle/             # Kaggle API 凭证
```

---

## 智能体清单

### 自有智能体（21个）

| 智能体 | 文件 | 类型 | 说明 |
|--------|------|------|------|
| **selector_v2** | `selector_v2_agent.py` | 选择器 | ~~多专家投票选择器 v2~~ **已损坏**（ELO 955，vs heuristic 0%） |
| **ppo** | `ppo_agent.py` | PPO-RL | 强化学习训练的神经网络 |
| **ppo_sprint** | `ppo_sprint_agent.py` | PPO-RL | 轻量 PPO（sprint 用） |
| **ppo_expert_selector** | `ppo_expert_selector_agent.py` | PPO-RL | 专家识别 PPO（含 checkpoint 评估框架） |
| **bc** | `bc_agent.py` | 行为克隆 | 从专家轨迹训练 |
| **bc_heuristic** | `bc_heuristic_agent.py` | BC混合 | BC + heuristic 回退 |
| **bc_robust** | `bc_robust_agent.py` | BC混合 | BC + robust 回退 |
| **bc_top2** | `bc_top2_agent.py` | BC混合 | top-2 专家 BC |
| **bc_top3** | `bc_top3_agent.py` | BC混合 | top-3 专家 BC |
| **selector** | `selector_agent.py` | 选择器 | 原始选择器（v1，ELO 1358） |
| **selector_variants** | `selector_variants.py` | 选择器 | 选择器变体工厂 |
| **selector_full** | `selector_full.py` | 消融 | 全专家选择器（ELO 1372） |
| **selector_heuristic_only** | `selector_heuristic_only.py` | 消融 | 仅 heuristic（ELO 1392，消融最优） |
| **selector_robust_only** | `selector_robust_only.py` | 消融 | 仅 robust（ELO 1380） |
| **selector_no_heuristic** | `selector_no_heuristic.py` | 消融 | 去掉 heuristic（ELO 1264） |
| **selector_no_robust** | `selector_no_robust.py` | 消融 | 去掉 robust（ELO 1197，消融最差） |
| **selector_no_ow_proto** | `selector_no_ow_proto.py` | 消融 | 去掉 ow_proto（ELO 1305） |
| **selector_robust_heuristic_only** | `selector_robust_heuristic_only.py` | 消融 | 仅 robust+heuristic（ELO 1312） |
| **structured_baseline** | `structured_baseline_agent.py` | 启发式 | 手工规则基线 |
| **random** | `random_agent.py` | 基线 | 随机智能体 |

### Agent Zoo — 社区高分智能体（10个）

| 智能体 | 来源 | ELO | 胜率 | 说明 |
|--------|------|-----|------|------|
| **lb1224_agent** | scenerysunfireink | 1492 | 78% | **新晋榜首**，超越所有原有 agent |
| **heuristic_agent** | zacharymaronek | 1465 | 79% | 原榜首，稳定强势 |
| **robust_agent** | yusufmurtaza01 | 1454 | 69% | 稳健选手 |
| **ow_proto_agent** | djenkivanov | 1360 | 59% | 中等水平，非法动作较多 |
| **v25_agent** | mohit98765 | 1072 | 33% | 弱于预期 |
| **tactical_fleet** | avikdas567 | 844 | 1.2% | **极弱**，几乎不赢 |
| **structured_public** | pilkwang | 1179 | 48% | 旧评测 |
| **domination_agent** | amanatar | 1039 | 16% | 旧评测 |
| **omega_agent** | beraterolelk | — | 待评估 | 未跑联赛 |

> ELO 来自 Selector V2 League（20 games/pair, 720 场）。lb1224 是新晋最强 agent。

### 已收割但未封装的资源（10个）

位于 `src/from_notebooks/resource_harvest_extra/`，分析报告见 `docs/public_resource_audit_report.md`。

| P0 — 立即利用 | 亮点 |
|----------------|------|
| `rule_ml_hybrid_validator.py` | MLP shot validator（24维特征 + 3层MLP） |
| `marco_dg_v3.py` | Beam search + chain value，v4 基础设施的祖先 |
| `launch_safety_heuristic.py` | 最佳 NumPy 物理库（轨道预测 + 太阳碰撞检测） |

| P1 — 封装进 Zoo | 亮点 |
|------------------|------|
| `v5_adaptive_rollout.py` | Rollout-based 自适应计划选择 |
| `lb1200_ppo_strategy.py` | 声称 LB 1200（注意：名不副实，无 PPO） |
| `ffa_mode_aware_strategist.py` | 最佳 4-player FFA 调优 |

---

## 核心管线

### 1. PPO 强化学习管线 (`src/rl/`)

```
python -m src.rl.train \
  --opponent structured_baseline \
  --total_steps 1000000 \
  --checkpoint_every 100 \
  --eval_every 50
```

- 支持多种对手（random, structured_baseline, heuristic, robust）
- 专家识别模式（`train_expert_id_ppo.py`）
- 策略诊断工具（动作分布、无效率、回退统计）
- 3层 MLP 策略网络，特征提取器 `features.py`

### 2. 行为克隆管线 (`src/imitation/`)

```
# Step 1: 录制专家轨迹
bash scripts/10_record_expert_traces.sh

# Step 2: 训练 BC
bash scripts/12_train_bc_smoke.sh

# Step 3: 评估
bash scripts/13_eval_bc_agent.sh
```

- 支持多专家源（heuristic, robust, top2, top3）
- 轨迹存储为 JSONL 格式（每步一个 transition）
- BC 模型可用于 selector v2 的顾问池

### 3. 联赛系统 (`src/league/`)

```
# 快速验证
LEAGUE_CONFIG=configs/agent_league_tiny.yaml bash scripts/09_run_agent_league.sh

# 标准评估
LEAGUE_CONFIG=configs/agent_league_full.yaml bash scripts/09_run_agent_league.sh
```

- Round-Robin 循环赛制
- ELO 评分、胜率矩阵、头对头统计
- Safe Wrapper 自动处理非法动作（ow_proto_agent 平均 ~144 次/局）
- 支持 8 GPU 并行联赛（`run_leagues_acp.sh`）
- 断点续跑（按 `(agent_a, agent_b, seed)` 去重）

### 4. Shot 验证器 (`src/selector/`)

- 验证动作合法性（星球归属、船只数量）
- 可以通过 ML validator 扩展（待从 `resource_harvest_extra` 集成）

---

## 竞赛配置

| 配置 | Agent 数 | Games/Pair | 总比赛 | 用途 |
|------|----------|------------|--------|------|
| `agent_league_tiny.yaml` | 4 | 2 | 12 | 秒级诊断 |
| `agent_league_small.yaml` | 6 | 5 | 75 | 验收测试 |
| `agent_league_full.yaml` | 8 | 20 | 560 | 生产级联赛 |
| `selector_v2_league.yaml` | 8 | 20 | 560 | selector v1 vs v2 对比 |
| `resource_integration_league.yaml` | 8 | 10 | 280 | 新资源 agent 排名 |

---

## 脚本索引

| 编号 | 脚本 | 功能 |
|------|------|------|
| 01 | `01_run_smoke_test.sh` | 环境基础冒烟测试 |
| 02 | `02_run_baseline_match.sh` | 基线 vs random 对局 |
| 03 | `03_train_ppo_smoke.sh` | PPO 训练冒烟（50步） |
| 04 | `04_eval_rl_agent.sh` | PPO agent 评估 |
| 05 | `05_diagnose_ppo_policy.sh` | PPO 策略诊断 |
| 08 | `08_smoke_test_agent_zoo.sh` | Zoo agent 冒烟测试 |
| 09 | `09_run_agent_league.sh` | 联赛运行 |
| 10 | `10_record_expert_traces.sh` | 录制专家轨迹 |
| 11 | `11_analyze_expert_traces.sh` | 分析专家轨迹 |
| 12 | `12_train_bc_smoke.sh` | BC 训练冒烟 |
| 13 | `13_eval_bc_agent.sh` | BC agent 评估 |
| 16 | `16_record_top_expert_traces_single_gpu.sh` | 录制 top 专家轨迹 |
| 17 | `17_merge_single_gpu_sprint_traces.sh` | 合并专家轨迹 |
| 18 | `18_train_single_gpu_sprint_models.sh` | 单 GPU sprint 训练 |
| 19 | `19_eval_single_gpu_sprint_league.sh` | Sprint 联赛评估 |
| 20 | `20_generate_single_gpu_sprint_visualizations.sh` | 生成可视化 |
| 21 | `21_smoke_test_bc_agents.sh` | BC agent 冒烟测试 |
| 24 | `24_overnight_8gpu_selector_sweep.sh` | 8 GPU 通宵实验 |
| 25 | `25_smoke_test_new_resources.sh` | 新收割 agent 冒烟 |
| 27 | `27_eval_ppo_expert_checkpoints.sh` | PPO Expert-ID checkpoint 评估 |
| — | `run_leagues_acp.sh` | 8 GPU 并行联赛 |
| — | `24a_selector_threshold_search.py` | Selector 阈值搜索 |
| — | `24b_overnight_aggregation.py` | 通宵实验聚合面板 |
| — | `merge_league_results.py` | 合并并行联赛结果 |

---

## 文档索引

### 核心报告

| 文件 | 内容 |
|------|------|
| `agent_zoo_report.md` | Agent Zoo 6 agent ELO 排名、联赛结果 |
| `resource_harvest_report.md` | 第一批 8 个 Kaggle kernel 的系统分析 |
| `public_resource_audit_report.md` | 第二批 11 个资源的审计和优先级表 |
| `replay_resource_report.md` | Replay 数据集的 schema、覆盖面和适用性 |
| `single_gpu_sprint_report.md` | 单 GPU sprint 结果和可视化 |

### 专项报告

| 文件 | 内容 |
|------|------|
| `ppo_diagnostics_report.md` | PPO 策略诊断（动作分布、无效率） |
| `league_runner_report.md` | 联赛运行器架构和结果 |
| `expert_trace_and_bc_plan.md` | 专家轨迹录制和 BC 训练方案 |
| `ml_validator_integration_notes.md` | ML 验证器集成方案 |
| `resource_integration_report.md` | 资源收割后集成到 Zoo 的方案 |
| `overnight_result_repair_report.md` | 通宵实验修复报告（Bug 分析 + 离线聚合） |

### 分阶段分析

| 文件 | 内容 |
|------|------|
| `resource_harvest_1_2.md` | v25 & v22 详细分析 |
| `resource_harvest_3_4.md` | lb-1224 详细分析 |
| `resource_harvest_5_6.md` | ML validator & tactical fleet 详细分析 |
| `resource_harvest_7_8.md` | imitation & visualizer 详细分析 |

---

## 环境

- **Conda 环境:** `cci_env`（路径：`/mnt/afs/conda_envs/cci_env/`）
- **Python:** 3.12
- **深度学习:** PyTorch（PPO/BC 训练）
- **竞赛引擎:** `kaggle-environments`
- **Kaggle CLI:** `/mnt/afs/conda_envs/cci_env/bin/kaggle`
- **凭证:** `.kaggle/access_token`，软链到 `~/.kaggle/`

### 激活环境

```bash
conda activate /mnt/afs/conda_envs/cci_env
# 或
export PATH="/mnt/afs/conda_envs/cci_env/bin:$PATH"
```

### Kaggle 认证

```bash
# 容器重启后重建软链：
bash .setup_kaggle.sh
```

---

## 快速开始

### 跑一场对局
```bash
python -c "
from agents.structured_baseline_agent import agent as p1
from agents.random_agent import agent as p2
from kaggle_environments import make
env = make('orbit_wars', debug=True)
print(env.run([p1, p2]))
"
```

### 运行小型联赛
```bash
LEAGUE_CONFIG=configs/agent_league_small.yaml bash scripts/09_run_agent_league.sh
```

### PPO 训练冒烟
```bash
bash scripts/03_train_ppo_smoke.sh
```

### 拉取 Kaggle 资源
```bash
/mnt/afs/conda_envs/cci_env/bin/kaggle kernels pull <user>/<kernel> -p notebooks/ -m
```

---

## 当前状态与下一步

### 最新关键发现（2026-05-26）

1. **Selector V2 已损坏** — ELO 955，vs heuristic/robust/selector(v1) 全 0%。完全无法投票给有效专家。需要回滚或重写。
2. **lb1224_agent 新晋榜首** — ELO 1492，超越 heuristic（1465）和 robust（1454），来自 Resource Integration 联赛（360 场）。
3. **Selector 消融实验完成** — heuristic_only（ELO 1392）> robust_only（1380）> full（1372）> no_robust 最差（1197），说明 robost 是 selector 的 MVP 专家，heuristic 次之。
4. **8 GPU 通宵实验** — PPO Expert-ID 训练全部超时，但阈值搜索、消融联赛、轨迹录制、Top5 高置信度联赛均成功完成并修复聚合。
5. **tactical_fleet_agent 极弱** — ELO 844，1.2% 胜率，不建议投入 Zoo。

### 已完成
- [x] Agent Zoo 搭建（10 个社区 agent，含 lb1224 榜首）
- [x] PPO 训练管线（支持 expert-ID 模式 + checkpoint 评估脚本）
- [x] BC 训练管线（支持多专家源）
- [x] 联赛系统（ELO + 胜率矩阵 + 断点续跑 + 8 GPU 并行 + 离线聚合修复）
- [x] Safe Wrapper（自动处理非法动作）
- [x] 两轮社区资源收割（18 个 notebook）
- [x] Replay 数据集下载（4,992 episodes, 3.5M actions）
- [x] 8 GPU 通宵实验框架 — **已跑首轮**（含 Bug 修复和离线聚合）
- [x] 单 GPU sprint 全流程
- [x] Selector 消融实验（7 个变体，720 场比赛）
- [x] Top5 高置信度联赛（100 games/pair）
- [x] Resource Integration 联赛（360 场，3 个新 agent 排名）
- [x] Selector V2 联赛（720 场）— 确认 V2 损坏
- [x] PPO Expert-ID checkpoint 评估框架
- [x] 专家轨迹录制并合并（328,984 transitions，含 sample_weight）
- [x] 通宵实验聚合面板（HTML dashboard + summary）

### 待完成（按优先级）

**P0 — 紧急修复**
1. 修复 Selector V2（回滚到 v1 逻辑或重写投票机制）
2. 提取 ML shot validator（`rule_ml_hybrid_validator.py` → `src/rl/shot_validator.py`）

**P1 — 本周**
3. PPO Expert-ID 训练重新运行（上次全部超时）
4. 封裝 marco_dg_v3、launch_safety_heuristic 进 Zoo
5. 用 replay 数据重新训练 shot validator
6. Imitation 管线生成第一批训练数据

**P2 — 后续**
7. Selector v3（集成 ML validator + rollout scoring + 修复的投票机制）
8. v5_adaptive_rollout 的 rollout 评分机制引入 selector
9. FFA 专项联赛评估

---

## 参考资料

- [Kaggle Orbit Wars 竞赛](https://www.kaggle.com/competitions/orbit-wars)
- [竞赛环境文档](https://github.com/Kaggle/kaggle-environments)
- [Orbit Wars 规则](./data/README.md)
- [Building Agents 快速入门](./data/agents.md)

---

*项目由 Claude Code 辅助构建与维护。最后更新：2026-05-26*
