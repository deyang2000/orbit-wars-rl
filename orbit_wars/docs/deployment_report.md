# Orbit Wars — 部署报告

日期: 2026-05-25

## 一、已完成

### 阶段 1: 工程复现

| 项目 | 状态 | 说明 |
|------|------|------|
| 目录结构 | OK | agents/, data/, docs/, logs/, notebooks/, replays/, scripts/, src/, submissions/ |
| 比赛数据 | OK | data/ 下有 README.md, agents.md, main.py (starter agent) |
| Notebook 拉取 | OK | 4 个目标 notebook 全部 pull 到 notebooks/ |
| Notebook 转换 | OK | 转为 .py 放到 src/from_notebooks/ |

**Notebook 清单:**

| Ref | Title | 文件 | 大小 |
|-----|-------|------|------|
| `sigmaborov/orbit-wars-2026-starter` | Orbit Wars 2026 - Starter | `orbit-wars-2026-starter.ipynb` | 16KB |
| `pilkwang/orbit-wars-structured-baseline` | Orbit Wars: Structured Baseline | `orbit-wars-structured-baseline.ipynb` | 142KB |
| `kashiwaba/orbit-wars-reinforcement-learning-tutorial` | Orbit Wars - Reinforcement Learning Tutorial | `orbit-wars-reinforcement-learning-tutorial.ipynb` | 67KB |
| `djenkivanov/orbit-wars-agent-ow-proto-passed-1-000` | Orbit Wars \| Agent OW-Proto \| Passed 1,000 | `orbit-wars-agent-ow-proto-passed-1-000.ipynb` | 34KB |

### 阶段 2: 环境理解

- `docs/environment_notes.md` — 包含 observation 格式、action 格式、本地运行方法、replay/log 保存、submission 打包、baseline 策略分析

### 阶段 3: 最小 Baseline

| 文件 | 说明 | 状态 |
|------|------|------|
| `agents/structured_baseline_agent.py` | 基于 sigmaborov Starter 的结构化 baseline | 已验证 (win-rate 1.0 vs random) |
| `agents/random_agent.py` | 随机 agent, 用于 smoke test | 已验证 |
| `scripts/01_run_smoke_test.sh` | Smoke test: random vs random | 通过 |
| `scripts/02_run_baseline_match.sh` | Baseline match: structured vs random | 通过 (3/3 胜) |

**Baseline 策略特性:**
- 太阳安全航线计算 (waypoint 绕行)
- 移动目标到达预判 (旋转星球 + 彗星)
- 来袭舰队检测与防御预留
- 基于价值 (production * remaining_turns) 的目标评分
- 后方军团向前线 funneling

## 二、可直接运行的命令

```bash
# Python 环境
export PYTHON=/mnt/afs/conda_envs/cci_env/bin/python

# Smoke test (约 5 秒)
bash /mnt/afs/orbit_wars/scripts/01_run_smoke_test.sh

# Baseline match, 10 episodes (约 15 秒)
bash /mnt/afs/orbit_wars/scripts/02_run_baseline_match.sh 10 42

# Baseline match, N episodes, custom seed
bash /mnt/afs/orbit_wars/scripts/02_run_baseline_match.sh <N> <seed>

# 直接用 Python 测试 agent
cd /mnt/afs/orbit_wars
${PYTHON} -c "
from kaggle_environments import make
import sys; sys.path.insert(0, 'agents')
from structured_baseline_agent import agent

env = make('orbit_wars', debug=True)
env.run([agent, 'random'])
final = env.steps[-1]
print(f'Our reward: {final[0].reward}, Opponent: {final[1].reward}')
"

# 提交到 Kaggle
# 1. 先复制 agent 到 main.py
cp /mnt/afs/orbit_wars/agents/structured_baseline_agent.py /mnt/afs/orbit_wars/submissions/main.py
cd /mnt/afs/orbit_wars/submissions
# 2. 提交 (需要先 kaggle auth)
kaggle competitions submit orbit-wars -f main.py -m "Structured baseline v1"
```

## 三、当前问题与注意点

### 3.1 已知问题

1. **kaggle_environments 的 INFO 日志噪音大** — 每次 import 都打印 OpenSpiel 环境列表。不影响功能，但 logs 里比较吵。不需要修复，只是 visual noise。

2. **reward 是二元的** — Kaggle 比赛中 reward 是 1 (win) / -1 (loss) / 0 (draw)，不直接反馈舰船数。RL 训练需要自定义 reward function，可以在 env wrapper 中从 observation 提取 ship count 作为 dense reward。

3. **Structured baseline 不含学习能力** — 这是纯 heuristic agent。要接入 RL 需要：
   - 重新设计 action space (见 RL tutorial 的设计)
   - 重新设计 reward function
   - 搭建训练 loop

### 3.2 环境依赖

当前环境: `/mnt/afs/conda_envs/cci_env` (Python 3.12.12)

已安装关键包:
- `kaggle-environments==1.29.3`
- `kaggle==2.1.2`
- `nbconvert==7.17.1`

如果缺少 PyTorch，RL 训练前需要安装。

### 3.3 路径规范

- 项目根: `/mnt/afs/orbit_wars`
- 不在 `/mnt/share` 下放任何文件
- 所有脚本内使用绝对路径 `/mnt/afs/orbit_wars/...`

## 四、下一步: 接 RL (Bandit / PPO / Self-Play)

### 4.1 推荐的演进路线

```
Phase 3 (done): Heuristic baseline → win vs random
    ↓
Phase 4: RL Tutorial 复现 (PPO + self-play, 参考 kashiwaba notebook)
    ↓
Phase 5: 改进 observation/reward/action space
    ↓
Phase 6: 接入 bandit / multi-agent PPO / League training
```

### 4.2 具体第一步 (Phase 4)

RL Tutorial notebook (`orbit-wars-reinforcement-learning-tutorial.py`) 提供了完整的 PPO 训练 pipeline：

- **文件结构**: `config.py`, `features.py`, `policy.py`, `ppo.py`, `opponents.py`, `env.py`, `train.py`
- **设计**: 对每个己方星球输出 target distribution + value, ship count 用固定规则
- **训练**: self-play + PPO, 对手定期同步权重
- **起点**: 把这个 pipeline 抽取到 `src/` 下，改为本地可运行（去掉 notebook cell 标记 `%%writefile`）

需要的工作：
1. 抽取 RL tutorial 的训练代码到 `src/rl/`
2. 安装 PyTorch (`pip install torch`)
3. 修改 config 中的路径（从 `/kaggle/working/` 改为 `/mnt/afs/orbit_wars/artifacts/`）
4. 添加 tensorboard / wandb logging
5. 先跑通 100 updates 验证训练 pipeline

### 4.3 Bandit 路径

如果想走 bandit (比 PPO 更快迭代)：
- 用 heuristic agent 生成候选 action，bandit 做 selection
- 用结构化 baseline 的 scoring 作为 context features
- 先从 contextual bandit 开始，再逐步引入 RL

### 4.4 Self-Play 路径

- RL tutorial 已包含 self-play (opponent 定期同步 learner 权重)
- 可以扩展为 league/population-based training
- 多对手池可以采样不同 skill level 的 agent

### 4.5 Action/Observation 改进方向

基于 AFS 环境的分析，当前 baseline 的局限和改进方向：

| 组件 | 当前 | 改进方向 |
|------|------|---------|
| Action | 每个星球独立决定目标 | 全局 joint action, 或分阶段 (macro→micro) |
| Observation | 标量特征, 无 spatial awareness | 添加 spatial encoding, 或 mini-grid 表示 |
| Reward | 仅 win/loss | Dense reward: delta_ships, planet_captured, production_advantage |
| 时间复杂度 | O(M*N) per turn | 候选裁剪, 缓存复用 |

## 五、文件总览

```
/mnt/afs/orbit_wars/
├── agents/
│   ├── random_agent.py                  # 随机 agent (smoke test)
│   └── structured_baseline_agent.py     # 结构化 baseline
├── data/
│   ├── README.md                        # 比赛规则
│   ├── agents.md                        # 入门指南
│   ├── main.py                          # 原始 starter agent
│   └── orbit-wars.zip                   # 比赛数据包
├── docs/
│   ├── deployment_report.md             # 本报告
│   └── environment_notes.md             # 环境笔记
├── logs/                                # 运行日志
├── notebooks/                           # 4 个参考 notebook (ipynb)
├── replays/                             # 比赛 replay (JSON)
├── scripts/
│   ├── 01_run_smoke_test.sh             # 冒烟测试
│   └── 02_run_baseline_match.sh         # Baseline 对战
├── src/
│   └── from_notebooks/                  # Notebook 转换的 .py
└── submissions/                         # Kaggle 提交文件
```
