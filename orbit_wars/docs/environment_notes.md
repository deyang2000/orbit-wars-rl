# Orbit Wars — Environment Notes

## 1. Kaggle Environment 版本

```bash
pip install "kaggle-environments>=1.28.0"
```

当前安装版本: 1.29.3

## 2. Agent 输入: Observation 格式

`agent(obs, config=None)` 接收两个参数：

### obs (dict)

| 字段 | 类型 | 说明 |
|------|------|------|
| `player` | `int` | 当前玩家 ID (0-3) |
| `step` | `int` | 当前回合数 (0-499) |
| `planets` | `[[id, owner, x, y, radius, ships, production], ...]` | 所有星球（含彗星） |
| `fleets` | `[[id, owner, x, y, angle, from_planet_id, ships], ...]` | 所有飞行中舰队 |
| `angular_velocity` | `float` | 内圈星球角速度 (radians/turn)，0.025-0.05，每局随机 |
| `initial_planets` | `[[id, owner, x, y, radius, ships, production], ...]` | 初始星球位置，用于计算旋转后位置 |
| `comets` | `[{planet_ids, paths, path_index}, ...]` | 活跃彗星组数据 |
| `comet_planet_ids` | `[int, ...]` | 哪些 planet ID 是彗星 |
| `remainingOverageTime` | `float` | 剩余超时时间预算 (秒) |

### 方便访问的 Named Tuple

```python
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet, CENTER, ROTATION_RADIUS_LIMIT

# Planet(id, owner, x, y, radius, ships, production)
# Fleet(id, owner, x, y, angle, from_planet_id, ships)
# CENTER = (50.0, 50.0)
# ROTATION_RADIUS_LIMIT = 50.0
```

### 关键常量

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `boardSize` | 100.0 | 棋盘大小 |
| `sunRadius` | 10.0 | 太阳半径，中心在 (50, 50) |
| `shipSpeed` | 6.0 | 最大舰队速度 |
| `episodeSteps` | 500 | 最大回合数 |
| `actTimeout` | 1.0 | 每回合时间限制 (秒) |
| `cometSpeed` | 4.0 | 彗星速度 |

## 3. Agent 输出: Action 格式

```python
# 返回一个 list of [from_planet_id, direction_angle, num_ships]
# 例如:
[[0, 1.57, 15], [2, 3.14, 20]]
# 不行动返回空列表: []
```

**规则**:
- `from_planet_id`: 必须是自己拥有的星球 ID
- `direction_angle`: 弧度制，0=右, π/2=下
- `num_ships`: 正整数，不能超过该星球当前驻军数
- 每个星球每回合可以多次发兵，但不能超过总驻军数
- 舰队从星球半径外缘生成，沿直线飞行

## 4. 本地运行 Match

### 4.1 用 Python API

```python
from kaggle_environments import make

# 创建环境
env = make("orbit_wars", configuration={"seed": 42}, debug=True)

# 运行: ["agent1.py", "agent2.py"] 或 ["agent1.py", "random"]
env.run(["main.py", "random"])

# 查看结果
final = env.steps[-1]
for i, s in enumerate(final):
    print(f"Player {i}: reward={s.reward}, status={s.status}")

# 渲染 (notebook)
env.render(mode="ipython", width=800, height=600)
```

### 4.2 agent 来源

可以是文件路径（如 `main.py`）、函数名、或字符串 `"random"`。

### 4.3 查看中间步骤

```python
for step_idx, step_data in enumerate(env.steps):
    obs_p0 = step_data[0].observation  # player 0 的观察
    action_p0 = step_data[0].action    # player 0 的动作
    # ...
```

## 5. 保存 Replay / Log

### 5.1 保存 replay JSON (完整游戏记录)

```python
import json

# 整个 env.steps 就是完整的 replay
with open("replay.json", "w") as f:
    json.dump(env.toJSON(), f)
```

### 5.2 保存 stderr 输出

```python
import sys
from io import StringIO

# 在 agent 中使用 print(..., file=sys.stderr) 输出日志
# kaggle_environments 会捕获 stderr 到 step[player].info.stderr
```

```python
# 提取日志
for step_idx, step in enumerate(env.steps):
    for player_idx, player_step in enumerate(step):
        if hasattr(player_step, 'info') and player_step.info:
            stderr = player_step.info.get('stderr', '')
            if stderr:
                print(f"Step {step_idx} Player {player_idx}: {stderr}")
```

### 5.3 渲染保存为 HTML

```python
with open("replay.html", "w") as f:
    f.write(env.render(mode="html"))
```

## 6. 打包 Submission

### 6.1 单文件

```bash
# 只需一个 main.py，其中定义 agent 函数
kaggle competitions submit orbit-wars -f main.py -m "v1"
```

### 6.2 多文件

```bash
tar -czf submission.tar.gz main.py helper.py
kaggle competitions submit orbit-wars -f submission.tar.gz -m "Multi-file v1"
```

### 6.3 要求

- 根目录必须有 `main.py`，导出 `agent` 函数
- `agent(obs, config=None)` 返回 action list
- 如果在 notebook 中，需要先 cell 输出 `%%writefile submission.py`，再提交（kaggle 会把 notebook 当成单文件）

## 7. Baseline 策略逻辑

### 7.1 Nearest Planet Sniper (Starter / Getting Started)

最简单的 baseline，策略:

```
for each my_planet:
    nearest = 最近的未拥有星球
    if my_planet.ships > nearest.ships:
        发送 nearest.ships + 1 艘船到 nearest
```

缺陷: 不考虑太阳遮挡、星球旋转、舰队速度差异、敌方舰队。

### 7.2 Structured Baseline (Pilkwang Kim, v11)

核心架构五步:

1. **Legal Shot**: 检查直接发射是否合法（不穿过太阳），搜索不同舰队规模的到达时间
2. **Future State**: 模拟到达时刻的目标星球状态（考虑其他已发射舰队、生产、同回合战斗）
3. **Hold Logic**: 区分 reinforce（增援守住）、rescue（救援将陷落的己方星球）、recapture（重夺丢失星球）
4. **Mission Layer**: 根据预计回报选择任务类型 — capture / snipe / swarm / crash exploit / salvage
5. **Commitment Loop**: 每次提交发射后更新未来状态，后续任务基于新的承诺感知状态判断

关键组件:
- `search_safe_intercept()`: 搜索不穿太阳、能击中移动目标的合法弹道
- `build_arrival_ledger()`: 根据现有舰队构建每个星球的到达时间表
- `simulate_planet_timeline()`: 模拟星球驻军在时间轴上的变化
- `min_ships_to_own_at()`: 计算在某时刻夺取星球所需的最小舰船数
- `detect_enemy_crashes()`: 检测敌方舰队即将相撞的机会窗口
- `settle_plan()`: 迭代收敛到最优发射方案

### 7.3 PPO RL Agent (Reinforcement Learning Tutorial)

设计思路:

- **Action**: 对每个己方星球，从候选目标中选择一个（0 = no-op, 1..K = 目标）
- **Ship Count**: 固定规则 `max(target.ships + 1, 20)`，不学习
- **Observation**: 标量特征，分三组 — self_features (源星球)、candidate_features (每个候选目标)、global_features (全局汇总)
- **Policy Network**: MLP，三组独立 encoder 后 concat，输出 target_logits + value
- **Training**: PPO + self-play，多环境并行 rollout，对手定期同步权重
- **Reward**: 基于飞船总数变化

## 8. 常用命令速查

```bash
# 查看比赛信息
kaggle competitions list -s "Orbit Wars"

# 查看 leaderboard
kaggle competitions leaderboard orbit-wars -s

# 提交
kaggle competitions submit orbit-wars -f main.py -m "message"

# 查看提交状态
kaggle competitions submissions orbit-wars

# 查看 episodes
kaggle competitions episodes <SUBMISSION_ID>

# 下载 replay
kaggle competitions replay <EPISODE_ID> -p ./replays

# 下载 agent logs
kaggle competitions logs <EPISODE_ID> 0 -p ./logs
```

## 9. 游戏机制关键点（对 RL 设计的影响）

1. **连续空间 + 旋转**: 不能用离散 grid，需要处理连续坐标和预测移动目标位置
2. **舰队速度与规模相关**: 大舰队飞得更快 (1 ship → 1.0, ~1000 ships → 6.0)
3. **太阳遮挡**: 直接穿越太阳的航线会被销毁，必须绕行或分步
4. **同回合战斗机制**: 同一回合到达的舰队先按 owner 合并，再与守军战斗
5. **500 回合限制**: 回合数影响策略 — 后期需要更多关注总舰船数
6. **4-fold 对称性**: 地图是对称的，可以利用对称性简化学习
7. **彗星**: 临时高价值目标，有生命周期
8. **生产 vs 驻军**: 高生产星球是长期投资，高驻军星球是即时收益
