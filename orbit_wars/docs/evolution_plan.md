# Orbit Wars — AI 进化路线图

**日期**: 2026-06-03  
**作者**: Claude Opus 4.8  
**状态**: 草稿，待团队评审

---

## 1. 局势评估

### 1.1 三条技术线现状

```
                    lb1224 (ELO 2960)
                    marco_dg_v3 (ELO 2260)
                    launch_safety (ELO 1850)
                    ───────────────────── 手写专家天花板
                    G3 Router (ELO 1731)
                    单发 PPO (wr_active=0.63, ent崩塌)
                    BC baseline (95% vs random, 0% vs 任何强者)
                    ───────────────────── 学习型方法当前上限
```

**核心矛盾**：手写专家已经很强（lb1224 2960），但它们是固定程序，无法自我改进。PPO/BC 可以自我改进，但至今无法击败任何手写专家。G3 router 试图把专家的动作融合起来，结果反而比直接选最强专家更差。

### 1.2 PPO 的三重病症

| 病症 | 证据 | 根因 |
|------|------|------|
| **ent_act 崩塌** | ent_act 从 0.693 → 0.005（所有 4 个运行） | 缺乏探索激励，策略在 10-120 步内对「是否行动」变得完全确定 |
| **训练信号稀疏** | 500 步的 episode，只有终局 +1/0/-1 | advantage estimate 是纯噪声，PPO 在绝大多数 step 在随机猜测 |
| **对手过弱** | 只训练对抗 random + active_random | 策略在弱对抗中到达 plateau，缺乏压力继续提升 |

**判断**: 单发 PPO 打平 active_random（wr=0.63）不是动作空间的问题。多发改造解决的是天花板——能不能通过同时执行多条指令来对抗强手写专家。但如果不先修复训练信号的问题，多发 PPO 连 single_slot 的 plateau 都到不了，因为它在相同位置会同样地 ent 崩塌。

### 1.3 多发改造进展（另一个 Claude 当前在做）

```
已修复的 bug:
  ✅ init_state_from_python 只初始化 batch[0]（src/jax_env/orbit_wars_jax.py）
  ✅ ships = FRAC * initial_ships 而非当前剩余舰船（src/jax_rl/policy.py × 2 处）
  ✅ PPO loss 中同样用 initial_ships（src/jax_rl/ppo.py）
  ✅ max_updates vs max_samples 参数混淆（scripts/phase34_multislot_train.py）

当前状态: 随机 rollout 已 PASS（avg_launches=1.79, invalid=10.7%, overuse=0%）
           PPO 1M 阶段遇到新错误，调试中
```

---

## 2. 进化方向（共 6 个方向，按推荐优先级排列）

```
        低复杂度              中复杂度              高复杂度
        ─────────────         ─────────────         ─────────────
  高  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
  回  │ 奖励塑形      │   │ 专家门控分类   │   │ 蒙特卡洛树搜索 │
  报  │ (Reward Shape) │   │ (Expert Gate) │   │ (MCTS + NN)   │
      └──────────────┘   └──────────────┘   └──────────────┘
      ┌──────────────┐   ┌──────────────┐
      │ 探索保护      │   │ 模仿+RL 混合  │
  中  │ (Ent Bonus)   │   │ (Imitation+PPO)│
  回  └──────────────┘   └──────────────┘
  报  ┌──────────────┐
      │ 对手课程      │
  低  │ (Curriculum)  │
  回  └──────────────┘
  报
```

---

### 🥇 方向 1: 奖励塑形（Reward Shaping）

**复杂度**: 低 | **预计工时**: 0.5 天 | **与其他方向兼容**: 全部互相兼容

#### 为什么

当前奖励函数是 `+1 / 0 / -1` 终局奖励。在 500 步的游戏中:
- 每步的 advantage estimate 高度依赖价值函数的精度
- 而价值函数本身就是随机初始化的，前几十个 update 基本无效
- 策略在「随机猜测 → 收到 +1 或 -1 → 随机更新」中循环往复
- 这就是为什么 PPO 学不到有用策略，只能学到「多 noop 避免犯错」

#### 怎么做

为每个 step 添加稠密的中性奖励信号：

| 事件 | 奖励 | 理由 |
|------|------|------|
| 占领中立星球 | `+0.005` | 鼓励扩张 |
| 夺取敌方星球 | `+0.02` | 鼓励进攻 |
| 摧毁敌方舰队（每艘船） | `+0.001` | 鼓励空战 |
| 每步净舰船生产增长 | `+0.0001` | 奖励经济发展 |
| 派遣舰队到己方星球 | `+0.002` | 奖励合理增援 |
| 过度派遣（ships 超出占领需求） | `-0.001` | 惩罚浪费 |

**原则**:
- 所有 per-step 奖励加起来 < 终局信号的量级（避免奖励被淹没）
- 从最保守的值开始（如占领行星 +0.001），逐步调高直到看到学习效果
- 每种奖励类型的幅度可以通过 sweep 确定

#### 实施路径

1. 修改 `src/jax_rl/ppo.py` 中的 `compute_reward()` 或等效函数
2. 在 `src/jax_env/orbit_wars_jax.py` 中暴露 `step_before`/`step_after` 的 diff（用于计算 delta 奖励）
3. 用 20-update smoke test 验证：训练曲线是否出现正向趋势

#### 已有关联文件

- `src/jax_rl/ppo.py` — PPO loss 和 reward 计算
- `scripts/63c_reward_signal_audit.py` — 奖励信号审计（可复用）
- `scripts/63d_reward_component_audit.py` — 奖励分量审计（可复用）

---

### 🥈 方向 2: 对手课程学习（Curriculum Opponents）

**复杂度**: 低 | **预计工时**: 0.5–1 天 | **与其他方向兼容**: 全部互相兼容，特别适合与方向 1 同时做

#### 为什么

单发 + 多发 PPO 都只训练对抗 random 和 active_random：
- random: 随机派船，行为无规律可循
- active_random: 使用 `random_actions()` 但符合游戏规则

这些是最弱的对手。策略在击败它们后学不到任何新东西。这就像下围棋只跟随机下棋的猴子下——你会赢，但你永远不会学会布局。

#### 怎么做

分三个阶段，每个阶段使用不同的对手池：

```
阶段 1 (前 25% 训练样本):  random + active_random
    → 学到: 合法动作、基础扩张、基本空战

阶段 2 (25–60% 训练样本):  structured_baseline + heuristic + robust
    → 学到: 对抗有组织的策略、防御敌舰
    → 这些是中等强度对手 (ELO 1287-1288)

阶段 3 (60–100% 训练样本): frozen_marco_dg_v3 + frozen_launch_safety + frozen_lb1224
    → 学到: 对抗顶级策略、多点协同
    → frozen 版本：检查点冻结，不会在训练期间变化
```

每个阶段开始时重新平衡对手池的采样权重：
- 阶段 1: `[random: 0.4, active_random: 0.4, self_current: 0.2]`
- 阶段 2: `[structured: 0.2, heuristic: 0.2, robust: 0.2, random: 0.15, active_random: 0.15, self: 0.1]`
- 阶段 3: `[marco: 0.2, launch_safety: 0.2, lb1224: 0.2, heuristic: 0.15, robust: 0.15, self: 0.1]`

#### 实施路径

1. 生成 frozen checkpoints：对 marco/lb1224/launch_safety 执行一次推理并保存 JAX pytree
2. 在 `scripts/phase33RA_pool.py` 的 `run_training()` 中添加阶段调度逻辑
3. 添加 stage transition 检测：当 wr_active_random > 0.8 超过 N 个 update，自动推进到下一阶段

#### 已有关联文件

- `src/jax_rl/opponent_pool.py` — FrozenOpponentPool 已支持 frozen checkpoint
- `scripts/phase33RA_pool.py` — 训练主循环，pool_weights 配置点
- `scripts/32_curriculum_trainer.py` — 已有课程训练器的早期版本（可参考）

---

### 🥉 方向 3: 探索保护（Entropy Collapse Prevention）

**复杂度**: 低 | **预计工时**: 0.5 天 | **与其他方向兼容**: 全部互相兼容

#### 为什么

ent_act 崩塌是唯一最一致和最致命的 PPO 失败模式。在 10-120 步内，ent_act 从 ~0.693（最大不确定性）降到 ~0.005（完全确定）。一旦崩塌:
- 策略对所有输入都做相同的事情
- PPO 的 clipping 无法逆转（因为 clip_frac 始终 ≈ 0，说明策略根本不尝试不同的动作）
- 训练就是浪费时间

#### 怎么做

**3a. Entropy coefficient 调参**（最直接）

```
当前: ent_coef_act ~ 0.01 (可能)
推荐: ent_coef_act = 0.05 起步，逐渐衰减到 0.01
```

在训练初期（前 25% updates），entropy bonus 应该足够大，阻止策略过早收敛到确定性输出。可以用 linear 或 exponential decay。

**3b. 最小熵阈值保护**

监控 `ent_act`，如果降到阈值以下（如 < 0.1），自动：
- 临时加倍 ent_coef_act 3 个 update 周期
- 或者添加一个 `ent_floor` 惩罚项：`entropy_penalty = max(0, ent_floor - current_ent) * scale`

**3c. 强制动作多样性**（备选）

每 N 步强制执行至少一个非 noop 动作。如果策略在 K 个连续 update 内 noop 率超过 95%，就添加一个 penalty 并暂时强制激活。

#### 实施路径

1. 先试 3a：在 config 中添加 `ent_coef_act` 和 `ent_coef_act_decay` 参数
2. 如果不生效，加 3b 作为安全网
3. 记录每个 update 的 ent_act 用于事后诊断
4. 用 phase331 的历史数据验证：train 一个 run，验证 ent_act 是否保持在 0.2 以上 200 个 updates

#### 已有关联文件

- `src/jax_rl/ppo.py` — PPO loss 中的 entropy 计算
- `scripts/phase33RA_pool.py` — 训练配置（ent_coef_act 参数点）
- `results/phase33R/phase331_diagnosis.md` — ent_act 崩塌的详细历史数据

---

### 方向 4: 专家门控分类器（Expert Gate Classifier）

**复杂度**: 中 | **预计工时**: 2–3 天 | **与其他方向兼容**: 独立于 PPO 线，和平共处

#### 为什么

手写专家已经很强——lb1224 ELO 2960, marco ELO 2260, launch_safety ELO 1850。G3 router 试图融合它们的动作失败了（融合后 ELO 1731 < 直接选 marco 的 ELO 1770），但「选择当前最强的专家」这个问题比「从零开始学会玩游戏」简单得多：

- **RL 需要学习 500-step 序列决策**，信号稀疏
- **Expert selection 是 per-step 分类问题**，每个 step 都有 label（哪个专家最终最优）

#### 怎么做

**训练一个轻量级分类器**，给定 board state features，预测该步最适合调用哪个专家：

```
输入: BoardFeatures (32 维, 从 src/g3/features.py 提取)
    ├── planet counts, ship totals, production
    ├── centroid computation
    ├── frontline/rear classification
    └── threat detection (incoming enemy fleets)

输出: K 个专家的概率分布 (softmax over expert identities)
    ├── marco_dg_v3 — resource harvesting
    ├── launch_safety — safe expansion
    ├── lb1224 — mission-based planning
    ├── heuristic — physics-complete combat
    └── robust — conservative tactics
```

**训练数据生成**:
1. 跑 1000 场对局（候选专家 vs 不同对手）
2. 每步运行所有候选专家，记录每个专家的动作
3. Oracle label: 在每步上，模拟 K 个专家各自单独执行剩余的 episode，选最终胜率最高的那个专家

**推理时**:
- 用 gate 模型选择 primary expert，执行其完整策略
- 保留 override 机制（紧急防御、清晰扩张、收官攻击）

#### 核心优势

- **学习问题简化**：5 分类问题 vs 完整 RL 序列决策
- **天然高下限**：最差情况下选错专家，但 5 个专家都不弱
- **数据可离线生成**：不需要训练期间的互动
- **代码管线就绪**：`src/gate/` 已有完整的 gate 训练和评估基础设施

#### 实施路径

1. 离线生成标注数据：`scripts/45_extract_gate_examples.py` + 专家标注
2. 训练分类器：复用 `src/gate/train_g36_gate.py` 类似的 MLP 架构
3. 包装为 agent：`agents/gate_router_agent.py`（参考 G3 router 的 override 机制）
4. 评估：跑 100 game 的小型联赛 vs 候选专家和 PPO

#### 已有关联文件

- `src/gate/` — 完整 gate 管线（phase.py, board_parser.py, g36_gate.py, g37_gate.py）
- `src/g3/features.py` — 32 维 BoardFeatures
- `src/g3/expert_pool.py` — 5 个专家隔离执行（已有）
- `scripts/45_extract_gate_examples.py` — 数据提取
- `scripts/53_train_g36_gate.sh` — gate 训练模板
- `docs/phase46_g36_gate_report.md` — gate 训练报告
- `docs/phase47_auto_gate_factory_report.md` — gate 工厂自动化

---

### 方向 5: 模仿学习 + RL 混合（Imitation + PPO Hybrid）

**复杂度**: 中 | **预计工时**: 1–2 天 | **与其他方向兼容**: 与方向 1+2+3 互补

#### 为什么

单发 PPO 的 BC warm-start 实验（`docs/bc_ppo_route1_report.md`）显示：
- BC baseline: 95% wr vs random, 0% wr vs 任何强对手
- PPO 添加 KL-to-BC regularization 后，可能略微提升但结果不完整

关键洞察：BC 提供了一个合理的起点（知道如何派船、知道基本的扩张方向），但无法处理对抗性场景。PPO 可以改进对抗能力，但需要 KL 约束来防止遗忘 BC 学到的有用知识。

#### 怎么做

**5a. KL-to-BC regularization**（已有框架）

在 PPO loss 中加 `kl_coef * KL(π_PPO || π_BC)`，防止 PPO 策略偏离 BC 初始策略太远。但之前的实验显示 kl_coef 太大冻结学习，太小等于没用。

**5b. DAgger-lite（主动学习）**

```
循环:
  for i in range(rounds):
    π_current = PPO policy at round i
    收集 π_current vs random 的 200 局 replay
    用 BC 专家重新标注这些游戏状态 → 生成 (state, expert_action) 对
    在扩充后的数据集上重新训练 BC policy
    用新的 BC policy 重新初始化 PPO（保留 value head）
```

这种方法的优势是让 BC 看到「PPO 策略遇到的状态」，而不是只看到「BC 自己遇到的状态」。

**5c. 奖励混合（Reward + Imitation）**

最简单有效的混合：
- Main loss: PPO objective (RL)
- Auxiliary loss: cross-entropy of action logits vs BC teacher, weighted by teacher confidence
- 当 teacher confidence 高时：优先跟随 teacher
- 当 teacher confidence 低时：优先探索

#### 实施路径

1. 先在最小配置上验证 5a（KL coef = 0.01, 0.05, 0.1 三组 sweep）
2. 如果 KL 不够，尝试 5c（奖励混合）— 这是改变最小的方式
3. 如果 5c 也不行，才做 5b（DAgger） — 这需要多轮迭代

#### 已有关联文件

- `src/imitation/train_bc.py` — BC 训练
- `src/rl/bc_init_v2.py` — BC 权重初始化为 PPO
- `scripts/phase212_dagger_collect.py` — DAgger 数据采集
- `docs/bc_ppo_route1_report.md` — BC→PPO 可行性报告

---

### 方向 6: 蒙特卡洛树搜索 + 神经网络（MCTS + NN）

**复杂度**: 高 | **预计工时**: 3–5 天 | **与其他方向兼容**: 是最终目标，但应在前三方向验证后再启动

#### 为什么

如果方向 1-3 让 PPO 学会了一个合理的策略函数和价值函数，那么 MCTS 可以在推理时提供额外的搜索信号。AlphaZero 模式的精髓不是训练方法，而是「用搜索补偿策略的不完美」——即使策略不是最优，MCTS 也能显著提升决策质量。

但 MCTS 有一个硬门槛：需要**可靠的价值函数**来在 rollout 长度有限的情况下评估中间状态。如果价值函数仍是噪声（当前 PPO 的状态），MCTS 不会改善任何东西。这就是为什么这个方向排在第 6 位。

#### 怎么做

```
1. 先验证「价值函数是否足够好」
   门槛: value function 的 explained variance > 0.5 on holdout games
   如果 EV < 0.5: 回到方向 1+2+3 改善 PPO 训练

2. 实现 MCTS wrapper agent
   - 每个 node = game state copy
   - 每个 edge = action (k slots × N candidates)
   - rollout policy = current PPO policy
   - value = current PPO value function
   - rollout depth = 10-20 steps (有限，因为游戏动态复杂)

3. 评估
   - MCTS vs PPO head-to-head: MCTS 应该赢 > 60% 否则搜索没用
   - MCTS vs heuristic/rbust: 验证是否有实际提升
```

#### 重大挑战

- **动作空间巨大**: K slots × N candidates ≈ 4 × 8 = 32 维离散空间，暴力搜索不可行。需要 progressive widening 或取样的方法
- **游戏确定性高**: 舰队飞行时间 0-300 步，MCTS 的 rollout depth 需要支持长期规划
- **实时约束**: Kaggle 要求每个 step < 1s，限制了搜索时间

#### 实施路径

1. 先用简化版验证：1 slot（暂回退到单发），action space = 8 候选
2. 如果 1-slot MCTS 有效，再扩展到 multi-slot
3. 持续监控推理时延

---

## 3. 推荐执行顺序

```
阶段 A（本周，1-2 天）: 修复训练信号 ── 与多发改造并行
  ┌── 方向 1: 奖励塑形
  ├── 方向 2: 对手课程
  └── 方向 3: 探索保护

   阶段 A 目标: 单发 PPO 在 200 updates 内 ent_act 始终 > 0.2，
                wr_active_random > 0.75, wr_heuristic > 0.2

阶段 B（下周，2-3 天）: 验证 PPO 是否能击败中等对手
  ┌── 结合阶段 A 的所有改进 + 多发改造 (S=4)
  └── 方向 5: 模仿+RL 混合 (如果纯 PPO 仍不能打败 heuristic)

   阶段 B 目标: S=4 PPO wr_heuristic > 0.5, wr_robust > 0.5

阶段 C（下下周，3-5 天）: 对标顶级专家
  ┌── 方向 4: 专家门控分类器
  └── 方向 6: MCTS (如果 PPO value function 达标)

   阶段 C 目标: 任何学习型 agent 的 ELO > 2000
               对抗 marco_dg_v3 的 winrate > 30%
```

**阶段关卡**: 如果阶段 A 后的单发 PPO 仍然 wr_active_random < 0.7，说明训练信号问题没有完全解决，不应推进到阶段 B。阶段 B 的多发改造只有在基础训练稳定的前提下才有意义。

---

## 4. 关键依赖与基础设施需求

| 依赖项 | 当前状态 | 需要做的 |
|--------|----------|----------|
| 多发 PPO 基础 | 4 bug 已修复，PPO 1M 仍失败 | 另一个 Claude 正在修 |
| JAX env 性能 | ~15K SPS (B=4096, 4-GPU) | 足以支撑阶段 A/B |
| 对手 pool | FrozenOpponentPool 存在 | 需为 marco/lb1224/launch_safety 生成 frozen checkpoints |
| BC checkpoint | bc_heuristic val_acc=32.78% | 备用于方向 5 warm-start |
| Gate 管线 | G36/G37 gate 已训练 | 需改为 expert selection 而非 action classification |
| ACP 计算 | 可用，4 GPU 或 64 CPU workers | 用于更大规模 sweep |

---

## 5. 风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|------|------|------|------|
| 奖励塑形导致策略走捷径 | 中 | 高 | 用小值开始，逐步加大；保持终局奖励为主要信号 |
| 对手课程太晚引入强者 | 低 | 中 | 自动阶段检测（wr 阈值触发），不需要手动调度 |
| 多发 PPO 有更多 bug | 中 | 中 | 从 S=2 开始验证，再扩展到 S=4 |
| Gate 分类器也打不过直接选最强专家 | 中 | 低 | 接受。分类比 RL 简单，下限不低于 single-expert |
| MCTS 推理过慢无法部署 | 高 | 低 | 提前设硬性约束（< 500ms），不达标就放弃部署 |

---

## 6. 评估标准

### Per-agent 基准（100 games/对）

```
vs random           → wr > 0.95 (基线)
vs active_random    → wr > 0.80 (验证多发优势)
vs heuristic        → wr > 0.40 (验证对抗有组织策略)
vs robust           → wr > 0.30 (验证对抗复杂防守)
vs marco_dg_v3     → wr > 0.20 (验证对标顶级专家)
```

### Per-update 监控指标（训练期间）

```
ent_act             → 始终 > 0.1 (> 0.2 为健康)
explained_variance  → 趋势上行 (> 0.5 为可用)
clip_frac           → 0.01–0.05 (太低 = 没学习, 太高 = 不稳定)
noop_rate           → 趋势下行 (70% → 40% 为健康)
invalid_rate        → < 0.15 (< 0.05 为健康)
```

### 阶段 A 门禁

```
✅ ent_act 在 200 updates 内不崩塌 (< 0.02)
✅ wr_active_random > 0.75
✅ wr_heuristic > 0.20 (从 ~0.00 提升)
✅ 至少一个运行无 act/noop head 崩塌
```

---

## 7. 已实现但不值得深入的方向

| 方向 | 为什么放弃 |
|------|-----------|
| G3 action-level fusion | ELO 1731 < marco_dg_v3 ELO 1770，融合比单一专家更差 |
| BC-only 提升 | 0% vs 任何强对手，数据质量已达上限 |
| 更多手写专家 | 边际收益递减；zoo 已有 12 个 agent |
| 单发 PPO 大规模训练 | 50M 样本后 training 崩塌，边际收益为负 |
| Selector V2 | 架构 bug 不可修复，已完全弃用（ELO 312, 100% crash） |

---

## 8. 文件清单

| 文件 | 描述 |
|------|------|
| `src/jax_rl/ppo.py` | PPO loss, reward 计算 — 方向 1/3 的修改点 |
| `src/jax_rl/policy.py` | Multi-slot policy — 方向 2 的候选生成点 |
| `src/jax_env/orbit_wars_jax.py` | JAX 环境 — 方向 1 的 step diff 暴露点 |
| `src/jax_rl/opponent_pool.py` | 对手池 — 方向 2 的课程调度点 |
| `scripts/phase33RA_pool.py` | 训练主循环 — 所有方向 1/2/3/5 的集成点 |
| `scripts/phase34_multislot_train.py` | 多发训练入口 — 另一个 Claude 当前工作中 |
| `src/g3/features.py` | BoardFeatures — 方向 4 的 gate 输入 |
| `src/gate/` | Gate 管线 — 方向 4 的训练基础设施 |
| `src/imitation/` | BC 管线 — 方向 5 的基础模型 |
