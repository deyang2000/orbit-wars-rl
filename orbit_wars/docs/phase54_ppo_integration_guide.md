# Phase 54: JAX Rule Opponent Zoo — PPO 接入指南

> **写给负责 PPO 训练的 Claude** · 最后更新 2026-06-12 (Phase 54C)  
> 这份文档告诉你如何把 JAX rule opponent zoo 接入训练管线。

---

## TL;DR

你拿到了一批 **JAX-native rule opponents**（23 个 preset，3 个 generation），可以直接替代 `random_jax` / `active_random_jax` 作为 PPO 训练对手。核心接口：

```python
from src.jax_rl.rule_opponents import get_jit_opponent_fn

# 获取一个 JIT 编译好的对手函数（每个 ~0.6s 编译，之后极快）
opponent_fn = get_jit_opponent_fn('community_snipe_aggressive', player=1, num_slots=16)

# 在 training loop 里直接用（跟 random_jax 完全一样的接口）
actions = opponent_fn(state, key)  # → [B, 16, 3]
```

**性能**：B=64 时 SPS ≈ 33,000，不会拖慢 Level2 rollout。全部 23 preset × 2 players = 46 组合已验证 `invalid_rate=0` `budget_violation=0`。

---

## 1. 文件位置

```
src/jax_rl/rule_opponents.py               ← 主模块（23 presets + JIT cache + 7 Gen2 机制）
scripts/phase54a_rule_zoo_smoke.py         ← smoke test（合法性验证）
scripts/phase54b_rule_league_eval.py       ← league eval（H2H 矩阵 + P0/P1）
scripts/phase54c_rule_diagnostics.py       ← action diagnostics（14 规则详细分析）
scripts/phase54c_tuned_rule_h2h.py         ← tuned variant H2H 确认
results/phase54_rule_zoo/rule_registry.json ← 规则注册表（23 entries）
docs/phase54_jax_rule_opponent_zoo.md      ← 完整设计文档
docs/phase54_ppo_integration_guide.md      ← 本文档
```

---

## 2. 可用对手列表

### 2.1 Gen1 — 原始规则（10 presets）

| 名称 | 类型 | 策略 | WR vs Random |
|------|------|------|-------------|
| `greedy_expand_easy` | 扩张 | 保守抢 neutral | ~0.05 |
| `greedy_expand_medium` | 扩张 | 中等扩张 | ~0.10 |
| `greedy_expand_hard` | 扩张 | 激进抢 neutral | 0.188 |
| `growth_hunter_hard` | 扩张 | 优先高 growth planet | 0.062 |
| `pressure_rush_medium` | 战术 | 早期压敌方边缘 | 0.312 |
| `pressure_rush_hard` | 战术 | 极激进 rush | ~0.30 |
| `defender_medium` | 防守 | 高 reserve, 低风险 | 0.000 |
| `opportunist_hard` | 战术 | 多源小规模偷袭 | ~0.10 |
| `balanced_expert_medium` | 综合 | 均衡攻防扩 | ~0.05 |
| `balanced_expert_hard` | 综合 | 综合型最强 baseline | 0.000 |

### 2.2 Gen2 — 社区启发（6 presets）

| 名称 | 机制 | WR vs Random |
|------|------|-------------|
| `community_tactical_expand_hard` | sun-dodge + launch-safety + frontier | 0.125 |
| `community_snipe_hard` | snipe timing + counter-attack + elimination | **0.375** |
| `community_defense_counter_hard` | threat detection + counter-attack | 0.000* |
| `community_commitment_aware_hard` | all mechanisms (moderate) | N/A |
| `community_balanced_v2_hard` | all mechanisms (primary) | N/A |
| `community_pressure_v2_hard` | frontier + counter + elimination | N/A |

\* defense_counter 对 opportunist 有 25% WR — 专门的 anti-snipe 角色

### 2.3 Gen2-Tuned — 强化变体（7 presets）★ 推荐

| 名称 | 改进 | Best WR | Avg WR | 
|------|------|---------|--------|
| **`community_snipe_aggressive`** ★★★ | reserve↓ agg↑ launch↑ | **0.750 vs active_rand** | **0.312** |
| **`pressure_rush_hard_v2`** ★★★ | 修复 98% noop bug | 0.500 vs random | 0.219 |
| **`commitment_aware_less_conservative`** ★★ | future estimate 放松 | 0.500 vs random | 0.156 |
| `community_snipe_multisource` ★★ | 多源协同 | 0.375 vs active_rand | 0.094 |
| `defense_counter_aggressive` ★ | 更多反击 | 0.375 vs random | 0.094 |
| `tactical_expand_fast` ★ | 更快扩张 | 0.250 vs random | 0.062 |
| `balanced_expert_aggressive` | 更激进均衡 | 0.125 vs random | 0.031 |

### 2.4 Baselines（已有，不需要新建）

- `random_jax` — 纯随机（Tier 0 baseline）
- `active_random_jax` — 从有船的己方 planet 随机发兵（Tier 0 baseline）

---

## 3. 接入方式

### 方式 A: 直接替换 opponent_fn（最简单）

```python
from src.jax_rl.rule_opponents import get_jit_opponent_fn

# 训练开始前预编译（每个 ~0.6s）
rule_fn = get_jit_opponent_fn('community_snipe_aggressive', player=1, num_slots=16)

# 在 collect_rollout 里直接用
p1_actions = rule_fn(state, key)  # JIT 编译好的，极快
```

### 方式 B: opponent pool（灵活切换，推荐）

```python
from src.jax_rl.rule_opponents import get_jit_opponent_fn

# 训练前预编译好一批对手
RULE_POOL = {
    name: get_jit_opponent_fn(name, player=1, num_slots=16)
    for name in [
        'community_snipe_aggressive',       # 最强 Gen2 tuned
        'pressure_rush_hard_v2',            # 修复后的 rush
        'commitment_aware_less_conservative', # 放松版 commitment
        'community_snipe_multisource',      # 多源夹击
        'defense_counter_aggressive',       # 防守反击
        'community_balanced_v2_hard',       # Gen2 原版综合
        'pressure_rush_medium',             # Gen1 最强
        'balanced_expert_hard',             # Gen1 综合
    ]
}

# 在 training loop 里按权重采样
import random
name = random.choices(
    list(RULE_POOL.keys()),
    weights=[0.18, 0.12, 0.10, 0.08, 0.06, 0.06, 0.10, 0.05],  # sum=0.75, +25% self/bc/random
    k=1,
)[0]
opponent_fn = RULE_POOL[name]
```

### 方式 C: 用 registry 动态加载

```python
import json
from src.jax_rl.rule_opponents import get_jit_opponent_fn

with open('results/phase54_rule_zoo/rule_registry.json') as f:
    registry = json.load(f)

# 按条件筛选
gen2_tuned = [
    name for name, info in registry['rules'].items()
    if info.get('generation') == 'gen2_tuned' and info['recommended_for_training']
]
# → ['community_snipe_aggressive', 'community_snipe_multisource', ...]

# 用 registry 推荐的配比
print(registry['recommended_training_mix'])
```

---

## 4. 关键注意事项

### 4.1 必须先预编译

每个 `(rule_name, player, num_slots)` 组合第一次调用会触发 JIT compile（~0.5-1s）。**不要在 inner loop 里创建新的 rule opponent 函数。**

```python
# ✅ 正确
rule_fn = get_jit_opponent_fn('community_snipe_aggressive', player=1, num_slots=16)
for epoch in range(epochs):
    actions = rule_fn(state, key)  # cached, 33K SPS

# ❌ 错误
for epoch in range(epochs):
    fn = get_jit_opponent_fn('community_snipe_aggressive', player=1, num_slots=16)  # 每 epoch 重新编译！
```

### 4.2 num_slots 必须匹配

`num_slots` 必须和 `step_batched` 的 `DEFAULT_MAX_ACTIONS` 一致（当前是 16）。如果用 `MAX_PAIRS=12` 的 PairPolicy decoder，用 `num_slots=16`（多余槽位是 STOP action）。

### 4.3 player_id

- `player=0` → 对手作为 P0（你的 policy 是 P1）
- `player=1` → 对手作为 P1（你的 policy 是 P0，最常用）

所有 rule opponents 对 P0 和 P1 都对称支持，已验证。

### 4.4 不要混合 Python agent

这些 rule opponents 是纯 JAX 的。**不要**在 JAX rollout loop 里调用 Python Kaggle wrapper agent。

### 4.5 合法性保证

全部 23 preset × 2 players = 46 组合已验证：`invalid_rate=0` `budget_violation=0` `step_batched` OK。你不需要在 training loop 里再做合法性检查。

### 4.6 Gen2-Tuned 的 stochastic 模式

部分 tuned variant（community_snipe_aggressive, community_snipe_multisource）默认 `deterministic=False`，会从 top-K 采样而非 always argmax。这增加了训练多样性。如需 eval，可以临时设 `deterministic=True`。

---

## 5. 推荐的训练对手配比 ★

基于 Phase 54C 完整诊断 + H2H 结果：

| 来源 | 权重 | 具体分配 |
|------|------|---------|
| **Gen2-Tuned** | 30% | `community_snipe_aggressive`(12%), `pressure_rush_hard_v2`(8%), `commitment_aware_less_conservative`(5%), `community_snipe_multisource`(3%), `defense_counter_aggressive`(2%) |
| **Gen2 Original** | 15% | `community_balanced_v2_hard`(6%), `community_snipe_hard`(5%), `community_tactical_expand_hard`(4%) |
| **Gen1** | 15% | `pressure_rush_medium`(8%), `greedy_expand_hard`(4%), `balanced_expert_hard`(3%) |
| **Self pool** | 25% | 历史 frozen checkpoints |
| **BC / old policy** | 10% | BC baseline, previous champion |
| **Random / active** | 5% | sanity baseline, exploration |

**核心思路**：
- Gen2-Tuned 提供最强的 rule 压力（community_snipe_aggressive 对 active_random 75% WR）
- Gen2 Original 提供策略多样性（snipe timing, sun-dodge, threat detection）
- Gen1 保留经典 baseline
- Self pool + BC 提供 policy-based 对手
- 5% random 防止策略脱离基础环境

---

## 6. 验证你的接入

```python
import jax
from src.jax_rl.rule_opponents import get_jit_opponent_fn, precompile_all_rules
from src.jax_env.orbit_wars_jax import step_batched
from src.jax_rl.opponents import random_actions

# 1. 预编译全部 rule（一次，~15s）
precompile_all_rules(player=1, num_slots=16, batch_size=64)

# 2. 获取对手函数
fn = get_jit_opponent_fn('community_snipe_aggressive', player=1, num_slots=16)

# 3. 验证 shape
actions = fn(state, jax.random.PRNGKey(0))
assert actions.shape == (B, 16, 3)

# 4. 验证能通过 env
acts_p0 = random_actions(state, 0, jax.random.PRNGKey(1), num_slots=16)
acts_p1 = fn(state, jax.random.PRNGKey(2))
state2 = step_batched(state, acts_p0, acts_p1)
print("OK")
```

---

## 7. 已知限制

1. **仍然偏弱**：最强 rule (community_snipe_aggressive) 对 Gen1 balanced_expert 也只有 25% WR。训练后期仍需 self-pool + champion checkpoint。
2. **无 lookahead**：所有 rule 只基于当前状态打分，不模拟未来。
3. **无 curriculum**：难度固定，不会随训练进度自适应。
4. **仅 2-player**：当前假设 1v1，不支持 FFA。
5. **enemy attack 不足**：即使 tuned variant，enemy_rate 仍然偏低（0.01-0.05），大部分发射仍针对 neutral。
6. **pressure_rush v1 已废弃**：Gen1 的 `pressure_rush_medium/hard` 有严重 bug（98% noop），请用 `pressure_rush_hard_v2` 替代。

---

## 8. 如果遇到问题

### SPS 暴跌
- 检查是否在 inner loop 里重新创建了 opponent 函数
- 检查 `num_slots` 是否变化（不同值会触发重新编译）

### 训练不稳定 / 策略退化
- 增加 Gen2-Tuned 比例（30% → 40%），减少 self-play
- 确保至少保留了 5% random baseline
- 检查 opponent sampling weights 是否 sum to correct

### 想加新 rule
```python
from src.jax_rl.rule_opponents import RuleConfig, _rule_policy_core

my_config = RuleConfig(
    gen=2,
    max_launches=10, send_margin=2.0, reserve_frac=0.08,
    growth_weight=1.5, aggression=0.5, allow_enemy_targets=True,
    snipe_bonus_weight=1.0, counter_attack_bonus=0.5,
    min_source_ships=1.0,
)

def my_rule(state, player, key):
    return _rule_policy_core(state, player, my_config, key, total_slots=16)
```

### 哪个 rule 适合什么场景

| 场景 | 推荐 |
|------|------|
| 早期训练（ep 1-100） | Gen1 expand + random 为主 |
| 中期训练（ep 100-500） | Gen2-Tuned 30% + Gen2 15% + Gen1 15% mix |
| 后期训练（ep 500+） | Self pool 50% + Gen2-Tuned 30% + BC 20% |
| Eval only | `community_snipe_aggressive`, `pressure_rush_hard_v2` |
| 测试防御能力 | `defense_counter_aggressive`, `community_defense_counter_hard` |
| 测试扩张速度 | `tactical_expand_fast`, `greedy_expand_hard` |

---

## 9. 文件速查

| 你想做什么 | 看哪个文件 |
|-----------|-----------|
| 了解所有 rule 策略和参数 | `docs/phase54_jax_rule_opponent_zoo.md` |
| 看实现源码 | `src/jax_rl/rule_opponents.py` |
| 看 H2H 评估结果 | `scripts/phase54b_rule_league_eval.py` 输出 |
| 看 action 诊断数据 | `scripts/phase54c_rule_diagnostics.py` 输出 |
| 看 tuned variant 对比 | `results/phase54_rule_zoo/tuned_h2h_results.json` |
| 看注册表（可机器读取） | `results/phase54_rule_zoo/rule_registry.json` |
| 验证接入是否工作 | `scripts/phase54a_rule_zoo_smoke.py --quick` |

---

*Phase 54 A/B/C 完成 · 2026-06-12*
