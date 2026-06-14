# Phase 53-57 Status Report — 2026-06-13

## TL;DR

PPO 管线已完整搭建（SPS 22→300, 13.6×），JAX-Kaggle 物理 parity 已修复，但训练出的策略在 Kaggle 真环境 vs 社区 agent (heuristic/robust/lb1224) 仍为 **0% WR**。核心瓶颈：**JAX rule zoo 对手缺乏 look-ahead planning，与 Kaggle 社区 agent 存在代差**。

---

## 一、已完成

### 性能工程
| 阶段 | 技术 | rollout_sps | vs 基线 |
|------|------|-------------|---------|
| L0 | Python env, per-P-group | 22 | 1× |
| L1 | P_MAX=48, fixed batch | 95 | 4.3× |
| L2 | JAX step_batched | 174 | 7.9× |
| B=64 | batch scale | 273 | 12.4× |
| Production | self-play, MB=64, ent=0.005 | 300 | 13.6× |

### 训练管线
- `scripts/phase53c_selfplay.py` — 纯 self-play (sp_v6: 511K, stable)
- `scripts/phase54b_rule_aware_league.py` — JAX rule zoo + adaptive weights
- `scripts/phase57_learnability_league.py` — WR-band curriculum (v2: 200K completed)
- `scripts/phase53d_kaggle_test.py` — Kaggle 真环境 agent wrapper
- `src/jax_rl/rule_opponents.py` — 23 个预设 JAX rule 对手 (Gen1 + Gen2 + Hard+)

### Parity 审计 (Phase 56)
- 发现 `angular_velocity` 硬编码 0.035（Kaggle 随机 0.025-0.048）→ 已修复
- 发现 `episode_seed` 未传递导致 comet 不同 → 已修复
- 修复后 100 场景 × 300 步：89%+ 完全一致，剩余差异为 step 计数器和 minor fleet

---

## 二、实验结果汇总

| 实验 | 训练对手 | 步数 | rule_avg | vs active_random | vs 社区 agent (Kaggle) |
|------|---------|------|----------|-----------------|----------------------|
| sp_v6 | pure self-play | 511K | — | 73.4% | — |
| E1 (adaptive) | random/active/bc/self | 310K | — | **81.2%** best | vs heuristic: 1.6% |
| D2 (deterministic) | self/bc/active/random | 211K | — | 65.6% | — |
| 54B (rule-aware) | Gen1 rules + core | 218K | 66% | 75.0% | — |
| Phase55 (elite) | Gen2 15 rules | 217K | 55% | 70.3% | 0.0% |
| Phase55 (parity-fixed) | Gen2 + physics fix | 204K | 40-53% | 67.2% | **0.0%** |
| Phase57 v2 (curriculum) | learnability bands | 204K | 40-53% | 59.4% | — |

**规律**：JAX 内部 rule_avg 和 Kaggle 真环境 WR 之间无相关性。JAX 赢再多，Kaggle 还是 0%。

---

## 三、已知问题

1. **JAX rule zoo 缺少 look-ahead**：所有 rule 对手基于单步打分，无多步规划、无 snipe timing、无 source depletion punish。社区 agent (heuristic/robust/lb1224) 有 ~115 步 sim horizon。
2. **ppo_epochs=4 反复 OOM**：MB=64 时 4-epoch PPO 分配 6+GB 显存失败。未成功验证多 epoch 效果。
3. **Reward shaping 未跑通**：累计 vs 单步 reward bug + silent crash，4 次尝试均未完成一轮 eval。
4. **hidden=512 未验证**：encoder-policy 维度耦合导致 shape mismatch，放弃。
5. **Kaggle eval 反复返工**：obs 格式不兼容、agent 返回空 action、JAX CPU 超时——缺乏 preflight 机制。

---

## 四、文件清单

| 文件 | 用途 | 状态 |
|------|------|------|
| `scripts/phase53a_one_update_lockstep.py` | 性能分析 + profiler + parity | ✅ |
| `scripts/phase53c_selfplay.py` | 纯 self-play PPO | ✅ 稳定 |
| `scripts/phase53d_kaggle_test.py` | Kaggle agent wrapper | ⚠️ 需 preflight |
| `scripts/phase53e_kaggle_full_eval.py` | 批量 Kaggle 评测 | ⚠️ obs 格式 bug 已修 |
| `scripts/phase54b_rule_aware_league.py` | 自适应 rule league | ✅ 主力 |
| `scripts/phase56_kaggle_jax_parity.py` | Kaggle-JAX step 对比 | ✅ |
| `scripts/phase57_learnability_league.py` | WR-band 课程学习 | ⚠️ reward shaping 未跑通 |
| `src/jax_rl/rule_opponents.py` | 23 JAX rule 对手 | ✅ |
| `src/jax_rl/adaptive_league.py` | 自适应对手池 | ✅ |

---

## 五、下一步方向（供讨论）

1. **给 JAX rule 加 look-ahead**：`RuleConfig` 已有 `SIM_HORIZON` 概念但未启用。让 rule 对手模拟 N 步后再打分。
2. **BC from Kaggle traces**：收集 heuristic vs robust 的对局 trajectory，用 BC 把策略拉到 ~1200 ELO，再 PPO fine-tune。
3. **修 reward shaping + ppo_epochs=4**：先把 crash 修掉，验证这两个已知有效的 RL 技术。
4. **Kaggle 在线 PPO**：直接用 Kaggle env 做 rollout（牺牲速度，换取真实物理）。
5. **换更大模型**：512 hidden + 更深 MLP，从 BC 重新 warm-start。
