# Phase 52 Summary — 2026-06-08

## 目标

从 8-slot 独立决策切换到 Pair-Autoregressive 动作空间，突破 1-launch/step 天花板。

---

## 已完成

### Phase 50: Champion Heavy 100M
- Best wr **82.0%** @48M vs phase43（项目最高）
- 但仍是 1 launch/step，actP p99 最终饱和到 0.998

### Phase 51A: Toy Correctness — ✅
- PairPolicy 核心代码：`pair_policy.py`，19/19 测试通过
- Forward pass、mask、JIT、batch 一致性全部验证

### Phase 51B: Trace Audit — ✅
- 专家 (heuristic/robust/lb1224) **3.5-4.0 launches/step，75% 多源率**
- M=12 需要，8-bin fraction 够用，覆盖率 100%

### Phase 51C: BC 单对训练 — ✅
- 50K 样本，10 epochs，1270 samples/s
- BC loss 6.49→5.79，vs random 56.2% wr
- 但仅训练了每步第一个 pair，launches=1

### Phase 51D: PPO Smoke — ✅
- BC init + rollout + GAE + update 集成通过
- No NaN, loss 下降，但 launches 仍=1

### Phase 52: Autoregressive BC — 🔄 进行中
- v2: 完整序列训练 (MAX_PAIRS=8)，首次出现 ≥2 launches (12.5%)
- v6: **修复 masked CE**（loss 正常 57→51.5），512 state eval：
  - mean=1.21, max=**5**, ≥2=18%, ≥3=**2.3%**
  - 首次突破 max=5 和 ≥3>0%

---

## 当前阻塞

### 1. Budget-Aware Teacher Forcing 未工作
v52C 尝试 precompute budget_seq，但 loss 从 51 跳到 23K（300x 恶化）。
JIT 编译中 mask 构建与 numpy audit 不一致，导致预算更新后大量合法 pair 被错误 mask。

### 2. Launches 距离 Gate 还很远
| 指标 | 当前 v6 | Gate 目标 |
|------|---------|-----------|
| mean launches | 1.21 | ≥2.5 |
| ≥2 rate | 18% | ≥50% |
| ≥3 rate | 2.3% | ≥25% |
| multi-source rate | ~0% | ≥35% |

### 3. 多源率 = 0
即使有 2 次发射，也来自同一个源星球（分进合击），非多源围点。

---

## 下一步

### P0: 修复 Budget-Aware BC
- v6 方案（初始 budget + masked CE + fraction CE）已验证可行
- 需要在 JIT loss 中正确更新 budget——当前挑战是 JIT 编译的数值稳定性
- 备选：不更新 budget，改为 step-reweight（后续位置 loss 权重更高，弥补 budget 不准确的影响）

### P1: 扩大训练数据
- v6 仅 50K/5 epochs，远不够
- 扩到 200K+ 样本、10+ epochs

### P2: 仅做 PPO 接口 smoke
- evaluate_actions parity 验证
- 不做性能型 PPO

### P3: Gate 达标后才进入 PPO
- launches/step ≥ 2.5, ≥2 rate ≥ 50%, ≥3 rate ≥ 25%, multi-source ≥ 35%

---

## 关键文件

| 文件 | 用途 |
|------|------|
| `src/jax_rl/pair_policy.py` | PairPolicy: init, forward, mask, sample, evaluate |
| `scripts/phase52b_budget_aware_bc.py` | BC 训练 (masked CE, v6 可用) |
| `scripts/phase52c_budget_seq_bc.py` | BC 训练 (budget_seq, 有 bug) |
| `scripts/phase52b_diagnose.py` | 诊断脚本 |
| `checkpoints/phase52b_budget_aware_bc/bc_best.pkl` | v6 BC checkpoint |
| `checkpoints/phase52_autoregr_bc/bc_best.pkl` | v2 BC checkpoint |

---

## 核心教训

1. **Masked CE 是关键**：未 mask 的 CE 会让 invalid pair 占满 softmax 分母，loss 爆炸到 40K。修复后正常（~50）。
2. **Budget 更新在 JIT 中极难正确**：precomputed budget_seq 可以保证 numpy 端正确（100% legal），但 JIT 编译后 mask 表现不一致。
3. **JIT 调试困难**：每个 epoch 编译 5-7 分钟，迭代慢。应该用更小的 MAX_L 或 batch 先验证正确性。
