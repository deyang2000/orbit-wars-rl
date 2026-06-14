# 行动空间重新设计提案

Date: 2026-06-08 | Status: 待评估

---

## 1. 问题陈述

### 1.1 当前架构：8槽位独立决策

每个槽位独立执行 `act/noop → source → target → fraction`。槽位间仅通过源星球舰船预算交互（槽位i用掉了星球的船，槽位i+1就不能再用）。

```
Forward: global_emb + slot_emb → act_logits[0..7]
         每个槽位: argmax(source_mask) → argmax(target) → argmax(fraction_bins)
```

### 1.2 实际学习到的行为

经 phase43-50 全部实验验证，policy 始终收敛到：
- **每步 1.0 个有效行动**
- **1 个源星球 → 1 个目标星球**
- **actP p01=0.000, p99→0.95+（饱和）**

这不是调参能解决的——是行动空间的结构性限制。

### 1.3 无法表达的战略模式

| 战略 | 描述 | 当前能否表达 | 
|------|------|-------------|
| 围点打援 | 多源聚火打一个目标 | ❌ |
| 分进合击 | 一个源分兵打多个目标 | ❌ | 
| 声东击西 | 主力+佯攻配合 | ❌ |
| 蚕食扩张 | 多线同时占领中立星 | ❌ |

---

## 2. 新架构：全配对抗分 (All-Pairs Scoring)

### 2.1 核心思想

不再逐槽位独立决策。每步对所有可能的 (源星球, 目标星球) 配对生成全局 score，取 top-K 高分配对执行。

```
输入:  P 个星球 → 编码为 planet_emb [P, H]
      全局特征 → global_emb [H]
      
配对编码: 对每个有效配对 (src_i, tgt_j):
      pair_emb = [planet_emb[i], planet_emb[j], planet_emb[i]-planet_emb[j], distance, strength_ratio, global_emb]
      
配对打分: score_ij = MLP(pair_emb) → 标量 [0, 1]

Top-K 选择: 选 score 最高的 K 个配对
      掩码约束: src 必须为己方 & 有舰船 & active; tgt 必须 active; src≠tgt

舰船分配: 对每个源星球，其发出的舰船按 softmax(score) 比例分配给各目标
```

### 2.2 计算流程

```
Step 1: 特征提取
  planet_feats [B, P, 10] → planet_emb [B, P, H]    (同当前)
  global_feats [B, 7]      → global_emb [B, H]       (同当前)

Step 2: 配对构建
  有效配对 = {(i,j) | owned[i] & active[i] & ships[i]≥1 & active[j] & i≠j}
  pair_emb = concat(src_emb, tgt_emb, src-tgt_diff, distance, ships_ratio, global)

Step 3: 配对打分
  score_raw = PairMLP(pair_emb) → [B, P, P]  稀疏矩阵
  score = sigmoid(score_raw) × mask  (无效配对=0)

Step 4: Top-K 选择
  K = min(owned_planet_count + 1, max_pairs)  自适应
  选 score 最高的 K 个配对

Step 5: 舰船分配
  对每个源星球 i:
    targets_of_i = {(i,j) 被选中的配对}
    total_score = sum(score[i, targets])
    ships_to_j = ships[i] × score[i,j] / total_score × temperature

Step 6: 角度计算
  每个配对: angle = arctan2(tgt_y - src_y, tgt_x - src_x)
```

### 2.3 参数规模估算

| 组件 | 当前 (8-slot) | 新架构 (All-Pairs) |
|------|-------------|-------------------|
| planet_encoder | 256 hidden | 同 (不变) |
| global_encoder | 256 hidden | 同 (不变) |
| slot_emb | [8, 256] = 2048 | 移除 |
| act_heads | [256, 8, 1] = 2048 | 移除 |
| source_proj | [256, 256] = 65K | 移除 |
| target_proj | [256, 256] = 65K | 移除 |
| fraction_net | ~130K | 移除 |
| **pair_mlp** | — | ~50K (新增) |
| value_net | ~130K | 同 |
| **总参数** | ~650K | ~380K (**省 40%**) |

新架构实际参数更少——配对打分 MLP 替代了 4 个独立 head。

### 2.4 关键设计决策

**A. K 的选择：自适应 vs 固定**

```
K_adaptive = min(max(1, num_owned_planets), max_pairs)
```

- 前期 1 个星球时 K=1，后期 10 个星球时 K=11
- max_pairs 硬上限建议 8-12（限制最大发射数）

**B. 舰船分配：比例分配 vs 离散分档**

比例分配（按 score 比例）比当前 8 档离散分档更灵活：
- 当前: ships ∈ {2.5%, 7.5%, 15%, 27.5%, 42.5%, 62.5%, 87.5%, 100%}
- 新方案: ships = 连续值，由 score 比例决定

**C. 稀疏性控制**

不希望变成"所有星球都发射"。两个机制：
1. **score_threshold**：score < θ 的配对不选（θ 可学习或固定 0.3）
2. **entropy_regularization**：配对数越多熵越高 → 自然惩罚过度发射

**D. 训练中的探索**

PPO 需要概率分布来采样：
- 当前: act~Bernoulli(p), src~Categorical(logits), tgt~Categorical, frac~Categorical
- 新方案: K~Categorical(K_logits), 然后 K 次 src~Categorical(score_i/sum), tgt~Categorical

或者在配对层面做 Gumbel-Softmax Top-K 采样。

---

## 3. 预期收益

### 3.1 解决的已知问题

| 问题 | 当前 | 新方案 |
|------|------|--------|
| actP 饱和 | p99→0.95+，不可控 | 无 act head，自然避免 |
| 单源发射 | 永远 1 个源 | 自适应 K，多源成自然行为 |
| 熵崩溃 | 槽位熵 → 0 | 配对熵更高（组合空间大） |
| 训练退化 | KL=0.01 锁死天花板 | 更大的行动空间 → 更多学习信号 |

### 3.2 战略能力

| 能力 | 实现方式 |
|------|----------|
| 围点打援 | 多个 src→同一 tgt 获得高分 |
| 分进合击 | 同一 src→多个 tgt 获得高分 |
| 蚕食扩张 | 多对 (src, neutral_tgt) 同时高分 |
| 防守反击 | 不发射也是合法策略（K=0 或无高分配对）|
| 声东击西 | 高 score 主攻 + 低 score 佯攻（如果 K 足够大）|

---

## 4. 风险与未决问题

### 4.1 计算效率

- 配对矩阵 [B, P, P] 对于 P=48 是 2304 个配对
- 但有效配对 ≈ owned×active ≈ 3×48 = 144（96% 稀疏）
- **需实现稀疏矩阵操作**，否则计算量比当前大 20 倍
- 预计 SPS 从 28K 降到 15-20K（可接受）

### 4.2 PPO 训练稳定性

- 新的 action space 需要新的 log_prob 计算和熵估计
- Gumbel-Softmax Top-K 在训练早期可能不稳定
- **建议先用 BC 在新 action space 上预训练**，再 fine-tune PPO

### 4.3 训练数据

- 现有 traces 是旧 action space 格式，无法复用
- 需要重新收集专家 traces（heuristic/robust/lb1224）
- 或直接用 phase43 champion 在新 action space 上做 BC 蒸馏

### 4.4 Gate 0 验证

- 新架构需要完整的正确性套件：
  - log_prob 一致性（sample vs evaluate）
  - 多槽位 parity
  - JAX-Kaggle 状态一致性
- 这些已验证的基础设施需要适配新 action space

---

## 5. 实施路线

### Phase A: 最小可行原型 (1-2天)
1. 实现 `PairPolicy`: forward + sample + evaluate
2. 在 3-planet 玩具环境验证 log_prob 一致性
3. 跑 Gate 0 全套

### Phase B: BC 蒸馏 (半天)
1. 用 phase43 champion 生成 traces（在 Kaggle env）
2. 将原始动作空间映射到配对格式
3. BC 训练新策略，验证能复现 ~60% champion 性能

### Phase C: PPO 训练 (1天)
1. 单对手 PPO (vs robust_shadow) 5M 测试
2. 混合对手 + KL anchor 5M 测试
3. 对比当前最佳

### Phase D: 正式评估
1. 官方 Gate 评估
2. 与 phase43/phase50 对比
3. 决定是否替换当前 champion

---

## 6. 决策要点

**如果同意这个方向，第一步只需实现 `PairPolicy` 类（约 300 行代码），不影响现有任何训练管线。**

- ✅ 向后兼容：现有 8-slot 策略继续可用
- ✅ 渐进迁移：先在新架构上验证 BC，再 PPO
- ✅ 可回滚：如果新架构不及预期，恢复到 8-slot 即可
- ⚠️ 需要重新收集训练数据
- ⚠️ SPS 预计降低 30-40%
