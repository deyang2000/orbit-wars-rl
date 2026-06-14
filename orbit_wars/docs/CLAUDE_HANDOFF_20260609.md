# Claude Handoff — Orbit Wars Phase 52 (Pair-Autoregressive Action Space)

Date: 2026-06-09

## Environment

```bash
source /home/lyf/anaconda3/etc/profile.d/conda.sh
conda activate body4d
cd /mnt/data1/orbit_wars
```

Python: `/home/lyf/anaconda3/envs/body4d/bin/python` (JAX 0.10.1, 2× NVIDIA A6000)

## Mission

实现 Pair-Autoregressive 动作空间，突破 8-slot 架构的 1-launch/step 天花板。

**当前状态：核心逻辑已全部验证正确。Budget-Seq BC 训练首次跑通（loss 正常，无 NaN）。速度是最后瓶颈——正在优化 batch 大小以平衡编译时间和训练速度。**

## 已完成 & 已验证

### Phase 50: 8-slot 极限
- champion_heavy 100M, best wr **82.0%** @48M（项目最高）
- 但仍是 1 launch/step，actP p99→0.998
- 结论：8-slot 已到结构极限

### Phase 51A: PairPolicy Toy Correctness — ✅ 19/19
- `src/jax_rl/pair_policy.py` — 核心正确
- forward/mask/JIT/batch 全部通过

### Phase 51B: Trace Audit — ✅
- 专家 (heuristic/robust/lb1224) 3.5-4.0 launches/step, 75% 多源率
- M=12 需要，8-bin fraction 足够

### Phase 51C: BC 单对训练 — ✅（但仅训练了第一个 pair）
- 50K samples, 1270 samp/s, loss 5.79

### Phase 52G: JIT Parity Fix — ✅ **关键里程碑**
- `scripts/phase52g_jit_parity.py` — 8/8 passed
- **A(Args JIT) = B(Closure JIT) = C(Reference non-JIT) = 1.46**
- `scripts/phase52g_abc_test.py` — 三者完全一致（diff=0.0）
- **根因发现**：归一化 bug（除以活跃位置数 ~3 而非 M=12）

### Phase 52: Bisection Debug — ✅
- `scripts/phase52e_bisect_debug.py` — B=4→64 全通过
- CE 2.44→4.95, 无爆炸

### Phase 52H: Budget-Seq BC Training — ✅ **首次跑通**
- `scripts/phase52h_final.py` — **7 个 P 值全部编译成功，loss 正常**
- 编译 269s, P=20..44 loss=0.77-3.23（全部正常，无 255M/703M）
- Epoch 1: loss=3337, 2284s（速度慢——见下方瓶颈分析）

### Phase 52H Fast: Batched Forward — ⚠️ OOM
- `scripts/phase52h_fast.py` — B=64 OOM（需 244GB），改为 B=32
- 编译通过（779s），但首 epoch 运行时 OOM（GemmFusion 196MB 分配失败）
- 当前 B=32，待测试

## 当前瓶颈 & 已知解决方案

### 瓶颈：Python for-loop inside JIT 导致巨大图
`phase52h_final.py` 成功但极慢（2284s/epoch）——每个 batch 在 JIT 内循环 B=16 次 × M=12 次 = 192 次 B=1 的 forward pass。

### 方案 A：B=16 继续跑（已验证可行）
编译 269s，训练 ~38min/epoch。慢但一定正确。改 `EPOCHS=5` 直接跑完。

### 方案 B：B=32 batched forward（当前 OOM，需调试）
`phase52h_fast.py` B=32 编译通过，运行时 OOM。可能原因：
- JIT 函数内 Python for-loop 导致 XLA 无法融合内存
- 或者是 `compute_pair_logits` FULL batch 在 12 个位置重复调用导致 12 份副本

**建议修复**：改为每个位置只调用一次 `compute_pair_logits`，然后 per-sample 索引——phase52h_fast 已经是这个模式。OOM 可能是 B×P×P 的 pair logits 在 JIT 内被复制了 12 次。试试 `jax.checkpoint` 或减小 M。

### 方案 C：梯度累积（最快实现，中等速度）
```python
# Python loop over samples (B=1 JIT) → accumulate grads → update once
# B=1 JIT fast to compile (~10s), B=64 accumulation, ~1 update/B steps
```

### 方案 D：真正的 batched loss（最优，需要重写）
不用 Python for-loop，直接数学上 batched：
```python
# pm = sm_b[:, pos]  # [B]
# pl [B,P,P] → pair CE = -pm * gather(log_softmax, pair_ids)  # [B]
# frac CE = -pm * gather(log_softmax(fraction), frac_ids)  # [B]  
# loss = (pair_CE + frac_CE).mean(where pm>0) / M
```
这是真正的高效实现——1 个 kernel，无 Python loop。但之前 batched 版本有归一化 bug（已定位修复），需要重新实现并验证。

## 关键文件

| 文件 | 用途 | 状态 |
|------|------|------|
| `src/jax_rl/pair_policy.py` | PairPolicy: forward, mask, budget, sample | ✅ 19/19 tests |
| `scripts/phase52g_jit_parity.py` | JIT parity verification | ✅ 8/8 passed |
| `scripts/phase52g_abc_test.py` | A/B/C loss comparison | ✅ 1.46=1.46=1.46 |
| `scripts/phase52e_bisect_debug.py` | B=4→64 bisection | ✅ All pass |
| `scripts/phase52h_final.py` | Budget-seq BC (B=16, works!) | ✅ Correct, slow |
| `scripts/phase52h_fast.py` | Budget-seq BC (B=32, batched) | ⚠️ OOM at runtime |
| `scripts/phase52h_quick.py` | Quick B=16 P=32 test | ❌ Data load bug |

## 验证过的正确结论

1. **Budget-seq 逻辑完全正确**：111/111 debug assertions + bisection B=4→64 all pass
2. **JIT parity 完全修复**：A=B=C=1.46
3. **Masked CE 必须**：不 mask invalid pair 会导致 loss 爆炸
4. **归一化必须除以 M**：之前的 19K/703M loss 是因为除以活跃位置数而非 M=12
5. **B=16 closure-JIT 训练跑通**：7 P 值 loss 0.77-3.23 全部正常

## 建议下一步

1. **立即可做**：提高 `phase52h_final.py` 的 EPOCHS 到 5-10，B=16 虽然慢但能完整训练
2. **短期优化**：方案 C（梯度累积）最易实现，B=1 JIT + B=64 accumulation
3. **长期最优**：方案 D（真正 batched loss），无 Python loop，但需要重写 loss 函数并重新验证 parity
