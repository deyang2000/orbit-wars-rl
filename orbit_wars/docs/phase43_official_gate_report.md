# Phase 43 Official Gate Report — 2026-06-08

## Champion

**Checkpoint**: `checkpoints/champion_official/phase43_0488_g1g2g3_pass.pkl`
**Source**: `phase43_rob_5m/checkpoint_0488.pkl` (PPO vs robust_shadow_hq, BC-scaled 8-slot init)
**Status**: ✅ All gates passed — first official champion in project history.

## Gate Results

All evaluations use Bernoulli sampling (B0_sample), JAX-batched env seeded from Kaggle layouts.

### G1 — Official Random (≥50% wr, ≤30% draw)

| Metric | Target | Actual |
|--------|--------|--------|
| Winrate | ≥50% | **96.9%** |
| Draw rate | ≤30% | **0.0%** |
| Games | — | 128 |
| Result | — | 124W / 4L / 0D |

### G2 — Official active_random (≥40% wr)

| Metric | Target | Actual |
|--------|--------|--------|
| Winrate | ≥40% | **85.9%** |
| Draw rate | declining | **0.0%** |
| Games | — | 128 |
| Result | — | 110W / 18L / 0D |

### G3 — Shadow Gate (≥10% wr vs heuristic_hq, robust_hq)

| Opponent | Target | Actual | Games |
|----------|--------|--------|-------|
| robust_shadow_hq | ≥10% | **68.8%** | 64 (44W/19L/1D) |
| heuristic_shadow_hq | ≥10% | **79.7%** | 64 (51W/13L/0D) |

## Decode Strategy: Bernoulli Sampling Is The Champion Behavior

Phase 41C (Top-K decode ablation) tested 4 decode modes at 128 games each:

| Mode | vs random | vs active_random | acts/step |
|------|-----------|------------------|-----------|
| **B0 Bernoulli** | **96.9%** | **85.9%** | **1.0** |
| B1 top-2 | 89.1% | 70.3% | 1.9 |
| B2 top-3 | 88.3% | 64.1% | 2.7 |
| B3 adaptive | 74.2% | 57.0% | 5.9 |

**Key finding**: Forcing more slots to launch monotonically degrades performance.
The policy learned to be highly selective (1.0 actions/step) because each launch
is a high-quality decision. This is not a failure mode — it is the optimal
behavior for this policy. Sparse Bernoulli decode is the champion strategy.

## Agent Characteristics

- **Action rate**: ~1.0 actions/step (highly selective)
- **Draw rate**: 0% across all opponents (no timeout issues)
- **Early expansion**: owned@100 = 6.9–7.8 planets
- **Terminal dominance**: owned_end = 26–28 planets
- **Invalid actions**: 0 observed

## Architecture

- 8-slot PPO policy with BC-scaled initialization (heuristic shadow clone, act_head × 0.08)
- Trained against robust_shadow_hq for 5M samples
- Shaped reward: terminal=0.25×, capture/loss penalties (no ship/fleet deltas)
- LR=1e-5, ppo_epochs=3, ent_coef_act=0.01, act_rate_penalty=0.005

## Decision

**PROMOTED** as official champion. This checkpoint serves as the baseline for
all future comparisons. Do not overwrite.

## Next Steps

1. KL act-head anchor (anti-decay) — prevent actP saturation in future training
2. Multi-opponent PPO with lb1224 shadow in opponent pool
3. Official Kaggle submission when ready
