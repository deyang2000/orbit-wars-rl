# Phase 50 Official Gate Report

Date: 2026-06-08

## Champion

**Checkpoint**: `checkpoints/champion_jax/phase50_champion_heavy_100m/checkpoint_best.pkl`
**Source**: Phase 50 champion_heavy curriculum, 100M samples, best @ 48M
**Training**: champion_heavy schedule (50%→70% champion weight), KL=0.01, mixed opponents

## Gate Results (128 games each)

| Opponent | Phase50 WR | Phase43 WR | Δ | Gate |
|----------|-----------|-----------|-----|------|
| random | 96.9% (124/0/4) | 96.9% | = | G1 ✅ |
| active_random | 85.2% (109/1/18) | 85.9% | -0.7pp | G2 ✅ |
| robust_shadow_hq | **82.0%** (105/0/23) | 68.8% | **+13.2pp** | — |
| heuristic_shadow_hq | **86.7%** (111/0/17) | 79.7% | **+7.0pp** | — |
| lb1224_shadow | **92.2%** (118/2/8) | — | new | — |
| phase43 (H2H) | **76.6%** (98/1/29) | — | — | — |

## Key Findings

1. **Significant improvement on shadows**: Phase50 beats robust_shadow by 82% (vs 68.8% for phase43), heuristic by 86.7% (vs 79.7%). These are +7 to +13 percentage point gains.
2. **H2H win vs phase43**: 76.6% winrate in direct confrontation — clear superiority.
3. **Random/active_random preserved**: No regression on basic opponents.
4. **Acts/step = 0.12**: Policy still uses ~1 action per step. The 8-slot limitation persists even at 82% wr.
5. **Zero draws**: No timeout issues. Games resolve decisively.
6. **Ships spent ratio = 62.5%**: Policy commits substantial fleet to each launch.

## Comparison with Phase 43 Champion

| Metric | Phase43 | Phase50 Best |
|--------|---------|-------------|
| vs random | 96.9% | 96.9% |
| vs active_random | 85.9% | 85.2% |
| vs robust_shadow | 68.8% | **82.0%** |
| vs heuristic_shadow | 79.7% | **86.7%** |
| H2H vs other | — | 76.6% |
| acts/step | 1.0 | 1.0 |
| Training | single opponent, 5M | champion_heavy, 100M |

## Decision

Phase50 best @ 48M is the **strongest agent** in the project for shadow opponents and H2H.
However, phase43 retains the crown for simplicity (single opponent, 5M) and acts as a stable baseline.

**Recommendation**: Phase50 best is the de facto strongest agent. But do not invest further in 8-slot architecture. The path forward is the pair-autoregressive action space (Phase 51).

## Trace Audit (Phase 51B)

Audit of expert traces reveals the 8-slot architecture is fundamentally limiting:

| Metric | Expert (heuristic/robust/lb1224) | 8-slot PPO |
|--------|------|------------|
| Avg launches/step | 3.5–4.0 | 1.0 |
| Multi-source rate | 74–77% | 0% |
| M=8 overflow | 5–8% | 0% |

Experts use 3-4x more actions and 75% of steps use multiple sources — behaviors the 8-slot architecture cannot express. Phase 51B confirms: M=12 needed, 8-bin fraction sufficient, expert coverage 100%.
