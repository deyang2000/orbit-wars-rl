# Phase 44-47: Mixed Opponent + KL Anchor Ablation Report

Date: 2026-06-08

## Summary

Mixed-opponent PPO (robust/heuristic/lb1224 shadows) + KL act-head anchor tested across
4 KL coefficients at 2M–20M scale. KL=0.01 is the sweet spot — prevents catastrophic
decay while allowing learning. Stronger KL suffocates learning; no-KL causes early collapse.

## Experiment Matrix

| Phase | KL coef | Samples | Init | Best wr | Final wr | Pattern |
|-------|---------|---------|------|---------|----------|---------|
| 44 | 0.01 | 2M | BC-scaled | **73.4%** @1.5M | 67.2% | peak→mild decay |
| 45 | 0.01 | 20M | phase44 best | 70.3% @5M | 62.5% | plateau 60-70% |
| 47a | 0.0 | 5M | BC-scaled | 71.1% @500K | 50.8% | spike→crash |
| 47b | 0.03 | 5M | BC-scaled | 62.5% @3M | 21.9% | stuck→collapse |

All runs: mixed opponents (robust 34% / heuristic 33% / lb1224 33%), shaped reward
(terminal=0.25, shaped=15), BC-scaled 8-slot init, eval vs phase43 champion (128 games).

## Detailed Learning Curves

### KL=0.01 (Phase 44+45) — Sweet Spot

```
Samples    WR
      0   17.2%  (BC init)
  500K    56.2%  (+39pp)
  1.0M    51.6%  (dip)
  1.5M    73.4%  ← PEAK
  2.0M    67.2%  (-6pp)
  5.0M    70.3%  (recovery)
 10.0M    67.2%
 15.0M    60.2%
 20.0M    62.5%  (stable plateau)
```

actP p99: 0.78 @2M → 0.98 @5M → 0.998 @10M+. Saturated but no performance collapse.
Entropy: 4.0 → 2.0 → 0.9 (slow collapse, not catastrophic).

### KL=0.0 (Phase 47a) — Too Weak

```
Samples    WR
  500K    71.1%  ← spike (fast learning)
  1.0M    57.8%  (-13pp crash)
  1.5M    61.7%
  3.0M    64.1%
  5.0M    50.8%  (decaying)
```

Classic peak-and-decay at accelerated timescale. Without KL anchor, policy overshoots
actP immediately, collapses within 500K samples.

### KL=0.03 (Phase 47b) — Too Strong

```
Samples    WR
  500K    58.6%  (slow start)
  1.0M    52.3%
  1.5M    60.9%
  3.0M    62.5%  ← brief plateau, then crash
  3.5M    37.5%
  5.0M    21.9%  (total collapse)
```

Strong KL anchor prevents the policy from moving away from the reference (phase43
champion). The champion's actP distribution (p01=0.00, p99~0.58, very selective)
is too conservative for the BC-init policy to learn from — the anchor locks it in place.

## What We Learned

1. **KL anchor prevents catastrophic decay** — with KL=0.01, wr stays >60% at 20M
   vs previous single-opponent runs that crashed to 37%. This is a genuine breakthrough.

2. **actP saturation is delayed but not prevented** — p99 still reaches 0.998 by 10M,
   but the performance impact is much milder (plateau vs crash).

3. **KL coefficient has a narrow effective range**:
   - 0.0: spike-and-crash
   - 0.01: stable learning with mild decay ← BEST
   - 0.02: not tested yet
   - 0.03: suffocates learning, locks policy to reference

4. **Mixed opponents provide natural regularization** — the 3-shadow mixture prevents
   the policy from overfitting to a single opponent's weaknesses.

5. **BC-scaled init is necessary** — random init never learned in earlier experiments.

## Champion Baseline (Phase 43)

For reference, the official champion (single-opponent vs robust_shadow_hq, no mixed
opponents, no KL anchor):

| Opponent | Games | WR |
|----------|-------|-----|
| random | 128 | 96.9% |
| active_random | 128 | 85.9% |
| heuristic_shadow_hq | 64 | 79.7% |
| robust_shadow_hq | 64 | 68.8% |

The champion outperforms all mixed-opponent variants in absolute terms, but was
trained against a single frozen opponent. Mixed-opponent training trades peak
performance for stability and generalization.

## Open Questions

1. **KL=0.02**: untested intermediate value
2. **KL + higher ent_coef_act (0.02-0.03)**: combined regularization
3. **Adaptive KL**: start at 0.03, decay to 0.01 over training
4. **Per-opponent winrate tracking**: is the policy equally good against all 3 shadows?
5. **B=512 scaling**: for 100M+ runs where init overhead is amortized
6. **Self-play snapshot in opponent mix**: add past checkpoints as opponents

## Files

| Artifact | Path |
|----------|------|
| Champion | `checkpoints/champion_official/phase43_0488_g1g2g3_pass.pkl` |
| Phase44 best | `checkpoints/champion_jax/phase44_mixed_opponents_2m/checkpoint_best.pkl` |
| Phase45 final | `checkpoints/champion_jax/phase45_mixed_20m/checkpoint_final.pkl` |
| Phase47a (KL=0) | `checkpoints/champion_jax/phase47_kl0_5m/checkpoint_final.pkl` |
| Phase47b (KL=0.03) | `checkpoints/champion_jax/phase47_kl003_5m/checkpoint_final.pkl` |
| lb1224 shadow | `checkpoints/zoo_distill/lb1224_shadow_8slot_scaled.pkl` |
| KL anchor code | `src/jax_rl/ppo.py` (ppo_loss), `scripts/_champion_fixed_opponent_probe.py` |
