# Route 1: BC Warm-Start PPO — Feasibility Report

**Date**: 2026-05-30  
**Decision**: PENDING

## 1. Methodology

BC encoder weights → PlanetPolicy with re-initialized target/value heads → PPO with KL-to-BC regularization.

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 0 | BC checkpoint sanity check | DONE |
| Phase 1 | Short PPO smoke test (25 updates) | RUNNING |
| Phase 2 | Parallel KL sweep via ACP (5 variants) | PENDING |
| Phase 3 | Go/No-Go decision | PENDING |

## 2. Phase 0: BC Baseline

| Metric | Value |
|--------|-------|
| BC checkpoint | bc_heuristic (val_acc=32.78%, hidden=256) |
| Architecture | Encoders load 12/12 keys, value_head new (4 missing) |
| Logit health | Mean=-3.8e8 (extreme noop collapse) |
| Head re-init | Mean=-0.01 (clean, noop bias gone) |

| Opponent | WR | Mean Reward |
|----------|----|-------------|
| random | 0.950 | +0.90 |
| heuristic | 0.000 | -1.00 |
| lb1224 | 0.000 | -1.00 |
| launch_safety | 0.000 | -1.00 |
| marco_dg_v3 | 0.000 | -1.00 |

**BC baseline ELO**: ~1112 (confirmed)

## 3. Phase 1: PPO Smoke Test

### Training config
- Updates: TBD
- KL coef: TBD
- Opponent: random (training)

### Learning curve
| Update | Loss | Policy Loss | Value Loss | Entropy | KL |
|--------|------|-------------|------------|---------|-----|
| ... | | | | | |

### Eval results
| Update | Opponent | WR | Mean Reward |
|--------|----------|----|-------------|
| ... | | | | |

## 4. Phase 2: KL Sweep

| Variant | KL Config | Final WR vs random | Final WR vs heuristic | Trend |
|---------|-----------|-------------------|-----------------------|-------|
| kl_none | 0.0 | | | |
| kl_weak | 0.01 | | | |
| kl_medium | 0.1 | | | |
| kl_strong | 1.0 | | | |
| kl_anneal | 1.0 → 0.01 | | | |

## 5. Decision Criteria

**Go (commit to long training)** if:
- [ ] PPO with KL regularization shows >10% win rate improvement over BC baseline
- [ ] At least one KL variant reaches WR > 0.0 vs heuristic
- [ ] Learning curve shows monotonic improvement (not oscillating)
- [ ] KL regularization prevents catastrophic forgetting (WR vs random stays ≥ 0.6)

**No-Go (abandon RL route)** if:
- [ ] All KL variants fail to improve over BC baseline
- [ ] Training is unstable (loss oscillates, value diverges)
- [ ] KL regularization either does nothing (KL=0) or freezes learning (KL too high)
- [ ] Policy collapses to noop even with re-initialized head

## 6. Recommendation

TBD — pending Phase 1 and Phase 2 results.
