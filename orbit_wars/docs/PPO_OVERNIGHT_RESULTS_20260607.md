# PPO Overnight Results — 2026-06-07

## Summary

**Breakthrough**: BC-scaled init + conservative shaped reward produces the strongest learned policy ever (wr=0.71 vs frozen heuristic clone). Decision: promote 2M checkpoint, diagnose 5M peak-and-decay.

---

## 1. What Ran

| Run | Init | Reward | Samples | NaN | Final wr | Best wr |
|-----|------|--------|---------|-----|----------|---------|
| `gate1_bcscaled_shaped_2m` | BC 8-slot scaled | shaped (no ship/fleet) | 2M | no | 0.71 | 0.71 |
| `gate1_bcscaled_shaped_5m` | 2M checkpoint → | shaped (no ship/fleet) | 5M | no | 0.37 | 0.71 (at 2M) |
| `gate1_randinit_shaped_2m` | random init | shaped (no ship/fleet) | 2M | no | 0.10 | 0.18 |

**Exact single-delta**: BC-scaled-8slot init + shaped reward (capture/loss penalties, no ship/fleet deltas) vs terminal-only reward.

## 2. Main Metrics — gate1_bcscaled_shaped_2m

| Samples | wr | actP p01 | actP p99 | entropy | clip_frac | KL |
|---------|-----|----------|----------|---------|-----------|-----|
| 0 | 0.30 | 0.67 | 0.76 | 19.7 | 0.005 | 0.001 |
| 508K | 0.29 | — | — | — | — | — |
| 1M | 0.45 | — | — | — | — | — |
| 1.5M | 0.65 | — | — | — | — | — |
| 2M | **0.71** | 0.001 | 0.58 | 4.3 | 0.000 | 0.000 |

Policy learned to be **highly selective**: only launches from slots where confident (p01≈0, p99≈0.58). Source/target/fraction gradients all active (0.04-0.75). No gradient domination by any single head.

## 3. Main Metrics — gate1_bcscaled_shaped_5m (Decay)

| Samples | wr | actP p99 | entropy |
|---------|-----|----------|---------|
| 0 | 0.71 | 0.59 | 4.2 |
| 1M | 0.63 | 0.62 | 4.5 |
| 2M | 0.71 | 0.58 | 4.3 |
| 3M | 0.70 | 0.61 | 4.0 |
| 4M | **0.54** | 0.96 | 2.4 |
| 5M | **0.37** | 0.98 | 2.2 |

Peak wr held for ~3M samples then collapsed. Root cause: actP p99 drifted 0.58→0.98 (re-saturation), entropy collapsed 4.3→2.2. Classic PPO peak-and-decay — the policy overfits to the reward signal.

## 4. Reward Component Audit (2M run, end)

| Component | Mean Value | Notes |
|-----------|-----------|-------|
| terminal | ~0.00 | dominates (winner avg ±1) |
| capture_enemy | ~0.001 | too small |
| capture_neutral | ~0.000 | negligible |
| lost_planet | ~-0.001 | too small |
| ship_delta | 0.000 | disabled |
| fleet_delta | 0.000 | disabled |
| invalid penalty | ~0.000 | — |
| duplicate penalty | ~0.000 | — |

Shaped components are ~1000x smaller than terminal ±1. Terminal reward still dominates credit assignment. This explains why the selective policy decays — terminal reward alone can't sustain fine-grained action selection.

## 5. Secondary Branch — rand init + shaped

wr 0.13→0.10: shaped reward alone without BC init does NOT solve credit assignment for 8-slot random-init PPO. BC init is necessary.

## 6. Decision

**PROMOTE 2M checkpoint as best learned agent to date.**

- Best checkpoint: `checkpoints/champion_jax/gate1_bcscaled_shaped_best_wr071.pkl`
- wr=0.71 vs frozen heuristic clone (128 games)
- NaN-free, actP healthy at save point
- Policy is selective (low launch rate, high quality)

**Do NOT continue 5M without fix**: peak-and-decay from act re-saturation + entropy collapse must be addressed first.

## 7. Next Steps

To sustain & improve beyond 0.71:

1. **Early stopping**: auto-save best checkpoint based on wr, stop when wr drops 10pp from peak
2. **Stronger act entropy**: increase `ent_coef_act` from 0.01→0.03 to resist re-saturation
3. **KL regularization**: add KL penalty toward BC init policy to prevent drift
4. **Shaped reward scaling**: increase capture/loss coefficients 10x (0.02→0.2) to match terminal magnitude
5. **Evaluate vs robust in Kaggle**: the ultimate test — does wr=0.71 vs heuristic clone transfer to robust?

## 8. Best Checkpoint

```
checkpoints/champion_jax/gate1_bcscaled_shaped_best_wr071.pkl
```
- Init: BC 8-slot scaled (heuristic clone weights, act head scaled 0.08x)
- Training: 2M samples, shaped reward (no ship/fleet), lr=1e-5, ppo_epochs=3
- Eval: 71.1% vs frozen heuristic clone (91W/37L/0D, 128 games)
- Status: **promoted** — strongest learned agent in project history
