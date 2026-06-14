# PPO Healthy Learning — Gate 1 Report

Date: 2026-06-06

## Gate 0 Result

**35/36 checks passed.** One expected failure: `invalid_slot_rate` at 49% for random-init 8-slot policy (normal — random policy can't pick valid sources reliably).

Key fix: replaced `ppo_loss` multi-slot path (`_mb_eval_slot`) with proven `_per_slot_eval` from `policy.py`. Previous implementation had a logprob parity bug (KL=662 on zero-step recompute).

Files changed:
- `src/jax_rl/ppo.py`: multi-slot path now uses `_per_slot_eval`
- `scripts/verify_ppo_gate0.py`: new Gate 0 verifier
- `scripts/_champion_fixed_opponent_probe.py`: added `--num-slots` and `--ppo-epochs`

## Action Interface

- `num_slots = 8`
- Sequential source budget (each slot dedupes sources)
- 5 heads: act/noop, source, target, fraction, value
- Same architecture as before, only slot count changed

## Gate 1 Probe

### Setup
- Opponent: frozen heuristic BC clone (`checkpoints/zoo_distill/heuristic_agent/zoo_distill_best.pkl`)
- Learner: random init, num_slots=8, hidden=256
- Reward: terminal_only (+1/-1)
- lr=1e-4, ppo_epochs=3, ent_coef=0.01
- 2M samples, eval every 250K (128 games)

### Results

| Samples | Winrate | W | L | D |
|---------|---------|---|---|---|
| 0 | 0.141 | 18 | 110 | 0 |
| 258K | 0.250 | 32 | 96 | 0 |
| 508K | 0.289 | 37 | 91 | 0 |
| 758K | 0.250 | 32 | 96 | 0 |
| 1.01M | 0.266 | 34 | 94 | 0 |
| 1.26M | 0.211 | 27 | 101 | 0 |
| 1.51M | 0.234 | 30 | 98 | 0 |
| 1.76M | 0.234 | 30 | 98 | 0 |
| 2.01M | 0.258 | 33 | 95 | 0 |

**Δwr = +11.7pp** (0.141 → 0.258). Best intermediate: 0.289 at 508K.

### Health Metrics

| Metric | Value | Reference Healthy | Status |
|--------|-------|-------------------|--------|
| clip_frac | 0.01-0.10 | 0.08 | ✅ healthy range |
| approx_kl | 0.001-0.007 | 0.008 | ✅ low and stable |
| entropy | 17-48 | N/A (8 slots) | ✅ not collapsed, not exploding |
| winrate trend | ↑ +11pp | ↑ | ✅ improving |
| SPS | ~32K | N/A | ⚠️ low (8 slots × 3 epochs) |

### Decision

**PROMOTE to 5M.** Policy shows clear signs of life:
- clip_frac non-zero and healthy (not 0, not >0.3)
- KL low and stable
- Winrate improved by 11+ percentage points
- No NaN, no invalid actions, no catastrophic collapse

### Next

Run 5M continuation. If winrate continues improving beyond 0.30, promote to 20M.
If winrate plateaus or regresses below 0.20 for >1M samples, investigate.
