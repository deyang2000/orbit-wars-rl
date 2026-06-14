# Codex Verify: Why PPO from random init cannot learn in JAX orbit_wars

## Background

Repeated attempts to train 1-slot JAX PPO policy from random initialization
against frozen opponents (signs_5m, heuristic clone) all fail identically:
winrate collapses, entropy rises toward maximum, clip_frac stays near zero.

Claude diagnosed this as Gate 0 / Gate 1 failure per `kaggle_orbit_wars_rl_guardrails.md`.
Please independently verify or refute this diagnosis.

## Environment

```bash
source /home/lyf/anaconda3/etc/profile.d/conda.sh
conda activate body4d
export ORBIT_WARS_ROOT=/mnt/data1/orbit_wars
cd $ORBIT_WARS_ROOT
```

Python: `/home/lyf/anaconda3/envs/body4d/bin/python` (JAX 0.10.1, CUDA GPU x2 A6000)

## Files to read first

1. `kaggle_orbit_wars_rl_guardrails.md` — mandatory experiment protocol
2. `src/jax_rl/policy.py` — policy architecture (`num_slots=1`, 5 heads: act, source, target, fraction, value)
3. `src/jax_rl/ppo.py` — `ppo_update`, `ppo_loss`, `compute_gae`, `collect_rollout`
4. `src/jax_rl/features.py` — `extract_planet_features` (10-dim) and `extract_global_features` (7-dim)
5. `scripts/_champion_fixed_opponent_probe.py` — the probe script used for PPO experiments
6. `docs/local_longrun_progress.md` — prior audit results including JAX parity 0/30

## Training logs to read

```
results/champion_jax/ppo_vs_heuristic_p3_lr1e4.log       # most recent: lr=1e-4, ppo_epochs=3
results/champion_jax/ppo_vs_heuristic_clone_20m.log       # lr=3e-5, ppo_epochs=1
results/champion_jax/fixed_opp_probe_v2_fixed.log         # lr=3e-5, vs weak frozen signs_5m
```

## Claude's diagnosis (verify each claim)

### Claim 1: Gate 0 (Correctness) is not passed
- JAX parity tests: 0/30 passed (comet planets missing in `orbit_wars_jax.py`)
- `explained_variance` never logged in training metrics
- Checkpoint save/load parity never tested
- Deterministic eval under fixed seeds never verified
- **Test**: run Gate 0 checklist from guardrails Section 3.3. Are all items satisfied?

### Claim 2: num_slots=1 is architecture bottleneck
- `init_policy_params(key)` creates `slot_emb.shape = (1, 256)` → single launch per step
- 300-step episode → max 300 decisions
- Compare: heuristic agent launches from multiple planets simultaneously
- **Test**: does the policy have enough action capacity? Would `num_slots=1` prevent the policy from expressing useful strategies?

### Claim 3: Batch size is too small
- 128 envs × 32 rollout steps = 4,096 samples per PPO update
- Reference in guardrails: 512 envs → 16,384 samples (4x larger)
- num_minibatches = 16 vs reference 24 → minibatch size ≈ 256 vs ≈ 682
- **Test**: with only 256 samples per minibatch, are gradient estimates too noisy for stable learning?

### Claim 4: Value function cannot learn terminal-only reward
- `reward_mode = "terminal_only"` → only +1/-1 at episode end (step ~300)
- Value head must predict return 300 steps ahead from 7-dim global features
- `explained_variance` not logged → impossible to verify value learning
- **Test**: compute `explained_variance` on a frozen rollout. Is value head learning anything beyond mean?

### Claim 5: Entropy explosion dominates policy gradient
- Observed: entropy rises from ~4 to ~8 across all experiments
- With `ent_coef=0.05`, entropy bonus in loss ≈ 0.05 × 8 = 0.4
- When policy loss gradient is near-zero (ratio≈1), entropy gradient dominates
- Result: policy is pushed toward uniform random, not toward reward
- **Test**: run one PPO update with ent_coef=0.0 on a frozen batch. Does clip_frac rise? If so, entropy bonus is masking the policy signal.

### Claim 6: The promotion ladder (Gate 1 → Gate 4) was skipped
- No signs-of-life (Gate 1) evidence exists: wr falls, entropy rises
- No short-run stability (Gate 2): wr collapses within 1M samples
- No frozen evaluation pool exists
- Multiple hyperparameter changes were tried simultaneously (lr, ppo_epochs, opponent, reward_mode) — violating "one delta at a time"
- **Test**: per Section 3.2, identify the single-delta experiments that were actually run. Were any interpretable?

## What Claude wants verified

1. Is the diagnosis technically correct? Which claims hold, which don't?
2. What is the SINGLE most likely root cause — the one that, if fixed, would unlock the rest?
3. What is the minimum set of Gate 0 fixes needed before any further PPO training?
4. Does the project have a working known-good baseline per Section 3.1? What IS the baseline?

## Constraints

- Do not launch new training runs — verify claims from code + logs only
- Do not modify frozen artifacts
- Record your verdict and evidence
