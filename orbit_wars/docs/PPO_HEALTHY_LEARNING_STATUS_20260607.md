# PPO Healthy Learning — Status & Diagnosis

Date: 2026-06-07 (~01:00)

## What We Achieved

**Multi-slot PPO learns for the first time.** After fixing two critical bugs and switching to `num_slots=8`, the JAX PPO policy shows genuine, repeatable learning against a frozen opponent.

### Critical Bugs Fixed

1. **Seat-data misalignment** (`ppo.py:1211`): `ppo_update` hardcoded `player=0` in the minibatch. When learner played as P1, the source planet ownership mask was checked against P0, causing ratio ≈ 0 or ∞, KL ≈ 17. Fixed by passing `player=learner_position` through to `ppo_loss`.

2. **Multi-slot logprob parity** (`ppo.py:_mb_eval_slot`): The multi-slot path in `ppo_loss` produced KL ≈ 662 on zero-step recompute. Replaced with the proven `_per_slot_eval` from `policy.py`. Gate 0 verifier (`scripts/verify_ppo_gate0.py`) passes 35/36 checks.

### Learning Signal (Repeated Across Runs)

| Metric | Before Fix | After Fix | Healthy Reference |
|--------|-----------|-----------|-------------------|
| clip_frac | 0.0000 or NaN | 0.001–0.10 | 0.08 |
| approx_kl | 0.0000 or 17 | 0.001–0.007 | 0.008 |
| wr trend | collapses to 0 | 0.14 → 0.30+ | rising |
| entropy | explodes to max | fluctuating 17–50 | not collapsed |

### Peak Performance

| Run | Init | Peak wr vs frozen heuristic clone | NaN at |
|-----|------|-----------------------------------|--------|
| 2M→5M | 2M ckpt (wr=0.26) | 0.30 @ 3M | 4.7M |
| 2M→100M v1 | 2M ckpt | 0.33 @ 6M | 6.4M |
| 6M→100M v5 | 6M ckpt (wr=0.33) | — | 2.1M (8.1M total) |

---

## Current Blocker: act probability collapse → NaN

### Symptom

After ~5–8M total samples, the act/noop head probability collapses toward 1.0:

```
actP=[0.986, 1.000]   ← p01 of act_probs ≥ 0.986
```

The policy learns "always launch." With 8 slots × up to 48 planets, this produces massive per-step action volume. The fraction head gradient spikes, parameters are pushed into unstable regions, and NaN appears abruptly in a single update step.

### Evidence Chain

Last healthy diagnostics before NaN (v5 run, update 490–500):

```
actP=[0.987,1.000]  G=[0.91|a0.00 s0.05 t0.07 f0.70 v0.02]
actP=[0.986,1.000]  G=[0.57|a0.01 s0.03 t0.04 f0.44 v0.02]
```

- act_head gradient ≈ 0 (probs already saturated at 1.0, no gradient)
- **fraction head gradient dominates** (0.44–0.70)
- lpd (logprob diff) growing: 0.10 → 0.17
- Then: `kl=nan ent=nan`

### Why This Happens

1. **Terminal-only reward**: +1 for winning, -1 for losing. The policy discovers that launching many fleets correlates with winning.
2. **Weak entropy regularization**: `ent_coef=0.01` is applied uniformly across all heads. The act/noop head (binary decision per slot) needs stronger regularization than source/target/fraction (categorical over 48/48/8).
3. **8 slots amplify the problem**: With 1 slot, the policy can only launch once per step — no benefit to "always launch." With 8 slots, spamming launches from every available source is a viable local optimum.

### Failed Mitigations

| Attempt | Result |
|---------|--------|
| `grad_clip=0.5` (down from 1.0) | NaN still occurs, just later |
| `lr=3e-5` (down from 1e-4) | NaN still occurs |
| `restart_optimizer_every=3M` | Band-aid, does not address root cause |
| `ent_coef=0.01→0.05` | Not yet tested with multi-slot |

---

## Proposed Fix: Per-Head Entropy + Act-Rate Penalty

The act/noop head needs **stronger** entropy regularization than source/target/fraction heads because it has fewer degrees of freedom (binary vs 48-category) and is more prone to collapse.

`ppo_loss` already supports per-head entropy coefficients:

```python
ent_coef_act=0.10,      # strong regularization on act/noop
ent_coef_source=0.03,   # moderate on source
ent_coef_target=0.03,   # moderate on target  
ent_coef_fraction=0.03  # moderate on fraction
```

Additionally, an act-rate penalty can directly discourage "always launch":

```python
act_rate_penalty_coef=0.1,  # penalize deviation from target act rate
act_rate_target=0.5          # aim for ~50% launch rate
```

Expected effect: act_probs stay in [0.3, 0.7] range, fraction head gradient stays bounded, NaN prevented.

### Experiment Design

Single-delta experiment per guardrails:

```yaml
question: Does per-head act entropy prevent act probability collapse and NaN?
baseline: gate1_multislot8_hclone_100m_v5 (NaN at 8.1M, actP→1.0)
delta: ent_coef_act=0.10, ent_coef_source/target/fraction=0.03, ent_coef=0.0
        + act_rate_penalty_coef=0.05, act_rate_target=0.4
expected_signal: actP stays < 0.95, no NaN within 20M samples, wr continues improving
stop_conditions: same NaN pattern, or wr regresses below 0.20 for >2M samples
```

---

## Key Files

| File | Role |
|------|------|
| `scripts/_champion_fixed_opponent_probe.py` | PPO probe script (supports --num-slots, --grad-clip, --ppo-epochs, etc.) |
| `src/jax_rl/ppo.py` | PPO loss/update (multi-slot path fixed) |
| `src/jax_rl/policy.py` | Policy architecture (init_policy_params, sample_actions, _per_slot_eval) |
| `scripts/verify_ppo_gate0.py` | Gate 0 verifier (35/36 pass) |
| `checkpoints/champion_jax/gate1_multislot8_hclone_100m/checkpoint_1464.pkl` | Best checkpoint (wr=0.33 @ 6M) |
| `checkpoints/zoo_distill/heuristic_agent/zoo_distill_best.pkl` | Frozen opponent (heuristic BC clone) |
| `results/champion_jax/gate1_multislot8_100m_v5.log` | Latest NaN diagnostics |

## Useful Commands

```bash
source /home/lyf/anaconda3/etc/profile.d/conda.sh && conda activate body4d
export ORBIT_WARS_ROOT=/mnt/data1/orbit_wars

# Gate 0 verification
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python scripts/verify_ppo_gate0.py

# Launch PPO probe (current best config + proposed fix)
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -u scripts/_champion_fixed_opponent_probe.py \
  --run-name <name> \
  --frozen-opponent checkpoints/zoo_distill/heuristic_agent/zoo_distill_best.pkl \
  --resume-from checkpoints/champion_jax/gate1_multislot8_hclone_100m/checkpoint_1464.pkl \
  --total-samples 20000000 --batch-size 128 \
  --learning-rate 3e-5 --ppo-epochs 3 \
  --ent-coef 0.0 --reward-mode terminal_only \
  --num-slots 8 --grad-clip 0.5 \
  --eval-games 128 --eval-every-samples 2000000
```
