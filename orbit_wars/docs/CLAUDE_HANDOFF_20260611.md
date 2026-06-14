# Claude Handoff — Orbit Wars Phase 52/53 (PairPolicy + PPO)

Date: 2026-06-11

## Environment

```bash
source /home/lyf/anaconda3/etc/profile.d/conda.sh && conda activate body4d
cd /mnt/data1/orbit_wars
```

Python: `/home/lyf/anaconda3/envs/body4d/bin/python` (JAX 0.10.1, 2× A6000).  
If body4d python stops working (0-byte binary), reinstall: `conda install python=3.12 --force-reinstall -y`.  
Fallback: `/home/lyf/anaconda3/bin/python` (JAX CPU-only).

## Current State (2026-06-11)

**PairPolicy + hotfix decoder is the eval baseline:**
- Checkpoint: `checkpoints/phase52h_prepacked/bc_best.pkl`
- stop_bias=0.0, M_cap=10, neutral capture-aware hotfix ON, max_send_frac=1.0
- WR vs random=73%, vs active_random=98%, draw=0%

**Phase 53A PPO pipeline is fully wired and passes sanity gates:**
- Lockstep batch rollout (B=32 envs sync) + hotfix decoder
- Buffer parity (sample_actions vs evaluate_actions) passes all P-groups (max_diff < 1e-3)
- One PPO update produces finite policy_loss, value_loss, KL < 0.05
- skip=0, invalid=0, budget_violation=0
- PPO smoke script at `scripts/phase53a_smoke_200k.py` ready to run

**Phase 52M/N (BC fine-tune) concluded as failure:**
- Hotfix self-distillation → WR dropped (model over-aggressively sends ships)
- Expert champion early BC → same problem
- Root cause: hotfix is a greedy heuristic, distilling it into BC destroys mid-game resource management
- Conclusion: hotfix stays as decode-time plugin, NOT as BC teacher

## Key Architecture

### PairPolicy action space
- Autoregressive: M=10 positions per step
- Each position: (src→tgt pair, STOP, fraction bin)
- Budget tracked across positions (ships deducted after each launch)
- `sample_actions()` — autoregressive sampling with hotfix-aware mask
- `evaluate_actions()` — deterministic logprob recompute for PPO

### Hotfix decoder (capture-aware)
- Post-processes raw policy actions
- For neutral targets: `send_ships = max(decoded_send, target_ships + 1)`
- Capped by `source_budget * max_send_frac` (1.0)
- Skips launches if `source_budget < target_ships + 1`
- Applied at eval time, NOT during training

### PPO architecture
- **Rollout**: lockstep batch (B_ENV games sync) → `sample_actions(hotfix_aware=True)` → hotfix decode → env.step
- **Logprob**: `evaluate_actions()` recomputes logprobs from stored actions/tgt_idx
- **Value head**: simple MLP on pooled planet_emb + global_emb
- **Advantage**: returns - mean(returns) (MC, no GAE yet)
- **PPO update**: clipped surrogate, per-P minibatches, shared encoder `_encode`

## Critical Files

| File | Purpose | Status |
|------|---------|--------|
| `src/jax_rl/pair_policy.py` | PairPolicy: sample, evaluate, mask, budget | Modified: hotfix-aware mask, budget, STOP canonicalization, tgt_idx output |
| `scripts/phase53a_one_update_lockstep.py` | Lockstep rollout + buffer parity + one PPO update | Working, B_ENV CLI, profiler, parity modes |
| `scripts/phase53a_smoke_200k.py` | 0.2M step PPO smoke | Ready, set TOTAL_STEPS=50000 for quick test |
| `scripts/phase53a_logprob_parity.py` | Standalone sample/evaluate parity test | Passes (< 1e-7) |
| `scripts/phase52h_prepacked.py` | BC training (original) | Working |
| `scripts/phase52l_p2_batch.py` | Batched league eval with hotfix | Working |
| `scripts/phase52j2_fine_bias_sweep.py` | STOP bias sweep | Working |
| `checkpoints/phase52h_prepacked/bc_best.pkl` | **Current BC baseline** | Do NOT overwrite |

## Lessons Learned (Critical!)

### 1. sample_actions / evaluate_actions parity is the foundation
- **Must pass before any PPO training.**
- Key requirements: same budget evolution, same mask, same STOP handling, same tgt_idx.
- `evaluate_actions` must use stored `tgt_idx` (NOT angle matching — fails for dense planets).
- Hotfix-aware budget: both sample AND evaluate must use `max(raw_send, target_ships+1)` for neutral targets.
- STOP canonicalization: once STOP, all subsequent positions forced STOP with 0 logprob/entropy.
- active_mask must include STOP position (pre-step stopped flag, not post-step).

### 2. planets_id must be real, never -1
- `_make_minimal_state` must include actual planet IDs.
- Trajectory buffer must store `planets_id` alongside other state arrays.
- `evaluate_actions` uses `planets_id` to map `src_id → src_idx`.

### 3. skip=0 is non-negotiable
- The hotfix-aware mask in `sample_actions` must prevent sampling pairs the hotfix would skip.
- Budget must be hotfix-aware in BOTH sample_actions and evaluate_actions.
- Neutral target rule: `source_budget >= target_ships + 1` for the pair to be valid.
- If skip > 0, the mask and hotfix are inconsistent — fix before training.

### 4. Hotfix self-distillation fails
- Distilling hotfix behavior into BC causes model to over-generalize aggressive send amounts.
- WR drops despite capture_sufficient improving.
- Hotfix is a decode-time heuristic — keep it there.

### 5. Distribution shift is real
- Training data is ~95% mid-game states (many planets, many ships).
- Step 0 of a real game: 1 planet, 10 ships.
- Model sends tiny fractions (1-5 ships) that can't capture neutrals.
- Hotfix solves this at decode time; fine-tuning hasn't fixed it.

### 6. Float32 precision limits parity to ~3e-4
- Autoregressive 10-step + 1024-category softmax → ~3e-4 float32 error.
- Gate: hard pass < 5e-4, engineering pass < 1e-3, hard fail > 1e-3.
- P=44 (1936-category softmax) is the worst case.

## Speed Optimization (Current Bottleneck)

Profile from B=32 lockstep (~20 SPS):
- **env_step**: ~60-70% (Kaggle game simulation)
- hotfix decode: ~15-20% (Python per-sample loop)
- obs_parse + p_group: ~10%
- JAX forward: ~5-10%

Next: B=64 test, then hotfix vectorization, then obs parsing optimization.  
Target: 80-150 SPS for practical PPO smoke.

## Current Scripts Quick Reference

```bash
# Lockstep one-update (B=32, full parity, PPO update)
python scripts/phase53a_one_update_lockstep.py --b-env 32

# Speed test (B=64, sample parity, no PPO)
python scripts/phase53a_one_update_lockstep.py --b-env 64 --no-ppo --debug-parity sample

# PPO smoke (50K steps quick)
python scripts/phase53a_smoke_200k.py  # edit TOTAL_STEPS=50000 first

# Eval a checkpoint (no-hotfix + hotfix decode)
python scripts/phase52m_eval_checkpoint.py CHECKPOINT_PATH run_tag

# STOP bias sweep
python scripts/phase52j2_fine_bias_sweep.py

# Batched league eval
python scripts/phase52l_p2_batch.py MAX_SEND_FRAC
```

## Next Steps (Priority Order)

### Immediate
1. **Run B=32 profile** → quantify bottlenecks
2. **Run B=64 speed test** → see if SPS scales
3. **Run 50K PPO smoke** → first training trend

### Short-term
4. Vectorize hotfix decode (NumPy batch instead of Python per-sample)
5. Reduce obs parsing overhead (cache static planet data)
6. Implement GAE with value bootstrap (currently MC returns)
7. Add periodic eval during PPO smoke

### Medium-term
8. Implement horizon-based rollout (not full episode completion)
9. Multi-process env stepping
10. Hyperparameter sweep (LR, clip_eps, ent_coef)

### Do NOT do (waste of time)
- Hotfix self-distillation BC fine-tune (proven failure)
- Mixed expert BC without proper early-game data balance
- PPO without buffer parity passing
- Angle-matching tgt_idx in evaluate_actions (use stored tgt_idx)
