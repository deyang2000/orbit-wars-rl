# Claude Execution Checklist: Make PPO Healthy Before Long Training

Date: 2026-06-06

## Goal

Deliver a PPO route that **actually learns healthily** in JAX Orbit Wars.

Success is not a long run, high SPS, or noisy online winrate. Success means:

- PPO update mechanics are proven correct.
- The action interface can express useful strategies.
- A short fixed-opponent run shows stable improvement.
- Promotion only happens after official/JAX evaluation evidence.

Do not start another long PPO run until Gate 0 below is clean.

## Current Critical Context

Codex independently verified `docs/CODEX_VERIFY_PPO_FAILURE.md`.

Main verdict:

- Old `0/30` parity evidence is stale; newer parity reports pass short/medium smoke tests.
- Gate 0 is still incomplete because save/load parity, deterministic eval, deploy match, and PPO logprob parity are not fully packaged as a single verifier.
- `explained_variance` is logged in `training.jsonl`; value learning is not the main failure. EV often reaches `0.8-0.99`.
- PPO policy-side behavior is unhealthy: `clip_frac≈0`, entropy rises or high-lr run becomes NaN, winrate does not stably improve.
- `num_slots=1` is the most likely single root bottleneck. Teacher traces often launch multiple actions per step:
  - `>1` action rows: about 51-52%
  - `>3` action rows: about 29%
  - max actions per step: 35-37
- Entropy bonus is a symptom/amplifier, not proven single root cause. `ent_coef=0` does not reliably unlock learning.

Most likely root cause:

> PPO is trying to learn through an action interface that cannot express the multi-source, multi-action tactics needed in Orbit Wars. Fixing PPO hyperparameters alone is unlikely to unlock healthy learning.

## Do Not Do

- Do not run another random-init long PPO.
- Do not tune `lr`, `ent_coef`, or `ppo_epochs` as the first move.
- Do not treat active_random or a weak local PPO checkpoint as final success.
- Do not overwrite:
  - `checkpoints/champion_jax_verified/`
  - `checkpoints/champion_jax_learned_verified/`
  - heuristic wrapper fallback artifacts
- Do not remove current PPO diagnostics.
- Do not start a run if an old PPO process is still active.

Before doing anything expensive:

```bash
ps -eo pid,ppid,stat,cmd | rg "champion_external_qualification.py|champion_train_|_champion_fixed_opponent_probe.py|python -u scripts/champion|fixed_ent0" || true
```

At Codex stop time, there was a pre-existing active process:

```text
PID 2710361
python -u scripts/_champion_fixed_opponent_probe.py --run-name ppo_vs_heuristic_clone_20m_p3_lr1e4 ...
```

Decide whether to stop/archive it before starting any new work.

## Gate 0: Mandatory Verifier Before PPO

Create one script:

```text
scripts/verify_ppo_gate0.py
```

It should be fast and deterministic. It should not train.

Required checks:

1. **JAX official parity smoke**
   - Read existing parity runners if possible.
   - Require passing evidence for:
     - noop
     - fixed scripted
     - random legal
     - comet spawn after step 50
     - at least one test reaching step 160+
   - Use or reproduce reports under:
     - `results/champion_jax/parity_smoke_all/`
     - `results/champion_jax/parity_random_160/`
     - `results/champion_jax/parity_long_noop/`

2. **PPO logprob parity**
   - For P0 and P1:
     - sample actions with fixed params/key
     - recompute logprob through PPO loss/eval path with the same params
     - assert max abs diff below tolerance
   - Include multi-slot case, not only `num_slots=1`.
   - Reuse ideas from:
     - `scripts/_audit_p1_zero_update_invariant.py`
     - `src/jax_rl/ppo.py::parity_edge_audit`

3. **Checkpoint save/load parity**
   - Init params.
   - Save to temp checkpoint.
   - Load back.
   - Same state/key must produce identical:
     - deterministic actions
     - sampled action indices with fixed key
     - logprob
     - value

4. **Deterministic eval parity**
   - Same checkpoint, same seeds, same seat order.
   - Two eval invocations produce identical winners and action counts.

5. **Invalid action / forced noop audit**
   - Confirm invalid action rate is zero on sampled rollout.
   - Confirm forced-noop slots are excluded from policy loss.
   - Confirm `old_new_logprob_diff_*` metrics remain near zero on zero-step recompute.

6. **Metric availability**
   - Verify the training loop logs:
     - `explained_variance`
     - `clip_frac`
     - `approx_kl`
     - `entropy_total`
     - per-head entropy if available
     - `mean_act_prob`
     - `invalid_slot_rate`
     - `old_new_logprob_diff_*`
     - `grad_global_norm`
     - NaN/nonfinite flags

Gate 0 output:

```text
results/champion_jax/ppo_gate0/verify_ppo_gate0.json
results/champion_jax/ppo_gate0/verify_ppo_gate0.md
```

Do not proceed unless all checks pass.

## Gate 0.5: Fix Action Interface Before PPO

The next PPO route should not use `num_slots=1`.

Minimum acceptable change:

- initialize policy with `num_slots >= 4`, preferably `8`
- preserve sequential source budget logic
- preserve logprob parity
- preserve old/new logprob diagnostics
- do not add transformer/features/reward changes in the same step

Implementation targets:

- `src/jax_rl/policy.py`
- `scripts/_champion_fixed_opponent_probe.py`

Add explicit config:

```yaml
num_slots: 8
```

Make sure `init_policy_params(..., num_slots=config["num_slots"])` is actually used.

Important:

- Multi-slot must pass Gate 0 logprob parity before any training.
- If multi-slot causes NaN/logprob mismatch, fix that first.

## Gate 1: Healthy PPO Signs-of-Life

Only after Gate 0 and Gate 0.5 pass, run one short controlled PPO probe.

Recommended first probe:

- opponent: frozen weak-but-nontrivial checkpoint
- learner: random init multi-slot PPO
- reward: shaped or terminal, but choose one and record why
- entropy: low or zero initially; do not hide failure with big entropy
- seats: both, but verify P0/P1 separately in metrics
- samples: 1M first, not 20M

Use one single-delta experiment record:

```yaml
question: Does multi-slot action capacity unlock PPO policy movement?
baseline: fixed_opp_probe_v2_fixed / num_slots=1 evidence
delta: num_slots=8 only
expected_signal:
  - winrate improves beyond initial by >= 5pp in 1M-2M samples
  - clip_frac nonzero but not destructive
  - KL finite
  - entropy not exploding to maximum
  - act_rate plausible, not immediate all-launch collapse
  - explained_variance remains finite
stop_conditions:
  - NaN in loss/KL/entropy/value
  - old_new_logprob_diff not near zero
  - invalid actions > 0
  - winrate collapses and metrics show no policy movement
```

Write results to a new non-overwriting directory:

```text
results/champion_jax/ppo_multislot_gate1_<date>/
checkpoints/champion_jax/ppo_multislot_gate1_<date>/
```

## Gate 1 Promotion Criteria

Promote to 5M only if:

- official/JAX eval improves vs initial by at least 5 percentage points
- both seats are not catastrophically asymmetric
- `clip_frac` is not permanently zero
- `approx_kl` is finite and plausible
- `entropy_total` is stable or intentionally controlled
- no invalid actions
- checkpoint reload gives identical eval

Promote to 20M/100M only if 5M also improves and does not regress.

## If Multi-Slot PPO Still Fails

Do not tune hyperparameters blindly.

Switch to candidate-action PPO/ranker:

- deterministic candidate generator creates legal source-target-fraction-angle candidates
- neural policy scores candidates
- PPO samples/ranks among candidates
- action geometry is handled by deterministic physics
- network learns selection, not raw angle generation

This is consistent with the learned-agent diagnosis in:

```text
docs/CLAUDE_HANDOFF_LEARNED_NEURAL_AGENT.md
```

## Known Baselines

Use these as preserved references:

- Verified BC/JAX champion seed:
  - `checkpoints/champion_jax_verified/checkpoint_final.pkl`
  - documented in `docs/champion_jax_learnability_report.md`
- Memory proof, not final policy:
  - `checkpoints/champion_jax_learned_verified/checkpoint_final.pkl`
  - `agents/champion_jax_learned_verified_agent.py`
- Heuristic wrapper fallback, not learned:
  - `agents/champion_jax_external_agent.py`

## Minimal Report To Write After First Gate 1 Attempt

Create:

```text
docs/ppo_healthy_learning_gate1_report.md
```

Include only:

1. Gate 0 verifier result.
2. Action interface used.
3. Initial vs final winrate, bilateral.
4. `clip_frac`, KL, entropy, EV, act_rate, invalid action summary.
5. Whether to continue, stop, or switch to candidate-action PPO.

