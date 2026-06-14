# Claude Overnight Goal Plan: Healthy PPO Toward a Strong Learned Agent

Date: 2026-06-07

## North Star

By tomorrow morning, produce the strongest evidence so far that JAX PPO can learn **without collapsing**, and leave behind a clear promoted checkpoint or a sharply diagnosed failure.

The goal is not to burn samples. The goal is to find a stable training route that:

- preserves useful BC behavior;
- improves or at least does not destroy winrate against the frozen heuristic clone;
- avoids NaN;
- avoids act/noop saturation;
- makes source/target/fraction gradients meaningful instead of letting the act head dominate;
- can be promoted to longer training only if short-run evidence is clean.

## Current Diagnosis

All recent evidence points to one bottleneck:

> `terminal_only` reward gives an 8-slot policy too little credit assignment. PPO learns “more launches correlate with winning,” but not which launches are good.

Observed routes:

| Route | Result | Diagnosis |
|---|---:|---|
| random init, weak entropy | wr rises briefly then NaN | act saturation → fraction gradient explosion |
| random init, strong act entropy | NaN-free but wr falls | entropy prevents collapse and learning |
| BC saturated init | NaN almost immediately | act head already near 1.0 |
| BC scaled init | NaN-free but wr `0.34 → 0.17` | PPO amplifies launching and overwrites BC selection |

Conclusion:

- Do not keep tuning act entropy.
- Do not switch first to opponent curriculum.
- Next high-value move is shaped reward with conservative anti-spam reward components.

## Hard Rules

1. Do not overwrite verified/fallback artifacts:
   - `checkpoints/champion_jax_verified/`
   - `checkpoints/champion_jax_learned_verified/`
   - heuristic wrapper / external fallback artifacts

2. Do not start random-init long PPO.

3. Do not run a 100M job unless a 2M or 5M gate has passed.

4. Do not change multiple high-level things at once.

5. Do not promote from online training reward alone.

6. If NaN appears, stop that branch immediately and save the last clean checkpoint only.

7. If a branch is clearly worse by the stop condition, stop it early instead of “letting it cook.”

## First Preflight

Before launching anything:

```bash
source /home/lyf/anaconda3/etc/profile.d/conda.sh
conda activate body4d
export ORBIT_WARS_ROOT=/mnt/data1/orbit_wars
cd /mnt/data1/orbit_wars
```

Check for stale training/eval:

```bash
ps -eo pid,ppid,stat,cmd | rg "champion_external_qualification.py|champion_train_|_champion_fixed_opponent_probe.py|python -u scripts/champion|gate1_multislot|ppo_vs_heuristic" || true
```

If an old PPO probe is still running, decide explicitly:

- if it is a known failed/obsolete run, stop it and record that in the report;
- if it is a useful current run, do not start another conflicting run on the same GPU.

Run or inspect Gate 0:

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python scripts/verify_ppo_gate0.py
```

Gate 0 currently reports `35/36`, with `invalid_slot_rate_zero` failing. Before treating that as a blocker, inspect whether it is actually measuring forced-noop/no-valid-source slots rather than illegal submitted actions.

Required action:

- If this is a verifier naming/semantic bug, fix the report/check name so Gate 0 distinguishes:
  - true illegal action;
  - no-valid-source forced noop;
  - unused slot.
- If true illegal actions exist, stop and fix before training.

## Main Branch: BC-Scaled Init + Conservative Shaped Reward

This is the primary overnight branch.

### Hypothesis

Conservative shaped reward gives PPO enough per-step credit to preserve and improve BC action selection, while avoiding the terminal-only “more launches” shortcut.

### Keep Fixed

- init: use the best BC-scaled initialization from the latest NaN-free BC PPO route;
- opponent: frozen heuristic clone;
- `num_slots=8`;
- optimizer/learning rate/entropy/act penalty: keep the BC-scaled NaN-free settings unless a CLI wiring bug makes that impossible;
- eval games: 128 for smoke evals;
- bilateral seats.

### Change Exactly One High-Level Variable

Change:

```yaml
reward_mode: shaped
```

But make the shaped reward conservative. Avoid rewarding spam.

Recommended shaped components:

```text
terminal reward: keep +1/-1
capture_enemy: positive
capture_neutral: small positive
lost_planet: negative
ship_delta: either very small or zero for first run
fleet_delta: zero for first run
invalid/duplicate penalties: keep if they are true invalid/duplicate, not forced-noop
```

Important:

`fleet_delta` is suspicious. It can accidentally reward “more fleets exist,” which is exactly the bad local optimum. Set it to `0` unless there is strong evidence it is safe.

### Required Instrumentation Before Running

Make sure logs include shaped reward components separately:

- terminal_reward_mean
- capture_enemy_count / reward
- capture_neutral_count / reward
- lost_planet_count / reward
- ship_delta_reward
- fleet_delta_reward
- invalid_penalty
- duplicate_penalty
- total_shaped_reward
- total_reward

If these are not logged, add them before running the shaped branch.

Why:

If winrate falls or actP rises, we need to know whether shaped reward is rewarding spam.

## Main Branch Smoke Run

Run only 2M first.

Suggested run name:

```text
gate1_bcscaled_shaped_conservative_2m
```

Expected command shape:

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -u scripts/_champion_fixed_opponent_probe.py \
  --run-name gate1_bcscaled_shaped_conservative_2m \
  --frozen-opponent checkpoints/zoo_distill/heuristic_agent/zoo_distill_best.pkl \
  --resume-from <BC_SCALED_CLEAN_CHECKPOINT> \
  --total-samples 2000000 \
  --batch-size 128 \
  --learning-rate <BC_SCALED_LR> \
  --ppo-epochs <BC_SCALED_EPOCHS> \
  --ent-coef 0.0 \
  --reward-mode shaped \
  --num-slots 8 \
  --grad-clip <BC_SCALED_GRAD_CLIP> \
  --eval-games 128 \
  --eval-every-samples 500000
```

Use the actual known-good BC-scaled values. Do not guess if they are already recorded in logs.

## 2M Promotion Gate

Continue to 5M only if most of these are true:

- NaN-free.
- wr does not collapse below initial by more than 5 percentage points.
- Better: wr improves by at least 3 percentage points over initial.
- `actP p99` does not drift toward `0.95+`.
- `actP p01` is not pinned near `1.0`.
- `act_head_grad` is not persistently the largest gradient.
- source/target/fraction gradients are nontrivial.
- `old_new_logprob_diff_max` does not trend upward across eval windows.
- shaped component logs show capture/loss terms, not fleet spam, dominate learning signal.
- invalid true-action rate is zero.

Stop immediately if:

- NaN appears;
- wr drops by more than 10 percentage points and keeps falling;
- `actP p99 >= 0.97` for multiple consecutive logs;
- `fleet_delta_reward` or `ship_delta_reward` dominates total shaped reward;
- lpd grows toward the known pre-NaN pattern;
- source/target/fraction gradients vanish while act gradient dominates.

## 5M Extension

If 2M passes, extend the same branch to 5M. Do not change config.

Run name:

```text
gate1_bcscaled_shaped_conservative_5m
```

Promotion after 5M requires:

- final wr >= initial wr;
- preferably final wr >= initial + 5pp;
- no NaN;
- stable actP;
- no reward component showing spam;
- checkpoint reload and eval works.

If 5M passes, save:

```text
checkpoints/champion_jax/gate1_bcscaled_shaped_conservative_5m/checkpoint_best.pkl
```

and run a more reliable 512-game eval against the frozen heuristic clone if time allows.

## Secondary Branch: Only If GPU Is Free

If a second GPU is free, run exactly one controlled comparator.

### Comparator A: Same Shaped Reward From Random Init

Purpose:

Determine whether shaped reward alone solves credit assignment or whether BC init is necessary.

Keep config identical to main branch except:

```yaml
resume_from: none
```

Run only 2M.

Promote only if it learns without act saturation and beats initial by >= 5pp.

### Preferred Secondary If Time Is Tight

Do not run a secondary branch. Use GPU1 for eval/reporting instead.

## Do Not Run Tonight

Do not run:

- opponent curriculum;
- active_random-only training;
- 100M continuation;
- entropy coefficient grid;
- simultaneous shaped reward + curriculum;
- simultaneous shaped reward + architecture change;
- candidate-action PPO unless shaped BC-init fails cleanly and there is enough time to implement safely.

## Morning Deliverables

By morning, produce one report:

```text
docs/PPO_OVERNIGHT_RESULTS_20260607.md
```

It should be short and decision-oriented.

Required sections:

1. **What Ran**
   - run names;
   - checkpoint init;
   - reward mode;
   - exact high-level delta;
   - samples completed;
   - whether NaN occurred.

2. **Main Metrics**
   - initial/final/best wr;
   - actP p01/p99 trend;
   - act_rate;
   - clip_frac;
   - KL;
   - entropy;
   - explained variance;
   - gradient split: act/source/target/fraction/value;
   - lpd trend;
   - invalid true-action rate.

3. **Reward Component Audit**
   - terminal reward;
   - capture_enemy;
   - capture_neutral;
   - lost_planet;
   - ship_delta;
   - fleet_delta;
   - penalties.

4. **Decision**
   - continue same config;
   - stop shaped reward branch;
   - adjust shaped components;
   - switch to curriculum;
   - switch to candidate-action PPO.

5. **Best Checkpoint**
   - path;
   - eval result;
   - whether it is promoted or only diagnostic.

## Morning Success Definition

Good result:

- BC-scaled + conservative shaped reward completes 5M NaN-free;
- wr is flat-to-up, ideally +5pp;
- actP no longer saturates;
- source/target/fraction gradients remain alive;
- reward audit does not show spam reward.

Great result:

- wr improves by >= 10pp by 5M;
- checkpoint passes 512-game frozen heuristic clone eval;
- active_random quick eval does not regress badly.

Bad but useful result:

- shaped reward still drives launch spam, but reward audit identifies exactly which component caused it.

Bad and not useful:

- another long run ends in NaN with no component logs.

## If Shaped Reward Fails

If conservative shaped reward fails in a clean, diagnosed way:

1. If reward audit shows spam reward:
   - remove or reduce the offending component;
   - rerun 2M only.

2. If no spam reward but wr still falls:
   - terminal/shaped reward is not enough;
   - next route should be candidate-action PPO or supervised candidate-ranker warm start.

3. If BC is overwritten rapidly:
   - reduce PPO LR;
   - freeze or heavily regularize act head for a short phase;
   - consider KL-to-BC policy regularization, but only as a new single-delta experiment.

## Notes For The User

The overnight goal is not guaranteed to produce a champion. The realistic win is to determine whether shaped reward gives PPO a healthy learning signal. If yes, continue. If no, stop wasting PPO samples and move to candidate-action policy learning.

