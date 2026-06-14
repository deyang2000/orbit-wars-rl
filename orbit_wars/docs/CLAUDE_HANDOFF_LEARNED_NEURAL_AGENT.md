# Claude Handoff: Learned Neural Orbit Wars Agent

Date: 2026-06-06

## Mission

Continue from the current repo state and deliver a **true learned neural JAX Agent** for Kaggle official Orbit Wars.

The learned agent must not be a heuristic pass-through, not a memory lookup policy, and not a fallback wrapper around `agents.zoo.heuristic_agent`.

Original active goal:

> Freeze `champion_jax_learned_verified`, complete unseen-seed robust holdout and launch_safety/lb1224/marco_dg_v3 quick screening, and when evidence allows train a non-memory lookup neural student; official Kaggle environment winrate is the only success criterion.

## Hard Constraints

- Do not overwrite or modify:
  - `checkpoints/champion_jax_learned_verified/`
  - `agents/champion_jax_learned_verified_agent.py`
  - heuristic wrapper / external fallback artifacts
- Do not present `agents/champion_jax_external_agent.py` or any heuristic wrapper as learned policy success.
- Do not restart random-init PPO or known failed symmetric self-play.
- Do not declare success from offline loss, accuracy, JAX Arena-only results, or parameter changes.
- Final learned candidate must be evaluated in Kaggle official environment with fixed seeds and bilateral seats.
- The next work should conserve budget: prefer short, decisive tests over long training.

## Current Frozen Baselines

### Memory Proof

- Checkpoint: `checkpoints/champion_jax_learned_verified/checkpoint_final.pkl`
- Agent: `agents/champion_jax_learned_verified_agent.py`
- Original in-distribution robust result:
  - seed base `1910000`
  - `38/64 = 59.375%` vs `robust`
- This proved strong-zoo 0-win was breakable, but it is trajectory/memory behavior, not mature neural generalization.

### Heuristic Wrapper Fallback

- `agents/champion_jax_external_agent.py`
- It is a thin wrapper around `agents.zoo.heuristic_agent`.
- It beat `robust` at roughly `67.77%` over 512 games.
- This is a submission fallback only, not learned-policy success.

## Holdout Evidence

The memory proof failed on unseen seeds. This is important and should not be re-investigated unless files are missing.

Official holdout seed base: `2910000`.

Known results:

- `robust`: `0/256`
  - `results/champion_jax_learned_holdout/memory_verified_robust_256_seed2910000/robust_256_summary.json`
- `launch_safety`: `0/64`
- `lb1224`: `0/64`
- `marco_dg_v3`: `0/64`

Conclusion: `champion_jax_learned_verified` does not generalize. It is a useful data/teacher artifact but not a final policy.

## Neural Student Attempts So Far

All results below are official Kaggle environment results unless otherwise noted.

### 1. Direct Official Move / Angle BC

Files:

- Training: `scripts/champion_train_official_move_bc.py`
- Agent: `agents/champion_jax_official_move_student_agent.py`

Result:

- Tested variants were `0/32` vs `robust`.

Conclusion:

- Direct move/angle regression did not transfer.

### 2. Per-Source BC

Files:

- Training: `scripts/champion_train_per_source_bc.py`
- Agent: `agents/champion_jax_learned_agent.py`

Best prior neural result:

- Checkpoint: `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl`
- Env:
  - `CHAMPION_LEARNED_CKPT=checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl`
  - `CHAMPION_LEARNED_ACT_THRESHOLD=0.75`
- Result: `1/32` vs `robust`

Other variants:

- 64 trace target BC: best `1/32`
- 96 low-lr target BC: best `1/32`
- trajectory target 64: `0/32`
- trajectory target 64+128 stream: `0/32`
- threshold/top-K deployment sweeps on 64+128 stream: `0/32`

Important offline diagnostic:

- On 1000 teacher trace states, per-source student emitted too many actions:
  - teacher average: about `3.86` moves/active row
  - student at threshold 0.75: about `5.67` moves/row
  - predicted source in teacher source set: about `46%`
  - exact source set match: about `6.9%`

Conclusion:

- Per-source model is not choosing sources reliably enough.
- More same-style data did not fix official winrate.

### 3. Pairwise Target BC

Files:

- Training: `scripts/champion_train_pairwise_target_bc.py`
- Agent: `agents/champion_jax_pairwise_student_agent.py`

Result:

- `0/32` vs `robust` at tested thresholds.

Conclusion:

- Explicit source-target pair scoring alone did not transfer.

### 4. Safe Decode Wrapper

File:

- `agents/champion_jax_safe_decode_student_agent.py`

Purpose:

- Keep neural source/target/fraction heads but improve launch decoding with safer board/sun logic.

Result:

- Best was still `1/32` vs `robust`.
- It reduced pathological action volume but did not improve winrate.

Conclusion:

- Decode safety alone is insufficient.

### 5. Trajectory Target Augmentation

File:

- `scripts/champion_augment_trace_targets.py`

Generated:

- `data/traces/zoo_distill/memdistill_official_heuristic_vs_robust_64_1910000_targets.jsonl`
- `data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl`

Stats:

- 64 target file:
  - rows: `11862`
  - active rows: `8163`
  - moves: `32441`
  - resolved: `32047`
  - resolved rate: about `98.8%`
- 128 stream target file:
  - rows: `18045`
  - active rows: `12330`
  - moves: `50398`
  - resolved: `49855`
  - resolved rate: about `98.9%`

Important finding:

- Old angle-nearest target labels disagreed with trajectory-resolved target labels about `61%` of the time.
- Label quality was a real problem, but fixing labels alone did not produce official wins.

### 6. Mission-Level BC

Files:

- Training: `scripts/champion_train_mission_bc.py`
- Agent: `agents/champion_jax_mission_student_agent.py`

Idea:

- Train a neural mission scorer over `(source, target, fraction)` candidates.
- Positive examples are teacher launches with trajectory-resolved targets.
- Negatives are sampled feasible non-teacher missions.

Checkpoints:

- `checkpoints/champion_jax_neural_student/mission_bc_trace64/mission_bc_best.pkl`
- `checkpoints/champion_jax_neural_student/mission_bc_trace64_stream128/mission_bc_best.pkl`

Official results:

- `mission_bc_trace64`, threshold 0.70: `0/32` vs `robust`
- `mission_bc_trace64`, threshold 0.55: `0/32` vs `robust`
- `mission_bc_trace64_stream128`, threshold 0.70: `0/32` vs `robust`

Partial interrupted eval:

- A physics-decode fix was added to `agents/champion_jax_mission_student_agent.py`.
- It changed target angle from current-position straight line to ETA-based rotating target prediction with sun avoidance.
- Official eval was started:
  - `results/champion_jax_neural_student/mission_bc_trace64_stream128_phys_thr070_robust32_seed2910000`
  - It reached `16/32`, still `0` wins.
  - User asked to stop; process was killed. Do not treat this as a completed result.

Conclusion:

- Mission-level BC has not yet broken robust holdout.
- The physics-decode fix was sensible but did not show early evidence of success.

## Reports / Configs Already Written

- Main neural holdout report:
  - `docs/champion_jax_neural_student_holdout_report.md`
- Current best neural config:
  - `configs/champion_jax_neural_student_current.yaml`
- Safe-decode config:
  - `configs/champion_jax_neural_student_safe_decode.yaml`

These may not include the very latest mission 64+128 and top-K results. Update them before final handoff.

## Current Best Learned Neural Candidate

As of this handoff, the best official robust result for a non-memory neural agent is still weak:

- Checkpoint:
  - `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl`
- Agent:
  - `agents.champion_jax_learned_agent`
- Env:
  - `CHAMPION_LEARNED_ACT_THRESHOLD=0.75`
- Official result:
  - `1/32` vs `robust`

This is a small nonzero breakthrough relative to earlier 0-win learned BC, but it is nowhere near mature.

## Strongest Current Diagnosis

The failed routes point to this:

1. The memory proof can win on seen-ish trajectories but collapses on new seeds.
2. Neural BC over raw official actions fails because action structure is highly brittle.
3. Per-source and mission heads lose too much information in source/target/action decomposition.
4. More same-style heuristic-vs-robust data did not fix the winrate.
5. The student often chooses too many or wrong source planets.
6. Target label quality was bad originally, but trajectory target labels alone did not solve transfer.

Most likely bottleneck:

> The current learned policy needs a better action interface: learn to select among high-quality generated candidate actions or subplans, rather than generating source/target/angle/fraction from scratch.

## Recommended Next Route

Do not continue tiny threshold sweeps. The next high-value route is:

### Candidate-Action Neural Ranker

Build a neural ranker over a compact candidate set generated by deterministic physics/planning code, then execute the top-ranked candidate actions.

Important nuance:

- This can use geometric candidate generation.
- It must not call `heuristic_agent` to produce final actions.
- The neural model must decide which candidate actions to execute.

Possible candidate sources:

- Generate candidates from board geometry:
  - owned source planets
  - enemy/neutral target planets
  - ETA-aware rotating target angle
  - a few fraction bins
  - sun-safe alternatives
  - optional defense/reinforce candidates
- Label positives by matching teacher official moves to candidates via source id and trajectory-resolved target id.
- Label negatives by sampled feasible candidates.
- Deploy by scoring all candidates and taking top per source / top N globally.

Why this is better than previous mission BC:

- Previous mission BC enumerated source/target/fraction but used a simple feature set and weak negative design.
- It did not fully align candidate action geometry with teacher actions.
- A stronger candidate ranker should include candidate action quality features:
  - target owner relation
  - send ships vs target ships
  - travel ETA
  - production value
  - local fleet pressure
  - whether candidate is attack/capture/reinforce/defense
  - source remaining ships
  - empire-level ship/prod balance
  - sun clearance
  - phase/time remaining

### Minimal Success Test

Train on existing trajectory-labeled data first:

- `data/traces/zoo_distill/memdistill_official_heuristic_vs_robust_64_1910000_targets.jsonl`
- `data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl`

Then official eval:

- opponent: `robust`
- games: `32`
- seed base: `2910000`
- bilateral seats

If it gets any robust wins, expand:

- `64` games vs `robust`
- quick screen:
  - `active_random`
  - `launch_safety`
  - `lb1224`
  - `marco_dg_v3`

If it reaches `>= 30%` vs robust, proceed to 256/512.

## Commands Previously Used

Use these as patterns, not mandatory commands.

Official eval:

```bash
source /home/lyf/anaconda3/etc/profile.d/conda.sh
conda activate body4d

CUDA_VISIBLE_DEVICES=0 \
CHAMPION_LEARNED_CKPT=checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl \
CHAMPION_LEARNED_ACT_THRESHOLD=0.75 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -u scripts/champion_external_qualification.py \
  --champion-module agents.champion_jax_learned_agent \
  --opponent robust \
  --games 32 \
  --seed-base 2910000 \
  --champion-ckpt unused \
  --output-dir results/champion_jax_neural_student/<run_name>
```

Trajectory target augmentation:

```bash
python scripts/champion_augment_trace_targets.py \
  --input data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream.jsonl \
  --output data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl
```

Mission BC train:

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -u scripts/champion_train_mission_bc.py \
  --data data/traces/zoo_distill/memdistill_official_heuristic_vs_robust_64_1910000_targets.jsonl \
  --data data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl \
  --output checkpoints/champion_jax_neural_student/mission_bc_trace64_stream128 \
  --epochs 30 \
  --batch-size 4096 \
  --hidden 256 \
  --lr 5e-4 \
  --pos-weight 4 \
  --neg-per-pos 6
```

## Files Added/Modified In Latest Work

Added:

- `scripts/champion_train_mission_bc.py`
- `agents/champion_jax_mission_student_agent.py`

Modified:

- `agents/champion_jax_mission_student_agent.py`
  - Added ETA-based rotating target prediction and sun-avoidance angle decode.
- `scripts/champion_train_mission_bc.py`
  - Fixed JAX boolean-index diagnostic metrics.

Check these files before building on them.

## What Not To Do Next

- Do not spend more budget on:
  - tiny threshold sweeps for per-source BC
  - direct official-angle regression
  - same mission BC with only another threshold
  - more same-style heuristic-vs-robust data unless the candidate ranker is already showing signal
- Do not evaluate every failed checkpoint against all zoo agents.
- Do not overwrite frozen verified memory proof or heuristic fallback.

## Current State At Stop

The user explicitly asked to stop running tasks to conserve quota.

At stop time:

- No training/eval process should be left running.
- The last active eval process was:
  - `python -u scripts/champion_external_qualification.py --champion-module agents.champion_jax_mission_student_agent ...`
  - PID was killed.
- The interrupted run had reached `16/32` vs robust with `0` wins.

Before resuming heavy work, first check:

```bash
ps -eo pid,ppid,stat,cmd | rg 'champion_external_qualification.py|champion_train_|champion_augment|python -u scripts/champion' || true
```

## Suggested First Steps For Claude

1. Inspect current files and reports:
   - `docs/champion_jax_neural_student_holdout_report.md`
   - `agents/champion_jax_learned_agent.py`
   - `agents/champion_jax_mission_student_agent.py`
   - `scripts/champion_train_mission_bc.py`
2. Update the report with:
   - mission 64+128 `0/32`
   - per-source 64+128 `0/32`
   - top-K threshold official `0/32`
   - interrupted physics-decode mission result `0/16`, incomplete
3. Implement candidate-action neural ranker as a new file pair, do not mutate frozen artifacts:
   - `scripts/champion_train_candidate_ranker.py`
   - `agents/champion_jax_candidate_ranker_agent.py`
4. Run a cheap official `32` game robust quick eval only after offline candidate/source match diagnostics look sane.

