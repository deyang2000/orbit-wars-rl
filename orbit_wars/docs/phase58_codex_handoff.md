# Phase 58 Codex Handoff: Community Agent Action Distillation

> **Written 2026-06-13 by Claude, after completing Phase 53-57.**
> Target reader: Codex (next engineer taking over Orbit Wars RL).
> Goal: Minimum time to productive work. All paths verified by `ls`/`grep`/`tail`.

---

## 1. Executive Summary

- PPO/JAX pipeline is built. Rollout SPS went from **22 → ~300** (13.6×).
- Kaggle-JAX physics parity: `angular_velocity` and `episode_seed` mismatches fixed (Phase 56).
- JAX internal `rule_avg` is **stuck at 40-55%** against Gen2 rule opponents; no amount of tuning moves it.
- Kaggle real-environment WR vs community agents (heuristic/robust/lb1224) is **0.0%** across all checkpoints tested.
- Shadow PPO / self-play / diverse league / adaptive weights / curriculum — all tried, none close the gap.
- **Core judgment**: the gap is not "need a stronger opponent." Community agents use ~115-step look-ahead planning. JAX rule opponents make greedy one-step decisions.  PPO trained against greedy opponents learns a greedy policy.  The missing ingredient is **step-level action supervision from community agents**.
- **Recommended Phase 58**: Community Agent Action Distillation — collect teacher action traces from heuristic/robust/lb1224, train mask-aware BC, then DAgger-lite relabeling. Gate on **Kaggle real-environment WR only.**

---

## 2. Current Repository Map

### Core Training Scripts

| File | Purpose | Status | Gotchas |
|------|---------|--------|---------|
| `scripts/phase53c_selfplay.py` | Pure self-play PPO (P0-only, frozen pool) | ✅ Stable, ran 511K | P0-only means P1 is always frozen snapshot; no P1 training |
| `scripts/phase53d_kaggle_test.py` | Kaggle agent wrapper (PPOPolicyAgent class) + standalone eval | ⚠️ Works after obs fix | Action format: `[[src_id, angle, ships]]` list of lists, NOT dicts |
| `scripts/phase53e_kaggle_full_eval.py` | Batch Kaggle eval vs community agents | ⚠️ Works after obs fix, fragile | Obs extraction bug: must use `state[1].observation` not `state[1]`. No preflight. |
| `scripts/phase54b_rule_aware_league.py` | Rule-augmented adaptive league with parity fixes | ✅ Main workhorse | Uses `init_state_from_python` with `angular_velocity` and `episode_seed` from Kaggle obs. 23 rule opponents available. |
| `scripts/phase56_kaggle_jax_parity.py` | Step-by-step Kaggle vs JAX state comparison | ✅ Works | 100 scenarios × 300 steps. 89%+ identical after fixes. |
| `scripts/phase57_learnability_league.py` | PFSP-style WR-band curriculum | ⚠️ v2 stable (200K), reward shaping attempts all crashed | v2 is the known-good version. Do NOT use the reward shaping code path. |

### Core Library Files

| File | Purpose | Status |
|------|---------|--------|
| `src/jax_rl/rule_opponents.py` | 23 preset JAX rule opponents (Gen1 + Gen2 Community + Gen2-Tuned Hard+) | ✅ Production |
| `src/jax_rl/adaptive_league.py` | Adaptive opponent pool with EMA tracking, category caps | ✅ Used by Phase53E |
| `src/jax_env/orbit_wars_jax.py` | JAX game engine (`step_batched`, `init_state_from_python`) | ✅ Production |
| `src/jax_rl/pair_policy.py` | PairPolicy: autoregressive action sampling/evaluation | ✅ Do NOT modify |
| `src/jax_rl/policy.py` | `init_policy_params`, `_encode` — MLP encoder | ✅ `hidden_size=256` default |
| `src/jax_rl/features.py` | `extract_planet_features`, `extract_global_features` | ✅ |
| `src/jax_rl/opponents.py` | `random_actions`, `active_random_actions` | ✅ |

### Checkpoint & Log Directories

```
runs/
├── phase53c_sp_v6/                    # Pure self-play 511K (best known Kaggle: 0%)
│   └── checkpoints/ckpt_0054369.pkl   # @54K — used as hot-start for many experiments
├── phase53e_adaptive_e1/              # E1 adaptive league (best active_random=81.2%)
│   └── checkpoints/best_active_random.pkl
├── phase54b_rb_e1/                    # 54B rule-aware (best rule_avg=65.6%)
│   └── checkpoints/best_rule_avg.pkl
├── phase54b_phase55_parity_fixed/     # Phase55 with angular_velocity+seed fixes
│   └── checkpoints/best_worst_wr.pkl  # Kaggle tested: 0% vs all community agents
├── phase57_curriculum_v2/             # Curriculum v2 (200K, stable)
└── phase57_ep4_mb32/                  # ppo_epochs=4 attempt (flat, killed)

results/
├── phase53e_kaggle_eval.json          # Kaggle eval results (heuristic: 0/32)
└── phase56_parity/                    # Parity audit reports

checkpoints/
├── phase52h_prepacked/bc_best.pkl     # BC baseline (PairPolicy+hotfix)
└── phase53a_smoke_50k_l2/             # Early PPO checkpoints
```

### How to Verify

```bash
# Check any script runs without crashing
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  /home/lyf/anaconda3/envs/body4d/bin/python -c "import py_compile; py_compile.compile('scripts/XXX.py', doraise=True)"

# Check a checkpoint is valid
python -c "import pickle; d=pickle.load(open('PATH','rb')); print(type(d), list(d.keys())[:5] if isinstance(d,dict) else 'raw')"

# View latest training log
tail -50 runs/PHASE/train.log
grep "core_avg\|rule_avg" runs/PHASE/train.log
```

---

## 3. Latest Experimental Evidence

| Experiment | Script | Opponents | Steps | best rule_avg | best active_random | Kaggle vs heuristic | Kaggle vs robust | Kaggle vs lb1224 | Conclusion |
|-----------|--------|-----------|-------|--------------|-------------------|--------------------|--------------------|--------------------|------------|
| sp_v6 pure self-play | phase53c | frozen self pool | 511K | — | 73.4% | — | — | — | Self-play converges but doesn't generalize |
| E1 adaptive | phase53e | adaptive: random/active/bc/self | 310K | — | **81.2%** @104K | 1.6% | 0% | 0% | Adaptive weights help JAX, not Kaggle |
| D2 deterministic | phase53d2 | fixed schedule: self/bc/active/random | 211K | — | 65.6% | — | — | — | Deterministic schedule better than random, still degrades |
| 54B rule-aware | phase54b | Gen1 rules + core | 218K | 65.6% | 75.0% | — | — | — | Rule EMA works but doesn't fix active_random cliff |
| Phase55 elite Gen2 | phase54b | 15 Gen2 hard+ rules | 217K | 54.7% | 70.3% | 0% | 0% | 0% | More/harder rules ≠ better Kaggle |
| Phase55 parity-fixed | phase54b | Gen2 + physics fixes | 204K | 40-53% | 67.2% | **0%** | **0%** | **0%** | Physics parity necessary, insufficient |
| Phase57 curriculum v2 | phase57 | WR-band curriculum | 204K | 40-53% | 59.4% | — | — | — | Learnability bands don't help when all opponents are too hard |
| Phase57 ppo_epochs=4 | phase57 | same, epochs=4, MB=32 | ~50K | 53%→51% | — | — | — | — | Multi-epoch flat, killed early |

**Key takeaway**: JAX internal `rule_avg` and Kaggle WR are **uncorrelated**. `rule_avg=55%` in JAX means `0%` in Kaggle. Stop using `rule_avg` as a success metric.

**Shadow PPO evidence**: Earlier phase50 experiments (logs at `results/phase50_champion_heavy_100m.log`) attempted training against champion-level opponents. They did not close the Kaggle gap. Do not repeat this approach as the main path.

---

## 4. Known Bugs and Landmines

### 4.1 Kaggle obs format
- **Symptom**: Community agents return empty `[]` every step → 100% WR for us (meaningless).
- **Root cause**: `state[1]` is the Kaggle outer struct `{action, reward, info, observation, status}`. Agents need `state[1].observation` (the inner struct with `planets`).
- **Fixed?** Yes, in `phase53e_kaggle_full_eval.py` and `phase53d_kaggle_test.py`.
- **Test**: Run 2 games vs heuristic — if agent returns non-empty actions in step 0, it's working.

### 4.2 Action format
- **Symptom**: `ValueError: invalid literal for int() with base 10: 'destination'`
- **Root cause**: Kaggle env expects `[[from_id, angle, ships], ...]` (list of 3-element lists). Our earlier code sent dicts `{'ship_count': ..., 'origin': ..., 'destination': ...}`.
- **Fixed?** Yes.
- **File**: `scripts/phase53d_kaggle_test.py`, `scripts/phase53e_kaggle_full_eval.py`.

### 4.3 JAX CPU timeout
- **Symptom**: Kaggle eval hangs or takes 30s/game.
- **Root cause**: `CUDA_VISIBLE_DEVICES=""` causes JAX to fall back to CPU.
- **Fixed?** Always use `CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false`.

### 4.4 angular_velocity hardcoded
- **Symptom**: Planet positions diverge after 4-5 steps between Kaggle and JAX.
- **Root cause**: `init_state_from_python` defaults `angular_velocity=0.035`. Kaggle generates random 0.025-0.048 per episode.
- **Fixed?** Yes — extract from Kaggle obs and pass to `init_state_from_python`. Fix in `phase54b_rule_aware_league.py` rollout and eval functions.
- **File**: `src/jax_env/orbit_wars_jax.py:100` (default parameter).

### 4.5 episode_seed not passed
- **Symptom**: Comet schedules differ between Kaggle and JAX → fleet count mismatch at step 50+.
- **Root cause**: `init_state_from_python` generates comets with random seed when `episode_seed=None`. Kaggle uses `env.info["seed"]`.
- **Fixed?** Yes — extract from `env.info` and pass to `init_state_from_python`.
- **File**: `src/jax_env/orbit_wars_jax.py:282`.

### 4.6 ppo_epochs=4 OOM
- **Symptom**: Silent crash after parity check, no error in log.
- **Root cause**: PPO update with MB=64 tries to allocate 6+ GiB → CUDA OOM.
- **Fixed?** MB=32 avoids OOM but ppo_epochs=4 still flat (53→51% in 2 evals).
- **Verdict**: Don't spend time on this. The bottleneck is opponent quality, not PPO hyperparams.

### 4.7 Reward shaping silent crash
- **Symptom**: Process exits silently after parity, exit code 0.
- **Root cause**: First attempt used cumulative `ep_rew` instead of per-step reward (PPO expects per-step). Fixed version also crashed, root cause unclear.
- **Fixed?** **NO**. Reward shaping code is still in `phase57_learnability_league.py` but disabled (terminal-only). The shaped-reward code path is broken.
- **Verdict**: Don't prioritize reward shaping until teacher distillation is working.

### 4.8 hidden_size=512 shape mismatch
- **Symptom**: `TypeError: dot_general requires contracting dimensions to have the same shape, got (2563,) and (1283,)`.
- **Root cause**: Encoder params and policy params have different structures. Expanding one without the other causes dimension mismatch.
- **Fixed?** **NO**. Abandoned. If needed, train from scratch at 512 or write proper weight transfer.
- **Verdict**: Low priority. Not a bottleneck.

### 4.9 JAX rule_avg ≠ Kaggle WR
- **Evidence**: All experiments: rule_avg 40-66% in JAX → 0% in Kaggle.
- **Root cause**: JAX rule opponents lack multi-step look-ahead. Greedy vs greedy training produces greedy policy.
- **Verdict**: Stop using rule_avg as success metric. Gate only on Kaggle WR.

---

## 5. Why Shadow PPO Should Not Be Repeated

Shadow PPO / training against strong community agents was attempted in earlier phases (see `results/phase50_champion_heavy_100m.log`). It should NOT be the Phase 58 main path. Reasons:

1. **Sparse reward**: Strong opponents provide only terminal ±1. With 115-step look-ahead opponents, credit assignment over 300 steps is impossible for PPO to disentangle.
2. **No step-level supervision**: PPO receives "you lost" at the end, not "on step 47 you should have sent 3 more ships to planet 12."
3. **Bad state distribution**: Student policy enters states the teacher never visits. PPO learns "desperation recovery" not "strong position construction."
4. **Action space complexity**: The PairPolicy action space is `(source, angle, ships)` × M positions — combinatorially large. RL with sparse rewards needs millions of samples to cover it.
5. **Prior evidence**: Phase50 champion-heavy training did not produce a policy that beats community agents. Logs at `results/phase50_champion_heavy_100m.log`.

**Action distillation is more diagnostic**: collecting teacher action traces lets us see exactly what the policy should have done at each step, and measure how far we are.

---

## 6. Recommended Phase 58 Direction

**Phase 58: Community Agent Action Distillation**

Core path:
1. Build reliable Kaggle preflight (3-game smoke, catch all format/timeout bugs).
2. Collect teacher action traces from heuristic, robust, lb1224 (pairings + self-play).
3. Train mask-aware BC on teacher actions using existing PairPolicy action representation.
4. Collect student failure states, do DAgger-lite relabeling with teacher.
5. **Gate ONLY on Kaggle real-environment WR** vs heuristic/robust/lb1224.

Success gates:
- vs heuristic ≥ 25%
- vs robust > 0%
- vs lb1224 > 0% (any non-zero is a breakthrough)

---

## 7. Concrete Codex Task List

### Task A: Kaggle Preflight (`scripts/phase58a_kaggle_preflight.py`)

Must check:
- Obs converter: `state[1].observation` not `state[1]`
- Agent wrapper: returns `[[from_id, angle, ships]]` format
- Empty action detection: flag if opponent returns `[]` every step
- Invalid action: catch `ValueError` from Kaggle env
- Timeout: wall-clock per game
- 3-game smoke vs: random, active_random, heuristic, robust, lb1224

Gate:
```
empty_action_rate = 0
invalid_action_rate = 0
timeout_rate = 0
All 3-game smokes complete
Save trace sample to disk
```

### Task B: Teacher Trace Collection (`scripts/phase58b_collect_teacher_traces.py`)

Pairings to collect:
1. heuristic vs active_random
2. robust vs heuristic
3. lb1224 vs robust
4. robust self-play
5. lb1224 self-play
6. Current best policy vs teacher (for DAgger later)

Per-step fields to save (jsonl):
```
episode_id, step, raw_kaggle_obs, planets, fleets,
legal_source_mask, teacher_action, source, target, amount,
winner, margin, teacher_name, opponent_name, seed
```

Requirements:
- Resume support (skip completed episodes)
- Parallelizable via ACP/sco
- Shard output files, mergeable later

### Task C: Mask-Aware BC (`scripts/phase58c_train_action_distill.py`)

Use existing PairPolicy autoregressive action representation:
- STOP position
- Source planet selection
- Angle (target direction)
- Ship fraction bin

Training metrics:
- top-1 action accuracy
- top-5 action recall
- launch/noop F1
- source accuracy
- target accuracy (via angle→planet matching)
- amount error
- illegal action rate
- launch count mean

Output: Kaggle-compatible checkpoint + wrapper.

### Task D: DAgger-lite Relabeling (`scripts/phase58d_collect_student_failures.py`)

Loop:
1. Run current BC policy in Kaggle vs teacher
2. On failure steps, get teacher action
3. Add (student_state, teacher_action) to dataset
4. Retrain
5. Measure Kaggle WR change

### Task E: Real Kaggle Eval (`scripts/phase58e_eval_distilled_policy.py`)

Gate only on Kaggle WR. Eval targets:
- heuristic (≥25%)
- robust (>0%)
- lb1224 (>0%, any non-zero is breakthrough)
- active_random (sanity, should be ≥60%)

On failure, auto-classify into buckets:
```
noop_overuse, bad_source, bad_target, overlaunch,
late_defense, source_depletion, timeout, illegal_action
```

---

## 8. Commands Codex Should Run First

```bash
# Activate environment
source /home/lyf/anaconda3/etc/profile.d/conda.sh && conda activate body4d
cd /mnt/data1/orbit_wars
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PYTHON=/home/lyf/anaconda3/envs/body4d/bin/python

# 1. Verify environment
$PYTHON -c "import jax; print('JAX', jax.__version__); import kaggle_environments; print('Kaggle OK')"

# 2. Run preflight (Task A — Codex needs to write this first)
$PYTHON scripts/phase58a_kaggle_preflight.py

# 3. 1-game quick test vs heuristic
$PYTHON -c "
from kaggle_environments import make
env = make('orbit_wars', debug=False)
state = env.reset(num_agents=2)
# Check obs format
obs = state[1]
print('obs keys:', list(obs.keys()) if hasattr(obs,'keys') else type(obs))
print('inner obs has planets:', 'planets' in obs.observation if hasattr(obs,'observation') else 'N/A')
"

# 4. Check latest checkpoint
$PYTHON -c "
import pickle
ckpt='/mnt/data1/orbit_wars/runs/phase53c_sp_v6/checkpoints/ckpt_0054369.pkl'
d=pickle.load(open(ckpt,'rb'))
print('type:', type(d).__name__)
print('keys:', list(d.keys()) if isinstance(d,dict) else 'raw params')
"

# 5. View recent training logs
ls -lt runs/phase5*/train.log | head -5
tail -30 runs/phase57_curriculum_v2/train.log

# 6. Check parity audit results
cat results/phase56_parity/parity_report_300steps.json | python -m json.tool | head -20

# 7. For parallel trace collection via ACP/sco:
# See CLAUDE.md section "SCO CLI & ACP Job Automation" for submit template.
# Key: use --storage-mount to access /mnt/data1/orbit_wars
```

---

## 9. Non-goals / Do Not Do

- ❌ Do NOT continue using JAX `rule_avg` as a phase success metric.
- ❌ Do NOT repeat shadow PPO as the main path.
- ❌ Do NOT prioritize `hidden_size=512` expansion.
- ❌ Do NOT treat reward shaping as a core solution.
- ❌ Do NOT add more single-step rule opponents.
- ❌ Do NOT declare success based on `active_random` WR in JAX.
- ❌ Do NOT run large-scale Kaggle eval before preflight passes.
- ❌ Do NOT let silent crashes go undiagnosed — add explicit error catching.
- ❌ Do NOT change multiple directions before reporting — validate each step.

---

## 10. Final Checklist

- [ ] I can run Kaggle preflight (`phase58a`).
- [ ] I can run 3-game Kaggle eval vs any opponent.
- [ ] I know which scripts are stable (`phase53c`, `phase54b`, `phase56`) and which are fragile (`phase53e`, reward-shaped code in `phase57`).
- [ ] I know shadow PPO was tried (phase50) and should not be the main Phase 58 path.
- [ ] I know JAX `rule_avg` does not predict Kaggle WR — stop using it as a gate.
- [ ] I know Phase 58's target is action distillation from community agents.
- [ ] I know where checkpoints live (`runs/PHASE/checkpoints/`).
- [ ] I know where logs live (`runs/PHASE/train.log`).
- [ ] I know how to collect teacher traces (`phase58b`).
- [ ] I know how to train mask-aware BC (`phase58c`).
- [ ] I know the Phase 58 gates: heuristic ≥25%, robust >0%, lb1224 >0%.
