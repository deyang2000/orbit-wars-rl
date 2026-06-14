# Claude Handoff — Orbit Wars PPO Project

Date: 2026-06-07 ~23:00

## Mission

Continue training learned JAX PPO agents for Kaggle Orbit Wars. The project has reached a turning point: PPO training is stable (no catastrophic decay), Kaggle evaluation works (manual step-through), and full-trace shadow distillation is effective.

**Goal**: Produce a single PPO agent that achieves >10% winrate against Kaggle heuristic/robust.

## Environment

```bash
source /home/lyf/anaconda3/etc/profile.d/conda.sh
conda activate body4d
export ORBIT_WARS_ROOT=/mnt/data1/orbit_wars
cd $ORBIT_WARS_ROOT
```

Python: `/home/lyf/anaconda3/envs/body4d/bin/python` (JAX 0.10.1, 2x NVIDIA A6000)

## Critical Infrastructure (All Fixed)

### 1. Gate 0: `scripts/verify_ppo_gate0.py` — 36/36 PASS
Multi-slot logprob parity fixed by replacing `_mb_eval_slot` with `_per_slot_eval` in `ppo.py`.

### 2. JAX-Kaggle State Parity
`create_batched_state()` had `env.step([[], []])` causing step-1 post-production states. Fixed by using `env.reset()` state directly.

### 3. Kaggle Evaluation
- **Do NOT use `env.run()`** — it spawns subprocesses that break JAX.
- Use manual step-through in main process (see `scripts/_eval_champion_kaggle.py`).
- **Winner detected by `reward` field** (not `winner` field): `reward=1` = win, `reward=-1` = loss, `reward=0` = none/draw.
- Agent has import-time JIT warmup in `agents/champion_jax_ppo_agent.py`.

### 4. Trace Collection — No Slot Truncation
`scripts/36_collect_zoo_traces.py` now stores ALL teacher actions (was truncating to num_slots).
BC training uses `num_slots=16` to match.

## Key Artifacts

### Best PPO Checkpoints

| Path | JAX wr | Notes |
|------|--------|-------|
| `checkpoints/champion_jax/phase43_rob_5m/checkpoint_0488.pkl` | 0.93 vs robust shadow | **Best PPO agent** |
| `checkpoints/champion_jax/phase42_v2_heuristic_2m/checkpoint_final.pkl` | 0.91 vs heuristic shadow | Stable |
| `checkpoints/champion_jax/gate1_bcscaled_shaped_best_wr071.pkl` | 0.71 vs old heuristic clone | **Frozen, do not overwrite** |

### Full-Trace Shadows (16-slot, BC-trained on expert-vs-expert)

| Path | Data |
|------|------|
| `checkpoints/zoo_distill/robust_shadow_full/zoo_distill_best.pkl` | 200ep robust vs heuristic, 18K transitions |
| `checkpoints/zoo_distill/heuristic_shadow_full/zoo_distill_best.pkl` | 200ep heuristic vs robust, ~18K transitions |
| `data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl` | lb1224 traces ready, BC not trained yet |

### Scaled 8-slot Versions (for PPO training init)

| Path | From |
|------|------|
| `checkpoints/zoo_distill/robust_shadow_8slot_scaled.pkl` | robust 16-slot → act_head×0.08, first 8 slots |
| `checkpoints/zoo_distill/heuristic_shadow_8slot_scaled.pkl` | heuristic 16-slot → act_head×0.08, first 8 slots |

### Kaggle Eval Results

| Agent | vs random | Status |
|-------|-----------|--------|
| robust_shadow (16-slot BC) | **4/4 W** | Passes G1 |
| PPO agent (wr=0.93) | **1/1 W** (verified) | Needs more games |

## What Works

1. **PPO training**: BC-scaled 8-slot init, shaped reward (terminal=0.25, shaped=15, no ship/fleet), lr=1e-5, 3 ppo_epochs, ent_coef_act=0.01, act_rate_penalty=0.005.
2. **Multi-opponent generalization**: Training vs active_random generalizes to heuristic/robust shadows (wr=0.84-0.87).
3. **Full-trace shadows**: No catastrophic decay — wr 0.93→0.88 over 5M (only -5pp vs previous -34pp).
4. **Kaggle eval**: Manual step-through works, agents win vs random.

## What Doesn't Work Yet

1. **Peak-and-decay still exists** (milder now): Peak at 2M, slight decay by 5M.
2. **actP over-selectivity**: p01=0.000, most slots never launch. Policy uses ~1-2/8 slots.
3. **Kaggle vs strong opponents**: Only tested vs random. Need vs heuristic/robust.
4. **lb1224 shadow**: Traces collected but BC not trained yet.
5. **Self-play / multi-opponent mixture**: Not implemented yet.

## Quickstart Commands

### Run PPO Training
```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python -u scripts/_champion_fixed_opponent_probe.py \
  --run-name <name> \
  --frozen-opponent /mnt/data1/orbit_wars/checkpoints/zoo_distill/<shadow>_shadow_8slot_scaled.pkl \
  --resume-from /mnt/data1/orbit_wars/checkpoints/zoo_distill/<shadow>_shadow_8slot_scaled.pkl \
  --total-samples 5000000 --batch-size 128 --learning-rate 1e-5 --ppo-epochs 3 \
  --ent-coef 0.0 --ent-coef-act 0.01 --ent-coef-source 0.02 --ent-coef-target 0.02 --ent-coef-fraction 0.02 \
  --act-rate-penalty-coef 0.005 --act-rate-target 0.5 \
  --reward-mode shaped --terminal-scale 0.25 --shaped-scale 15 \
  --num-slots 8 --grad-clip 0.5 --eval-games 128 --eval-every-samples 1000000 \
  > results/<name>.log 2>&1 &
```

### Kaggle Eval (Manual Step-Through)
```bash
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
CHAMPION_JAX_CKPT=<checkpoint_path> \
python scripts/_eval_champion_kaggle.py
```
Or manual: use `env.reset()` + loop `env.step([agent(obs), []])` + check `env.state[0].reward`.

### Gate 0 Verification
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/verify_ppo_gate0.py
```

### Train New Shadow (e.g., lb1224)
```bash
# Collect traces first if needed:
CUDA_VISIBLE_DEVICES="" python scripts/36_collect_zoo_traces.py \
  --agent lb1224_agent --opponent heuristic_agent \
  --episodes 200 --output data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl \
  --num-slots 16 --drop-noops

# Train BC:
CUDA_VISIBLE_DEVICES=0 python scripts/37_train_zoo_distill.py \
  --data data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl \
  --output checkpoints/zoo_distill/lb1224_shadow_full \
  --epochs 30 --batch-size 256 --lr 3e-4 --hidden-size 256 \
  --num-slots 16 --ent-coef-act 0.02

# Then scale to 8-slot (same pattern as heuristic/robust)
```

## Running Processes (Before Handoff)

**All killed** for clean handoff. GPUs are free.

## Next Steps (Recommended Order)

1. **Kaggle eval of best PPO**: Run 8+ games vs random with `phase43_rob_5m/checkpoint_0488.pkl` to confirm G1.
2. **Kaggle eval vs active_random**: Test if agent beats active_random (G2).
3. **Train lb1224 shadow**: Traces already collected at `data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl`.
4. **Multi-opponent PPO**: Train against mixture of heuristic/robust/lb1224 shadows.
5. **Self-play**: Use past PPO checkpoints as frozen opponents.
6. **Top-K decode** (Phase 41C): Force >1 slot usage at inference without retraining.

## Key Files

| File | Purpose |
|------|---------|
| `scripts/_champion_fixed_opponent_probe.py` | Main PPO training script |
| `scripts/verify_ppo_gate0.py` | Gate 0 verifier |
| `scripts/_eval_champion_kaggle.py` | Kaggle eval (manual step-through) |
| `scripts/36_collect_zoo_traces.py` | Trace collection (no truncation) |
| `scripts/37_train_zoo_distill.py` | BC shadow training |
| `agents/champion_jax_ppo_agent.py` | Kaggle agent wrapper (import-time warmup) |
| `src/jax_rl/ppo.py` | PPO loss/update (multi-slot fixed) |
| `src/jax_rl/policy.py` | Policy architecture |
| `scripts/phase330_selfplay_5m.py` | `create_batched_state` (state parity fixed) |
| `docs/PPO_PROJECT_STATUS_20260607.md` | Full project status doc |
| `docs/PPO_NEXT_PHASE_PLAN_20260607.md` | Phase 41 plan |
| `docs/PPO_OVERNIGHT_RESULTS_20260607.md` | Overnight results |
| `docs/ppo_healthy_learning_gate1_report.md` | Gate 1 report |
