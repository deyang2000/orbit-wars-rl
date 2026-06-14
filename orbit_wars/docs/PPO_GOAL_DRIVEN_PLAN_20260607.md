# Goal-Driven PPO Plan: From Shadow Clones to Multi-Agent Learner

Date: 2026-06-07

## North Star

Produce a learned JAX PPO agent that achieves **>10% winrate against real Kaggle zoo agents**
(heuristic, robust, lb1224). The path: distill high-quality shadow clones → validate them
→ train PPO against them → evaluate vs originals.

**Do not stop until the goal is reached. If impossible, provide a reasoned explanation.**

---

## Phase 1: Cross-Environment Baseline (Immediate)

**Goal**: Establish whether current best learned checkpoint has ANY cross-environment generalization.

- Agent: `checkpoints/champion_jax/gate1_bcscaled_shaped_best_wr071.pkl` (wr=0.76 vs BC clone in JAX)
- Opponents in Kaggle official env:
  - active_random (weakest)
  - random (baseline)
- Games: 32 each
- Success: wr > 0% (any wins at all)
- If 0%: confirms complete train/eval gap; proceed to Phase 2 (better distillation)

---

## Phase 2: High-Quality Shadow Clone Distillation

**Goal**: Distill 3 zoo agents into JAX PPO policies that closely match the originals.

### Target Agents

| Agent | ELO | Style | Data needed |
|-------|-----|-------|-------------|
| heuristic | 1465 | aggressive mission-based | 500+ episodes |
| robust | 1454 | defensive, strong | 500+ episodes |
| lb1224 | 1492 | complex physics, #1 | 300+ episodes |

### Distillation Pipeline (per agent)

```
1. Collect traces: zoo agent vs active_random, 500 episodes
   → scripts/36_collect_zoo_traces.py
2. Train BC clone: JAX PPO policy, num_slots=1, hidden=256→512
   → scripts/37_train_zoo_distill.py
   → epochs=30+, lr=3e-4, ent_coef_act=0.02 (prevent act saturation)
3. Expand to 8-slot (replicate slot_emb + act_heads)
4. Scale act_head (if saturated, scale by 0.1 to get actP~0.7)
5. Validate: shadow vs original in Kaggle official env
```

### Quality Gate (per agent)

**Shadow clone must achieve ≥10% winrate vs its original in Kaggle env (32 games, bilateral).**

If failure:
- Increase episodes: 500→1000
- Increase hidden: 256→512
- Increase epochs: 30→50
- Add augmented data: different opponent mixtures

If still failure after scaling: document the gap with detailed action-matching statistics.

### Parallel Execution

All 3 agents can be distilled in parallel:
- GPU 0: heuristic trace collection + train
- GPU 1: robust trace collection + train
- lb1224: queue after one GPU frees up (or collect traces on CPU)

---

## Phase 3: Shadow Validation

**Goal**: Confirm each shadow clone is a reasonable approximation.

### Per-Shadow Tests (Kaggle official env)

```
shadow vs original: 64 games bilateral (must be ≥10%)
shadow vs active_random: 32 games (must dominate)
shadow vs random: 32 games (must dominate)
```

Record action-matching metrics:
- % of steps where shadow launches from same source as original
- % of steps where shadow targets same planet
- Action count distribution (shadow vs original)

---

## Phase 4: PPO Training Against Shadows

**Goal**: Train PPO agents from BC-scaled init (Phase 2 output) against frozen shadow clones.

### Curriculum

```
Stage 4a (2M smoke): BC-scaled init vs frozen shadow_clone
  - reward: shaped, rebalanced (terminal=0.25, shaped=15)
  - goal: NaN-free, wr stable or improving
  - stop if: wr < initial - 5pp for 2 consecutive evals

Stage 4b (5M): Continue if 4a passes
  - goal: wr ≥ initial + 5pp
  - save best checkpoint

Stage 4c (20M): Continue if 4b passes
  - goal: wr ≥ 0.70 vs shadow
  - stronger entropy if act saturation appears

Stage 4d (100M): Continue if 4c passes
  - goal: sustained wr ≥ 0.75
  - periodic eval vs original Kaggle agent
```

### Per-Shadow Training

Train separately against each shadow:
1. PPO vs frozen heuristic_shadow_8slot
2. PPO vs frozen robust_shadow_8slot
3. PPO vs frozen lb1224_shadow_8slot

### Error Handling

- NaN → save last clean checkpoint, reduce lr/grad_clip, restart
- act saturation → increase ent_coef_act, restart from last clean ckpt
- entropy collapse → same fix
- wr plateau → continue (not a bug), adjust reward if plateau > 3M

---

## Phase 5: Evaluation vs Real Kaggle Agents

**Goal**: Test trained PPO agents against real zoo originals.

### Per-Agent Eval

```
trained_PPO vs heuristic: 64 bilateral
trained_PPO vs robust: 64 bilateral
trained_PPO vs lb1224: 64 bilateral
trained_PPO vs active_random: 32
trained_PPO vs random: 32
```

Success criteria:
- ≥10% wr vs corresponding original
- Clear improvement over Phase 1 baseline (0/8 vs heuristic)

---

## Phase 6: Multi-Shadow Mixed PPO (Conditional)

**Only if Phase 4-5 succeed for individual shadows.**

Train PPO against a MIXTURE of frozen shadow clones (randomly sample opponent each episode):
- heuristic_shadow_8slot
- robust_shadow_8slot
- lb1224_shadow_8slot

Goal: produce a single agent that can beat multiple real zoo agents.

---

## Success Definition

| Level | Criteria |
|-------|----------|
| Minimum | Single shadow clone achieves ≥10% vs original |
| Good | PPO trained agent achieves ≥10% vs original |
| Great | Single PPO agent achieves ≥10% vs 2+ originals |
| Excellent | Multi-shadow PPO achieves ≥20% vs multiple originals |

## Stop Conditions

If ALL of the following are true after completing Phases 1-5, stop and document:
1. No shadow clone reaches ≥10% vs original despite scaling
2. No PPO-trained agent reaches ≥10% vs any original
3. Quantitative evidence of fundamental train/eval gap

---

## Execution Order

```
NOW:
  Phase 1: eval 2M peak vs active_random (GPU 1, Kaggle env)
  Phase 2: collect traces for heuristic + robust (GPU 0, JAX env)

NEXT:
  Phase 2: train better BC clones (both GPUs)
  Phase 3: validate shadows vs originals

THEN:
  Phase 4-6: PPO training + eval
```
