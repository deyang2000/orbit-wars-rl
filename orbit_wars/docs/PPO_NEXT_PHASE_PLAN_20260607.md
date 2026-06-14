# PPO Next Phase Plan — 2026-06-07

Merged from Phase 41 framework + local experimental evidence.

---

## 0. Current Diagnosis

### 0.1 Fixed

| Area | Status |
|------|--------|
| Gate 0 verifier | 36/36 pass |
| Seat / player perspective bug | Fixed |
| Multi-slot logprob recompute (`_per_slot_eval`) | Fixed |
| JAX-Kaggle initial-state gap (`env.step([[],[]])`) | Fixed, 100% seed match |
| JIT timeout in Kaggle agent | Fixed by warmup at load time |
| Agent silence (all `from_id=-1`) | Fixed — actually emits 1 action/step |
| HQ shadow distillation | heuristic_hq + robust_hq at 8-slot, act-healthy |
| Training speed | ~28K SPS, sufficient for iteration |

### 0.2 Breakthrough Asset

```
checkpoints/champion_jax/gate1_bcscaled_shaped_best_wr071.pkl
```
- Init: BC 8-slot scaled heuristic clone
- PPO: shaped reward (no ship/fleet deltas), lr=1e-5, ppo_epochs=3
- JAX eval: 91W/37L/0D, 71.1% vs frozen heuristic clone (128 games)
- Status: strongest learned checkpoint in project history
- **Do not overwrite.**

### 0.3 Remaining Blocks

1. **1-slot effective behavior**: despite 8 slots, policy uses ~1 action/step from 1 source
2. **Peak-and-decay**: wr peaks at 2M, by 5M drops to 37% (actP p99 drifts 0.58→0.98)
3. **Kaggle 0% winrate**: 0/16 vs random, all draws — too slow to finish games in 300 steps
4. **Draw equilibrium**: conservative policy creates mutual non-aggression in JAX, masking weakness

### 0.4 Core Hypothesis

The agent does not need more generic entropy tuning. It needs an **expansion-first curriculum**: early neutral capture, multi-source expansion, using multiple slots, and converting planet advantage into wins before timeout.

---

## 1. Evaluation Gates (Kaggle Official Env)

### G0 — Infrastructure

- `verify_ppo_gate0.py` passes
- Kaggle agent loads with JIT warmup
- No 300-step all-noop games

### G1 — Official Random

64 bilateral games vs `random`.

| Metric | Target |
|--------|--------|
| Win rate | ≥ 50% |
| Draw rate | ≤ 30% |
| Non-noop actions/step | > 1 |
| Owned planets @ step 100 | > 3 |
| First neutral capture step | < 50 |
| Invalid actions | 0 |

### G2 — Official active_random

64 bilateral games.

| Metric | Target |
|--------|--------|
| Win rate | ≥ 40% |
| Draw rate | declining |
| Slot utilization | > 1 active slot when legal |

### G3 — Shadow Gate

Only after G1+G2 pass. 64 bilateral vs heuristic_hq, robust_hq.

| Metric | Target |
|--------|--------|
| Win rate vs heuristic_hq | ≥ 10% |
| No regression to 1-slot | required |
| actP p99 | not drifting to 0.95 |

### G4 — Stability

Checkpoint survives 5M without NaN, saturation, silence, or draw collapse. Official performance preserved.

---

## 2. Phase 41A — Behavior Audit (First, No Training)

Write `scripts/phase41_official_behavior_probe.py`. Run against:

| ID | Agent | Opponent | Games |
|----|-------|----------|-------|
| P0 | current PPO peak | random | 64 |
| P1 | current PPO peak | active_random | 64 |
| P2 | heuristic (Kaggle) | random | 64 |
| P3 | robust (Kaggle) | random | 64 |
| P4 | heuristic_hq shadow | random | 64 |

Per-step log: `owned_planets`, `ships`, `legal_source_count`, `launch_capable_slots`, `active_slots`, `valid_launches`, `unique_source_planets`, `ships_sent_total`, `fraction_mean`, `act_prob_p01/p50/p99`.

Per-game: `winner`, `first_launch_step`, `first_neutral_capture_step`, `owned@50/100/200`, `avg actions/step`, `draw_reason`.

Deliverable: `docs/phase41_behavior_audit.md`. Must answer: is the PPO too slow? Too few sources? Ships too small? Bad targets? What does a winning curve look like?

**Our evidence so far** (from direct Kaggle trace): PPO gets `actions=8 in 10 steps`, `P0_planets=1→1`, `P0_ships=11`. Agent launches ~1 action/step from 1 planet. Owns only its starting planet after 10 steps. heuristic gets `actions=1 every 2 steps` but sends ALL ships at once (frac=1.0). The gap is tempo + ship fraction.

---

## 3. Phase 41B — Expansion Reward Baseline

**Goal**: teach early expansion without encouraging spam.

### 3.1 Reward Design

```text
terminal_win       = +0.50
terminal_loss      = -0.50
terminal_draw      = -0.10       ← draw penalty
neutral_capture    = +0.02       ← unchanged
enemy_capture      = +0.05       ← stronger than neutral
owned_planet_adv   = +0.002      ← tiny map control bonus
early_win_bonus    = +0.10*(1-step/300)  ← finish fast
ship_delta         = 0.0         ← keep disabled
fleet_delta        = 0.0         ← keep disabled
```

All components logged separately. Stop if one dominates by >10x.

### 3.2 Short Runs (1M–2M each)

| ID | Init | Opponent | Reward | Samples |
|----|------|----------|--------|---------|
| A0 | current PPO peak | active_random | old (shaped, no draw penalty) | 1M |
| A1 | current PPO peak | active_random | expansion v1 | 2M |
| A2 | BC-scaled 8-slot | active_random | expansion v1 | 2M |

A0 is the control — does old reward work vs an opponent that fights back? A1 is the primary. A2 is the confirmation from scratch.

Output: `results/phase41B/`

### 3.3 PPO Config

```yaml
num_slots: 8
lr: 1e-5  (A0, A1: fine-tune) or 3e-5 (A2: from scratch)
ppo_epochs: 3
ent_coef: 0.0
ent_coef_act: 0.01
ent_coef_source/target/fraction: 0.02
act_rate_penalty_coef: 0.005
grad_clip: 0.5
```

### 3.4 Promotion

Promote if official probe shows: actions/step increases, owned@100 increases, draw rate vs random decreases, no actP saturation.

### 3.5 Critical Reward / Tempo Safeguards

1. `owned_planet_adv` must be scale-audited.
   If it is applied every step, start with `0.0002–0.0005`, not `0.002`.
   Prefer rewarding positive owned-planet delta over rewarding static advantage every step.

2. Add launch effectiveness metrics:
   - `ships_sent / target_ships`
   - `capture_success_after_arrival`
   - `under_send_rate`
   - `overkill_rate`

   The current failure may be caused by insufficient ship fraction, not only low action rate.

3. Do not keep `act_rate_penalty_coef=0.005` as the only default.
   Run at least:
   - `act_rate_penalty_coef=0.0`
   - `act_rate_penalty_coef=0.002`

4. If current-PPO fine-tuning remains conservative, add an aggressive early-expansion BC warm-start:
   collect early-game traces from heuristic / aggressive scripted policy vs random, focusing on the first 50–100 steps.

5. Top-K decode must enforce per-source ship budget.
   Multiple selected slots from the same source cannot independently spend large fractions.
---

## 4. Phase 41C — Slot Utilization

Only if 41B learns expansion but still uses ~1 slot/step.

### 4.1 Top-K Decode (Evaluation Only, No Training)

Same checkpoint, different decode at inference:

- B0: default (Bernoulli threshold)
- B1: top-2 (always launch top 2 scoring slots)
- B2: adaptive (K=1 if 1 owned, K=2 if 2-3 owned, K=3 if ≥4)

If B1/B2 improves official random performance immediately → problem is decode thresholding, not policy quality.

### 4.2 If Top-K Helps

Add gentle active-slot target loss during training:

```text
target = min(3, legal_source_count)
slot_loss = 0.001 * (active_slots - target)^2
```

Only on launch-capable slots. Do not force launches when no legal sources exist.

---

## 5. Phase 41D — Mixed Self-Play

Only after G1 or G2 passes.

### 5.1 Opponent Mixture

Initial (before G1):
```text
active_random: 60%
random:        20%
self-play pool: 20%
```

After G1+G2:
```text
active_random:     30%
self-play pool:    35%
heuristic_hq:      20%
robust_hq:         15%
```

### 5.2 Self-Play Pool

Frozen snapshots: latest promoted, best G1, best G2, current champion, 2 older snapshots. Do not update every PPO step — freeze for fixed windows.

### 5.3 Draw Pressure

Essential: `terminal_draw = -0.10`, `early_win_bonus = +0.10*(1-step/300)`. Without this, self-play converges to mutual slow expansion.

---

## 6. Phase 41E — KL Anchor (Anti-Drift)

Only if expansion policy exists but then drifts (peak-and-decay).

Anchor act/noop head to a reference policy:

```text
KL_act = -stop_gradient(p_ref)*log(p_cur) - (1-stop_gradient(p_ref))*log(1-p_cur)
```

Test coefficients: 0, 0.003, 0.01, 0.03. Start small. Reference = best expansion checkpoint.

---

## 7. Experiment Execution Order

1. **Right now**: Behavior audit (Phase 41A) — probe current PPO vs baselines
2. **If audit confirms tempo gap**: Expansion reward (Phase 41B), A0→A1→A2
3. **If still 1-slot**: Top-K decode ablation (Phase 41C)
4. **If G1 passes**: Mixed self-play (Phase 41D)
5. **If drift appears**: KL anchor (Phase 41E)

---

## 8. Health Metrics (Every Run)

Standard: policy_loss, value_loss, entropy, approx_kl, clip_frac, grad_norm, explained_variance.

Action: act_prob_p01/p50/p99, active_slots_per_step, launch_capable_rate, unique_sources, ships_sent, fraction_mean.

Tempo: owned@50/100/200, neutral_captures@100, first_capture_step, draw_rate.

Red flags: actP p99 → 0.95, capable-slot actP → 0, active_slots stays at 1, draw rate stays high, entropy collapse, NaN.

---

## 9. Stop Rules

- NaN/Inf → stop immediately, save last clean checkpoint
- 0% official random + high draw rate after 1M → stop branch
- JAX improves but official behavior doesn't → deployment gap, stop training
- actP saturation or all-zero capable-slot collapse → stop, investigate reward
- Invalid actions reappear → stop, fix bridge

---

## 10. Success Ladder

| Gate | Criteria | Phase |
|------|----------|-------|
| G1 | ≥50% vs Kaggle random, ≤30% draw | 41B |
| G2 | ≥40% vs Kaggle active_random | 41B/41D |
| G3 | ≥10% vs heuristic_hq shadow | 41D |
| G4 | 5M stable, no decay | 41E |

**Do not promote on JAX-only winrate. Every gate requires Kaggle official evidence.**
