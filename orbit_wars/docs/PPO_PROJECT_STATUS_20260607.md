# PPO Project Status — 2026-06-07

## Completed Milestones

### 1. Infrastructure Fixes

| Bug | File | Fix | Impact |
|-----|------|-----|--------|
| Seat-data misalignment | `ppo.py:1211` | Player hardcoded to 0 → passed through from caller | P1 logprobs were garbage (KL=17) |
| Multi-slot logprob parity | `ppo.py:_mb_eval_slot` | Replaced with proven `_per_slot_eval` | KL was 662 on zero-step recompute |
| Gate 0 verifier | `scripts/verify_ppo_gate0.py` | 36/36 checks pass | Pipeline correctness baseline |

### 2. BC Shadow Clone Distillation

| Shadow | Data source | Slots | BC loss | actP health | Status |
|--------|------------|-------|---------|-------------|--------|
| heuristic (v1) | vs active_random (虐菜) | 1 | 6.15 | saturated (1.0) | Replaced |
| robust (v1) | vs active_random (虐菜) | 1 | 4.93 | healthy (0.29) | Replaced |
| heuristic HQ | vs robust (高手对打) | 8 | 14.21 | healthy (p99=0.31) | **Active** |
| robust HQ | vs heuristic (高手对打) | 8 | 14.03 | healthy (p99=0.34) | **Active** |

Key finding: 512 hidden vs 256 hidden gave no improvement — data quality, not model capacity, is the bottleneck.

### 3. PPO Training Results

All training: BC-scaled init (8-slot), shaped reward (terminal=0.25x, shaped=15x, no ship/fleet delta).

| Agent | Opponent | Peak wr | @ samples | 5M wr | Pattern |
|-------|----------|---------|-----------|-------|---------|
| BC-scaled | old heuristic (虐菜) | 0.76 | 2M | 0.37 | decay |
| BC-scaled | robust_hq | 0.88 | 1.5M | 0.69 | decay |
| Cross-shadow* | heuristic_hq | 0.88 | 0.5M | 0.59 | decay |

*Cross-shadow: trained vs robust_hq first, then fine-tuned vs heuristic_hq.

**Universal pattern: peak at 2M, decay by 5M. Every single run.**

---

## Current Blocker: Peak-and-Decay

### Symptom

Policy improves to wr 0.76-0.88 within 2M samples, then degrades to 0.37-0.69 by 5M.

### Root Cause

**actP p99 drift**: act probability upper percentile slowly rises from ~0.55 to ~0.95 despite entropy regularization. The act/hep head learns "launch more = more reward" and the entropy coefficient (0.01) is too weak to stop it.

Evidence from cross_shadow_5m:
```
actP p99: 0.55 → 0.64 → 0.59 → ... → 0.95
entropy:  1.7 (already collapsed from 2M checkpoint)
```

### Why It's Hard to Fix

1. **Stronger act entropy** (0.06-0.15): prevents collapse but also prevents learning (wr stays at 0.11-0.18)
2. **Weaker act entropy** (0.01): allows learning but can't prevent eventual collapse
3. **Act-rate penalty** (0.005-0.03): same trade-off
4. **Reward rebalancing** (terminal=0.25, shaped=15): delayed decay but didn't prevent it
5. **5M continuation**: always accelerates the drift

---

## Second Blocker: Over-Selectivity → Complete Silence in Kaggle

### Evidence

Best JAX agent (`gate1_ppo_vs_heuristic_hq_v2_2m/checkpoint_final.pkl`, wr=0.88 vs shadows) evaluated in Kaggle official env:

| Opponent | Result | What happened |
|----------|--------|---------------|
| heuristic | 0/8 | All games lost |
| active_random | 0/3 (timeout) | All games **drawn** |

Diagnostic trace of a single Kaggle step:
```
actions shape=(1, 8, 3), from_id=-1, ships=0.0
```

**All 8 slots output `from_id=-1, ships=0` (no-op).** Every step. The entire game.

Kaggle env treats these as invalid and ignores them. Our agent does literally nothing for 300 steps. active_random launches randomly but can't kill a silent opponent fast enough → game times out → draw (winner=-1).

**This is not a crash. This is the policy intentionally choosing not to launch.**

### Root Cause

actP is extremely bimodal after training:
- `actP p01 = 0.000`: 99% of slots have launch probability < 0.1%
- `actP p99 = 0.55-0.95`: 1% of slots have some launch probability

In the JAX env, initial planet layouts occasionally present a "good enough" opportunity that crosses the p99 threshold, triggering a launch. Over 300 steps, enough launches happen to win games (wr=0.88).

In the Kaggle env, the initial planet distribution differs from JAX env training seeds. No opportunity crosses the threshold → policy stays silent for all 300 steps.

### Combined Effect

```
JAX env:   occasional selective launches → wr=0.88 vs shadows ✅
Kaggle env: zero launches, 300-step silence → wr=0.00 vs everyone ❌
```

The policy learned to be so selective that it cannot generalize across the JAX→Kaggle environment distribution gap. The shaped reward (capture +0.02, lost -0.02) taught it "only launch when very confident" — and the confidence threshold doesn't transfer.

---

## What We've Tried (and What Failed)

| Approach | Result | Why |
|----------|--------|-----|
| Random init, terminal reward | NaN at 4.7M | act saturation → fraction grad explosion |
| Random init, strong act entropy | wr stays at 0.11 | entropy prevents learning |
| BC init (saturated act) | NaN immediately | act already at 1.0 |
| BC scaled init, terminal reward | wr 0.30→0.71 then NaN | act re-saturates |
| BC scaled init, shaped reward | wr 0.30→0.71, stable 2M | peak-and-decay at 5M |
| BC scaled init, rebalanced reward | wr 0.72→0.76 | peak-and-decay same pattern |
| HQ shadows (高手对打数据) | shadows better, same decay | data helps but doesn't fix decay |
| Cross-shadow training | wr=0.88, best yet | still decays at 5M |

---

## Best Artifacts

| Artifact | Path | wr |
|----------|------|-----|
| Best PPO agent | `checkpoints/champion_jax/gate1_ppo_vs_heuristic_hq_v2_2m/checkpoint_final.pkl` | 0.88 vs heuristic_hq shadow |
| Heuristic HQ shadow | `checkpoints/zoo_distill/heuristic_shadow_hq/zoo_distill_best.pkl` | 8-slot, act healthy |
| Robust HQ shadow | `checkpoints/zoo_distill/robust_shadow_hq/zoo_distill_best.pkl` | 8-slot, act healthy |
| Gate 0 verifier | `scripts/verify_ppo_gate0.py` | 36/36 pass |

---

## Analysis: What Would It Take to Succeed?

### The Fundamental Problem

PPO with 8-slot action space + terminal-dominated reward produces a **bi-stable system**:

1. **Too much launching** → act saturates to 1.0 → fraction gradient explodes → NaN
2. **Too little launching** → act saturates to 0.0 → over-selectivity → Kaggle silence
3. **In between** → works briefly (2M samples) → drifts toward (1) or (2)

The entropy/penalty coefficients are a single knob that can't stabilize this bi-stable system — it either pushes too hard (freezes learning) or too soft (can't prevent drift).

### Possible Paths Forward

1. **KL regularization toward BC policy**: Add a KL penalty that anchors the policy near the BC initialization. This provides a "gravitational pull" that prevents drift in either direction.

2. **Periodic BC replay**: Interleave PPO updates with BC updates on the original teacher data. Keeps the policy grounded in teacher-like behavior.

3. **Value-based action pruning**: Instead of letting all 8 slots decide independently, score all possible (source, target) pairs and execute only the top-K. This removes the "more slots = more reward" incentive.

4. **Different action space**: Abandon per-slot act/noop in favor of "always output top-K actions sorted by confidence." This makes the policy inherently selective without needing entropy regularization.

5. **Fix the JAX→Kaggle bridge**: The current `init_state_from_python` call at every step makes Kaggle eval ~100x slower than JAX eval. Without fast Kaggle eval, we can't close the train/eval gap.

### Recommendation

The next iteration should not be another coefficient tuning cycle. The two highest-value moves are:

**A. KL regularization** (smallest code change, addresses drift directly)
**B. Fast Kaggle eval bridge** (enables real feedback loop)

Both can be implemented as single-delta experiments.
