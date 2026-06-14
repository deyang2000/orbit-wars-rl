# Orbit Wars — Public Resource Audit Report

**Date:** 2026-05-26
**Phase:** 16 — Extra Agent / Strategy Harvest
**Scope:** 11 Kaggle notebooks (10 pulled, 1 not found)

---

## Executive Summary

Analyzed 10 public Orbit Wars notebooks. Key discovery: **6 of 10 share the same `build_world` / `plan_moves` heuristic architecture** — a common v4 codebase likely descended from Marco DG's v3 beam-search agent. Only 3 resources offer genuinely novel algorithmic approaches: the rule+ML shot validator hybrid, the rollout-based adaptive planner, and the launch-safety numpy physics library.

---

## Pull Results

| # | Kernel | Author | Status | File | Score Claim |
|---|--------|--------|--------|------|--------------|
| 1 | lb-1200-orbit-wars-ppo-strategy | suneetsaini | OK | lb1200_ppo_strategy.py | LB 1200 |
| 2 | orbit-wars-rule-base-ml-shot-validator-hybrid | konbu17 | OK | rule_ml_hybrid_validator.py | — |
| 3 | orbit-wars-1039-2-lb-launch-safety-heuristic | suntzuisafteru | OK | launch_safety_heuristic.py | — |
| 4 | orbit-wars-physics-aware-architect | yuriygreben | OK | physics_aware_architect.py | — |
| 5 | orbit-wars-v5-adaptive-rollout | wguesdon | OK | v5_adaptive_rollout.py | v3=507, v2=690 |
| 6 | orbit-wars-ffa-mode-aware-strategist | emanuellcs | OK | ffa_mode_aware_strategist.py | — |
| 7 | distance-prioritized-agent-lb-max-score-1100 | ykhnkf | OK | distance_prioritized.py | LB 1100 |
| 8 | lb-score-1101 | safar1 | OK | lb_score_1101.py | LB 1101 |
| 9 | marco-dg-v3-3-top-score-1060-5 | marcodg | OK | marco_dg_v3.py | LB 1060.5 |
| 10 | orbit-wars-tamrazov-ykhnkf-hybrid | konbu17 | NOT FOUND | — | — |
| 11 | orbit-wars-agent-5-charts-code | harukiharada | OK | agent_5_charts.py | — |

**Note:** #10 does not exist on Kaggle. The two constituent kernels (#2 konbu17's hybrid validator and #7 ykhnkf's distance-prioritized) are already covered.

---

## Per-Resource Analysis

### 1. suneetsaini/lb-1200-orbit-wars-ppo-strategy

**File:** `src/from_notebooks/resource_harvest_extra/lb1200_ppo_strategy.py` (3,235 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs, config=None)`, standard signature |
| PPO / RL design | **NO** | Misleading name — purely deterministic heuristic, no neural network, no training |
| Shot validator | NO | No shot-level validation; uses heuristic target scoring |
| Launch safety | **YES** | Sun-segment collision, orbit-aware intercept |
| Physics / orbit inference | **YES** | Static/rotating classification, fleet speed model, intercept solving |
| FFA / 4-player logic | **YES** | Four-player rotating openings, multi-enemy defense |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | **YES** | `build_world` → `plan_moves` pattern supports modular extraction |
| Imitation teacher | **YES** | Deterministic heuristic can generate training traces |
| Zoo-ready | YES | But one of 6 nearly-identical v4 variants |

**Summary:** Rich heuristic agent with 170+ tunable constants, sun-safe geometry, comet awareness, multi-source coordination. The "PPO" name is misleading — no RL component exists. Claimed LB 1200. Part of the v4 shared-infrastructure family.

---

### 2. konbu17/orbit-wars-rule-base-ml-shot-validator-hybrid

**File:** `src/from_notebooks/resource_harvest_extra/rule_ml_hybrid_validator.py` (3,835 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs, config=None)`, but depends on embedded weights.npz |
| PPO / RL design | NO | No RL; uses supervised MLP classifier |
| Shot validator | **YES** | Core contribution: 3-layer MLP (24-dim input) binary classifier scoring shots |
| Launch safety | PARTIAL | Inherited from v4 heuristic planner |
| Physics / orbit inference | PARTIAL | Inherited from v4 heuristic |
| FFA / 4-player logic | NO | 2-player only |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | **YES** | 24-dim feature encoder + ensemble inference is extractable as scoring module |
| Imitation teacher | NO | Only shot-level binary labels, not action distributions |
| Zoo-ready | PARTIAL | Requires regenerating weights.npz for new agent distributions |

**Summary:** Unique hybrid: v4 heuristic planner post-filtered by a learned MLP shot validator (3-layer, 24-dim features, sigmoid output). The MLP rejects moves scoring below 0.4 threshold. Pure NumPy inference — no PyTorch dependency at runtime. **This is the most directly valuable resource for selector_v2/v3**, as the shot validator concept can be extracted and retrained on our agents.

---

### 3. suntzuisafteru/orbit-wars-1039-2-lb-launch-safety-heuristic

**File:** `src/from_notebooks/resource_harvest_extra/launch_safety_heuristic.py` (482 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs)` — note: no `config` parameter |
| PPO / RL design | NO | Pure heuristic |
| Shot validator | NO | No ML validation |
| Launch safety | **YES** | Core focus: sun-collision detection, path safety, intercept solving |
| Physics / orbit inference | **YES** | Best standalone physics library: vectorized numpy, 8-iteration intercept, comet handling |
| FFA / 4-player logic | NO | 2-player only |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | **YES** | Physics utilities are directamente importable |
| Imitation teacher | PARTIAL | Deterministic but focuses on defense |
| Zoo-ready | YES | But compact (300 lines of agent logic) |

**Summary:** The most valuable standalone physics library in this batch. Vectorized numpy functions for orbit prediction, fleet movement, sun collision, and intercept solving. The agent itself is compact (300 lines) and defense-focused. **Extract the physics module as `src/physics/launch_safety.py`.**

---

### 4. yuriygreben/orbit-wars-physics-aware-architect

**File:** `src/from_notebooks/resource_harvest_extra/physics_aware_architect.py` (3,004 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs, config=None)` |
| PPO / RL design | NO | Pure heuristic |
| Shot validator | NO | Heuristic scoring only |
| Launch safety | YES | Inherited from v4 base |
| Physics / orbit inference | YES | Adds step-inference (inferred_step tracking), orbit prediction |
| FFA / 4-player logic | **YES** | FOUR_SOURCE_SWARM, multi-enemy proactive defense |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | YES | Same v4 architecture |
| Imitation teacher | YES | But redundant with other v4 variants |
| Zoo-ready | YES | Low priority due to redundancy |

**Summary:** v4 shared-infrastructure variant. Notable additions: step-inference (tracks turn count when observation step field is unreliable), exposed-planet value multiplier (1.75x), FOUR_SOURCE_SWARM for FFA. Otherwise identical to the other v4 variants.

---

### 5. wguesdon/orbit-wars-v5-adaptive-rollout

**File:** `src/from_notebooks/resource_harvest_extra/v5_adaptive_rollout.py` (1,320 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs)` — no config parameter |
| PPO / RL design | NO | No learned component |
| Shot validator | NO | Rollout-based evaluation, not per-shot validation |
| Launch safety | YES | Inherited from v4 base |
| Physics / orbit inference | YES | Standard v4 physics |
| FFA / 4-player logic | NO | 2-player focus |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | **YES** | The rollout-based plan selection is directly applicable to selector_v3 |
| Imitation teacher | NO | Non-deterministic (rollout outcome varies) |
| Zoo-ready | YES | Unique architecture |

**Summary:** **Most novel approach in this batch.** Generates two candidate move sets (aggressive v2-style vs cautious v4-style), forward-simulates each for 15 ticks with deep-copied state, and selects the plan with higher `my_ships - enemy_ships` end score. Solves the real problem of over-cautious play against weak opponents. The rollout concept is directly applicable to selector_v3's plan scoring.

---

### 6. emanuellcs/orbit-wars-ffa-mode-aware-strategist

**File:** `src/from_notebooks/resource_harvest_extra/ffa_mode_aware_strategist.py` (3,418 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs, config=None)` |
| PPO / RL design | NO | Pure heuristic |
| Shot validator | NO | Heuristic scoring |
| Launch safety | YES | Inherited from v4 |
| Physics / orbit inference | YES | Standard v4 physics |
| FFA / 4-player logic | **YES** | Core differentiator: domination detection (behind/ahead/finishing), elimination bonus (25.0), FFA-specific opening strategies |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | YES | FFA-specific config useful for 4-player modes |
| Imitation teacher | PARTIAL | Only for FFA-specific behavior |
| Zoo-ready | YES | Best FFA agent in this batch |

**Summary:** The same v4 infrastructure but tuned specifically for FFA. Adds domination detection (behind/ahead/finishing multipliers), elimination bonuses, and multi-enemy threat awareness. The only v4 variant with genuine 4-player strategic depth.

---

### 7. ykhnkf/distance-prioritized-agent-lb-max-score-1100

**File:** `src/from_notebooks/resource_harvest_extra/distance_prioritized.py` (3,163 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs, config=None)` |
| PPO / RL design | NO | Pure heuristic |
| Shot validator | NO | Heuristic scoring |
| Launch safety | YES | Inherited from v4 |
| Physics / orbit inference | YES | Standard v4 physics |
| FFA / 4-player logic | YES | FOUR_SOURCE_SWARM, FFA rotating openings |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | YES | Distance-based target ordering |
| Imitation teacher | YES | But redundant with v4 family |
| Zoo-ready | YES | Low priority due to redundancy |

**Summary:** v4 shared-infrastructure variant. Differs from other v4 agents only in parameter tuning (DEFENSE_SHIP_VALUE=0.55, REINFORCE_MAX_SOURCE_FRACTION=0.75, ELIMINATION_BONUS=18.0). Claimed LB 1100. No algorithmic novelty over marco_dg_v3.

---

### 8. safar1/lb-score-1101

**File:** `src/from_notebooks/resource_harvest_extra/lb_score_1101.py` (2,175 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs, config=None)` |
| PPO / RL design | NO | Pure heuristic |
| Shot validator | NO | Heuristic scoring |
| Launch safety | YES | Inherited from v4 |
| Physics / orbit inference | YES | Standard v4 physics |
| FFA / 4-player logic | YES | FFA rotating openings |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | YES | Enemy reinforcement estimation (HOSTILE_REINFORCE_*) is unique |
| Imitation teacher | YES | But redundant with v4 family |
| Zoo-ready | YES | Low priority due to redundancy |

**Summary:** v4 shared-infrastructure variant. Unique features: hostile reinforcement estimation (HOSTILE_REINFORCE_HORIZON, RATIO, CAP) — predicts enemy fleet regeneration. Claimed LB 1101. Finer attack scoring multipliers than other v4 variants.

---

### 9. marcodg/marco-dg-v3-3-top-score-1060-5

**File:** `src/from_notebooks/resource_harvest_extra/marco_dg_v3.py` (2,502 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | **YES** | `agent(obs, config=None)` |
| PPO / RL design | NO | Pure heuristic |
| Shot validator | NO | Heuristic scoring |
| Launch safety | YES | Sun-safe geometry, 8-iteration intercept |
| Physics / orbit inference | **YES** | 1-hop/2-hop chain graph, sync window timing |
| FFA / 4-player logic | YES | EAM opening hook, multi-source coordination |
| Replay mining / EDA | NO | No replay analysis |
| Selector_v2/v3 ready | **YES** | Beam search + chain value function is a different gating mechanism |
| Imitation teacher | YES | Best v4 variant for training data generation |
| Zoo-ready | **YES** | Likely the ancestor of all v4 variants |

**Summary:** The highest-profile public notebook in this batch. Marco DG's v3.3 agent uses beam search + chain value potential function instead of pure greedy/heuristic selection. Features: 1-hop/2-hop chain computation, sync window timing, EAM aggressive opening hook, 8-iteration intercept solver. Claimed LB 1060.5. **This is likely the common ancestor from which the other 5 v4 variants were derived.**

---

### 10. konbu17/orbit-wars-tamrazov-ykhnkf-hybrid — NOT FOUND

This kernel does not exist on Kaggle. The two constituent kernels (konbu17's rule+ML hybrid validator at #2 and ykhnkf's distance-prioritized agent at #7) are already covered.

---

### 11. harukiharada/orbit-wars-agent-5-charts-code

**File:** `src/from_notebooks/resource_harvest_extra/agent_5_charts.py` (607 lines)

| Criterion | Rating | Evidence |
|-----------|--------|----------|
| Runnable agent | PARTIAL | Embedded lightweight agent (300 lines, `agent(obs)`) inside string constant |
| PPO / RL design | NO | Pure heuristic |
| Shot validator | NO | No validation |
| Launch safety | NO | None |
| Physics / orbit inference | NO | None |
| FFA / 4-player logic | NO | None |
| Replay mining / EDA | **YES** | Comparative analysis of 7 public agents + discussion forum mining |
| Selector_v2/v3 ready | NO | Too basic |
| Imitation teacher | NO | Too basic |
| Zoo-ready | NO | Agent targets ~600 LB, not competitive |

**Summary:** Competitive intelligence document, not a deployable agent. Maps 7 public agents across a feature coverage matrix (sun-safe geometry, moving target prediction, fleet arrival ledger, comet awareness, simulation search, validation storytelling) on a 0-1 scale. The embedded agent is a code-golf quality compact heuristic targeting ~600 LB. Most useful as a reference for understanding the competitive landscape.

---

## Structural Insight: The v4 Shared-Infrastructure Family

Six files share the identical `build_world` → `plan_moves` architecture:
1. lb1200_ppo_strategy.py
2. lb_score_1101.py
3. physics_aware_architect.py
4. ffa_mode_aware_strategist.py
5. distance_prioritized.py
6. marco_dg_v3.py

They differ only in configuration constants (~100 tunable parameters) and minor feature toggles. This suggests a common codebase ancestor (likely marco_dg_v3.py) that was forked and independently tuned by different Kaggle competitors.

**Implication for us:** We should integrate ONE representative (marco_dg_v3, the likely ancestor) and extract the parameter differences as config files rather than importing all 6 separately.

---

## Priority Table

### P0 — Immediately Extract & Use

| Resource | Action | Expected Benefit |
|----------|--------|------------------|
| **rule_ml_hybrid_validator (#2)** | Extract 24-dim encoder + MLP inference into `src/rl/shot_validator.py`. Retrain on our replay data. | ML-driven shot quality filtering for selector_v2/v3 |
| **marco_dg_v3 (#9)** | Register as a selector_v2 branch. Extract `target_value()` and beam search. | Beam search + chain value potential over greedy selection |
| **launch_safety_heuristic (#3)** | Extract physics utilities into `src/physics/launch_safety.py`. | Best standalone numpy physics library — vectorized, tested |

### P1 — Encapsulate into Agent Zoo

| Resource | Action | Expected Benefit |
|----------|--------|------------------|
| **v5_adaptive_rollout (#5)** | Clean up and add to zoo. The rollout-based plan selection is an architectural innovation. | Adaptive aggression — selector_v3 can use rollout scoring |
| **ffa_mode_aware_strategist (#6)** | Add to zoo for 4-player league matches. | Best FFA-tuned agent in the public domain |
| **lb1200_ppo_strategy (#1)** | Add to zoo as a reference v4 variant. | Highest claimed LB score (1200) among v4 variants |

### P2 — Reference Only (Extract Modules)

| Resource | Reason | Reference Point |
|----------|--------|-----------------|
| **lb_score_1101 (#8)** | Largely redundant with marco_dg_v3, but enemy reinforcement estimation (HOSTILE_REINFORCE_*) is unique | Extract reinforcement estimation into target scoring |
| **agent_5_charts (#11)** | Competitive intelligence, not an agent | Feature coverage matrix for understanding competitor landscape |
| **physics_aware_architect (#4)** | Redundant with marco_dg_v3 + launch_safety_heuristic | Step-inference concept if needed |
| **distance_prioritized (#7)** | Redundant with marco_dg_v3 | Distance-priority scoring reference |

### P3 — Skip

| Resource | Reason |
|----------|--------|
| **tamrazov-ykhnkf-hybrid (#10)** | Does not exist — constituent parts already covered at #2 and #7 |
| Other v4 variants (#1, #4, #7, #8) | Redundant — marco_dg_v3 covers the same architecture with the added beam search innovation |

---

## Coverage Matrix

| # | Resource | Agent | PPO/RL | ShotVal | LaunchSfty | Physics | FFA/4P | Replay/EDA | Selector | ImitTeacher | Zoo |
|---|----------|-------|--------|---------|------------|---------|--------|------------|----------|-------------|-----|
| 1 | lb1200 ppo strategy | YES | NO | NO | YES | YES | YES | NO | YES | YES | P1 |
| 2 | rule+ML hybrid | YES | NO | **YES** | PARTIAL | PARTIAL | NO | NO | **YES** | NO | P0 |
| 3 | launch safety | YES | NO | NO | **YES** | **YES** | NO | NO | **YES** | PARTIAL | P0 |
| 4 | physics architect | YES | NO | NO | YES | YES | YES | NO | YES | YES | P2 |
| 5 | v5 adaptive rollout | YES | NO | NO | YES | YES | NO | NO | **YES** | NO | P1 |
| 6 | FFA strategist | YES | NO | NO | YES | YES | **YES** | NO | YES | PARTIAL | P1 |
| 7 | distance prioritized | YES | NO | NO | YES | YES | YES | NO | YES | YES | P2 |
| 8 | lb score 1101 | YES | NO | NO | YES | YES | YES | NO | YES | YES | P2 |
| 9 | marco dg v3 | YES | NO | NO | YES | **YES** | YES | NO | **YES** | YES | P0 |
| 11 | agent 5 charts | PARTIAL | NO | NO | NO | NO | NO | **YES** | NO | NO | P2 |

---

## Files Created

### Raw Notebooks
```
notebooks/resource_harvest_extra/
├── 01_lb1200_ppo_strategy/
├── 02_rule_ml_hybrid_validator/
├── 03_launch_safety_heuristic/
├── 04_physics_aware_architect/
├── 05_v5_adaptive_rollout/
├── 06_ffa_mode_aware_strategist/
├── 07_distance_prioritized/
├── 08_lb_score_1101/
├── 09_marco_dg_v3/
└── 11_agent_5_charts/
```

### Extracted Python Scripts
```
src/from_notebooks/resource_harvest_extra/
├── lb1200_ppo_strategy.py
├── rule_ml_hybrid_validator.py
├── launch_safety_heuristic.py
├── physics_aware_architect.py
├── v5_adaptive_rollout.py
├── ffa_mode_aware_strategist.py
├── distance_prioritized.py
├── lb_score_1101.py
├── marco_dg_v3.py
└── agent_5_charts.py
```

### Reports
```
docs/public_resource_audit_report.md      ← this file
docs/replay_resource_report.md            ← Phase 15 companion
```

---

*Report generated by Claude Code based on systematic analysis of 11 public Kaggle resources.*
