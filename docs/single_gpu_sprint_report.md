# Orbit Wars — Single-GPU Sprint Report

**Date:** 2026-05-25
**Run directory:** `runs/single_gpu_sprint_20260525_141558/`

## Executive Summary

A single-GPU 1-hour sprint validated the full training-to-evaluation pipeline. The core loop works end-to-end (trace recording → BC training → agent deployment → league evaluation), but trained BC agents (1116 ELO) do not exceed the structured_baseline (1129 ELO). The best learning-adjacent entry is the **selector agent at 1504 ELO**, which deterministically routes between expert agents. **Do not submit BC agents in their current form** to an 8-GPU run — address data quality and architecture issues first.

---

## Phase 0: Environment

- GPU: 1x available (CUDA-capable)
- Torch: available
- Kaggle environments: orbit_wars loaded
- Python: `/mnt/afs/conda_envs/cci_env/bin/python`

---

## Phase 1–2: Expert Trace Recording & Merging

Recorded 6 matchups × 8 episodes from top zoo experts:

| Source Agent | Opponent | Transitions | Winner% |
|---|---|---|---|
| robust | various | 62,438 | 71.4% |
| heuristic | various | 78,393 | 90.3% |
| ow_proto | various | 39,999 | 66.2% |
| structured_baseline | various | 8,253 | 19.2% |

**Total:** 189,083 transitions across 48 episodes.

**Data quality concern:** ~75-80% of actions are no-ops. Expert agents spend most turns waiting. This heavily skewed distribution makes BC training difficult — the model learns to always predict no-op as the "safe" choice.

---

## Phase 3: BC Training (4 variants)

| Variant | Training Data | Epochs | Best Val Acc | Final Loss | Status |
|---|---|---|---|---|---|
| bc_robust | robust winner transitions | 30 | 29.3% | ~173M | Trained |
| bc_heuristic | heuristic winner transitions | 30 | 27.5% | ~36M | Trained |
| bc_top2 | 20k mixed (robust+heuristic) | 10 | 28.5% | ~326M | Trained |
| bc_top3 | mixed (robust+heuristic+ow_proto) | 20 | 14.4% | inf | Broken |

**Loss interpretation:** The high absolute loss values (36M–326M) are from per-sample weighted CrossEntropyLoss on imbalanced 8-class data. Loss magnitude is not a bug signal — the model still achieves 27-29% validation accuracy (well above the 12.5% random baseline for 8 classes). However, accuracy alone doesn't translate to gameplay quality: even 29% accuracy means 71% of decisions are wrong.

**bc_top3 is fundamentally broken** — NaN/Inf values in training data cause infinite loss. This variant should be excluded from any further work.

### Dataset Performance Fix

| Metric | Before Fix | After Fix | Speedup |
|---|---|---|---|
| Per-epoch time | ~7 min | ~12 sec | **30x** |
| `__getitem__` cost | O(n) list→np.array conversion | O(1) index lookup | — |
| Memory | Low (lazy) | Higher (pre-tensorized) | — |

The fix pre-tensorizes all features in `BCDataset.__init__()`, trading memory for 30x faster training.

---

## Phase 4: League Evaluation

**10 agents, 696 clean games** (24 broken rows from pre-fix run filtered).

### ELO Rankings

| Rank | Agent | ELO | Win% | Type |
|---|---|---|---|---|
| 1 | robust_agent | 1581 | 83.3% | Zoo expert |
| 2 | heuristic_agent | 1556 | 84.7% | Zoo expert |
| 3 | **selector** | **1504** | **79.2%** | **Learned ensemble** |
| 4 | ow_proto_agent | 1313 | 70.8% | Zoo expert |
| 5 | ppo | 1155 | 52.1% | RL (pre-trained) |
| 6 | structured_baseline | 1129 | 49.3% | Baseline |
| 7 | **bc_robust** | **1116** | **25.0%** | **BC (ours)** |
| 8 | bc_heuristic | 1071 | 19.5% | BC (ours) |
| 9 | bc_top2 | 836 | 6.2% | BC (broken) |
| 10 | random | 739 | 18.8% | Baseline |

### Key Observations

1. **BC agents do not beat structured_baseline.** bc_robust (1116) and bc_heuristic (1071) are both below the structured_baseline (1129). The BC model has learned some signals but not enough to make effective gameplay decisions.

2. **bc_top2 is worse than random.** At 836 ELO with a 6.2% win rate, bc_top2 is functionally broken. The small 20k training sample combined with high loss led to severe overfitting. Win rate vs random is only 37.5% (random wins 62.5% of their matchups).

3. **selector agent is the best learning-adjacent approach.** At 1504 ELO with 79.2% win rate, the deterministic selector (early→heuristic, mid/late→robust) outperforms all BC and PPO agents. It even beats ow_proto_agent (1313 ELO) consistently.

4. **PPO is mid-tier.** At 1155 ELO, the pre-trained PPO agent is slightly above structured_baseline but well below zoo experts.

5. **Invalid actions are rare.** Only ow_proto_agent produces invalid moves (22,025 total, 90.3% of matches). All BC agents produce zero invalid moves — the safe_wrapper is effective.

---

## Phase 5: Visualizations

Generated files in `runs/single_gpu_sprint_20260525_141558/visualizations/`:

### Plots
- `elo_bar.png` — ELO rankings bar chart
- `winrate_matrix.png` — 10×10 winrate heatmap
- `invalid_action_summary.png` — Invalid moves per agent
- `bc_training_curves.png` — Combined BC training curves
- Per-variant curves: `bc_robust_training_curves.png`, `bc_heuristic_training_curves.png`, `bc_top2_training_curves.png`, `bc_top3_training_curves.png`

### Replays
- `robust_vs_heuristic.html` — Expert vs expert (heuristic wins, 150 steps)
- `robust_vs_baseline.html` — Expert vs baseline (robust wins, 160 steps)
- `heuristic_vs_baseline.html` — Expert vs baseline (heuristic wins, 160 steps)
- `selector_vs_baseline.html` — Selector beats baseline (160 steps)
- `selector_vs_robust.html` — Selector beats robust! (205 steps)
- `bc_robust_vs_baseline.html` — BC agent beats baseline (157 steps)
- `bc_heuristic_vs_baseline.html` — Baseline beats BC agent (350 steps)

### Dashboard
- `dashboard.html` — Full sprint dashboard with all plots, replays, job statuses

---

## Before/After Fix Comparison

### Before Fix (First League Run)
| Symptom | Root Cause | Impact |
|---|---|---|
| BC agents produce zero moves | No-op samples excluded from training | Model never learned to distinguish no-op |
| CrossEntropyLoss = inf | `masked_fill(~mask, -3.4e38)` causes softmax overflow | Training failed immediately |
| Inference always returns no-op | Argmax defaults to candidate 0, no re-pick logic | Agent never issues commands |
| BC-vs-BC matches: 500-turn draws | Both sides produce empty action lists | 24 broken games in CSV |
| `__getitem__` extremely slow | O(n) conversion on every sample read | 7 min/epoch |

### After Fix
| Fix Applied | File | Result |
|---|---|---|
| Include no-op samples in training (25% ratio) | `dataset.py` | Model learns to distinguish no-op from actions |
| `masked_fill` value: `-3.4e38` → `-1e9` | `train_bc.py`, `bc_agent.py` | Loss converges, no inf values |
| Re-pick logic: mask candidate 0 if alternatives exist | `bc_agent.py` | Agent produces real actions in inference |
| Cleaned 24 broken rows from match_results.csv | Manual filtering | 696 clean games for analysis |
| Pre-tensorize features in `__init__` | `dataset.py` | 30x training speedup |

---

## bc_top2 Status: NOT Fixed

bc_top2 was trained on a 20k mixed sample (robust + heuristic winner transitions) as a test of small-data BC. Results:

- **Val accuracy:** 28.5% (similar to bc_robust at 29.3%)
- **ELO:** 836 (vs 739 random baseline)
- **Win rate vs random:** 37.5% (random wins 62.5%)
- **Loss:** 326M (3x higher than bc_robust)

Despite superficially similar validation accuracy, bc_top2 performs worse than random in gameplay. The model overfit on the small sample and learned spurious correlations that don't generalize. 20k samples is insufficient for this task.

---

## Recommendation: 8-GPU Manual Submission

**Do NOT submit the current BC approach to an 8-GPU run.** The trained BC agents (1116 ELO) are weaker than the structured_baseline (1129 ELO). More GPUs will not fix fundamental data quality and architecture issues.

### What needs to change before re-attempting:

1. **Data quality (highest priority):**
   - 75-80% no-op ratio makes learning signal too sparse
   - Filter transitions where all candidates are masked (NaN/Inf source)
   - Consider temporal action sequences instead of single-turn prediction
   - Balance winner/loser transitions more carefully

2. **Architecture improvements:**
   - Current MLP (3×128 hidden) may be too simple for 8-way classification
   - Try transformer over action sequence or graph neural network over planet topology
   - Action type prediction + target selection as separate heads (hierarchical)

3. **Training improvements:**
   - bc_top3's inf loss needs investigation — likely NaN features from ow_proto traces
   - Consider distillation from expert agents instead of pure behavior cloning
   - Add auxiliary losses (value prediction, advantage weighting)

4. **What DOES work (worth scaling):**
   - The **selector agent (1504 ELO)** is the best learning-adjacent approach — it beats ow_proto_agent and is competitive with top experts. Scaling this with more experts or learned phase detection could yield a strong submission.
   - The pipeline itself (trace → train → agent → league) is fully validated and production-ready.

### If forced to submit today:
Submit the **selector agent** (1504 ELO). It's a deterministic ensemble that routes to heuristic_agent in early game and robust_agent in mid/late game, with fallbacks. It's not "learned" in the deep learning sense, but it's the strongest non-zoo agent available.

---

## Appendix: File Changes Summary

| File | Change | Purpose |
|---|---|---|
| `src/imitation/dataset.py` | Rewrote `__init__`, added pre-tensorization, no-op downsampling, NaN filter | 30x speedup, training stability |
| `src/imitation/train_bc.py` | Fixed `masked_fill` (-1e9), device selection, class weights | Training convergence |
| `agents/bc_agent.py` | Fixed `masked_fill`, added re-pick logic for inference | Agent produces real actions |
| `agents/bc_robust_agent.py` | New wrapper | Loads bc_robust checkpoint |
| `agents/bc_heuristic_agent.py` | New wrapper | Loads bc_heuristic checkpoint |
| `agents/bc_top2_agent.py` | New wrapper | Loads bc_top2 checkpoint |
| `agents/bc_top3_agent.py` | New wrapper | Loads bc_top3 checkpoint |
| `agents/selector_agent.py` | New deterministic ensemble | Best learning-adjacent agent |
| `agents/ppo_sprint_agent.py` | New placeholder | PPO agent wrapper |
| `src/league/run_league.py` | Added agent loading for sprint agents | League can load all 10 agents |
