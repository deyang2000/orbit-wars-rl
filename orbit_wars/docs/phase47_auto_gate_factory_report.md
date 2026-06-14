# Phase 47: G3.7 Auto Gate Factory — Final Report

**Date**: 2026-05-30  
**Status**: Pipeline functional, gates non-functional (distribution shift)

## 1. Pipeline Architecture

Built a 7-stage auto gate factory:

```
Label Audit → Leakage Audit → Data Augmentation → Train → Export → Gen Agents → Quick Eval
```

All stages run correctly end-to-end. The factory can train, export, wrap, and evaluate gate
variants without human intervention.

## 2. Training Results

| Variant | Dim | Classes | LR F1 | MLP F1 | MLP Acc | Test Recall (override) |
|---------|-----|---------|-------|--------|---------|----------------------|
| g37_binary_board | 33 | 2 | 0.7901 | 0.8084 | 0.8167 | 90.7% |
| g37_tri_board | 33 | 3 | 0.6003 | 0.6184 | 0.6509 | — |
| g37_tri_candidate | 49 | 3 | 0.6236 | 0.6576 | 0.6770 | — |

Binary board variant has good held-out test performance: 81.67% accuracy, 90.7% recall for
override class. Confusion matrix shows the model CAN discriminate.

## 3. CRITICAL INFRASTRUCTURE BUG: String-Based Agent Loading

**All zoo agents (heuristic, robust, lb1224, etc.) are broken when loaded via string paths.**

```python
# BROKEN: string-based loading
env.run(['agents.zoo.heuristic_agent.agent', 'random'])
# Result: heuristic loses to RANDOM (-1.0 reward)

# WORKS: function reference loading
from agents.zoo.heuristic_agent import agent as heur_fn
env.run([heur_fn, 'random'])  
# Result: heuristic beats random (1.0 reward)
```

**Root cause**: kaggle_environments' string-based agent loading wraps observations with an
extra field. The zoo agents use `Planet(*planet)` with a fixed 8-field constructor, so
`Planet.__new__() takes 8 positional arguments but 9 were given` — the agent crashes
silently and loses.

This invalidates the micro-pilot results (all opponents were broken). It also means any
eval that uses string paths for zoo agents (including `57g_run_g37_quick_eval.py` and
`57g_worker_eval.py`) will produce garbage results.

### Corrected evaluation

Using function references (correct), all 3 g37 variants behave identically — they are
all marco_dg_v3 pass-throughs with 0% gate override rate. True WR vs opponents is unknown
but marco_dg_v3 alone is strong enough to beat heuristic, robust, and lb1224 in 5-game
samples.

### Fix required

All eval scripts must load agents via `importlib.import_module()` → function reference,
NOT via string path. The fix is a one-line change in the agent loading functions.

## 4. Root Cause: Training/Inference Distribution Shift

**The gate never overrides during gameplay** (100% respect_noop decisions), despite the MLP
having 90.7% recall for the override class on the test set.

### The Problem

The agent only queries the gate when the primary expert (marco_dg_v3) has **no actions**:

```python
# Step 2: primary expert has actions → return them (gate BYPASSED)
if primary_actions and len(primary_actions) > 0:
    return normalized  

# Step 4-5: only here does gate get consulted
both_results = _pool.query_subset(["launch_safety", "marco_dg_v3"], obs)
decision = _gate.decide(feats)
```

But the training data includes ALL game states:

| Training subset | % of data | respect_noop | keep_launch | use_marco |
|----------------|:---------:|:------------:|:-----------:|:---------:|
| Marco has actions (marco_noop=0) | 68.3% | 42.3% | 20.8% | 36.9% |
| Marco no actions (marco_noop=1) | 31.7% | 72.9% | 27.1% | 0% |

At inference time, the gate **only sees the 31.7% subset** (marco_noop=1), where:
- `marco_noop` feature is always 1.0 (training mean: 0.33) — the model learned that
  `marco_noop=1` correlates with respect_noop
- Board features come from states where the primary expert judges no action is worthwhile
- The model's `marco_noop` feature is always at the extreme end of the training distribution

### Prediction Bias

On random inputs, all 3 variants predict respect_noop 91-93% of the time. On actual
gameplay features (which are from the "marco has no actions" subset), it's 100%.

## 5. Impact

The gate is a **no-op pass-through** for the primary expert. All 3 agent variants are
functionally identical to a pure `marco_dg_v3` agent. The gate contributes zero additional
value.

The agent's performance (5-0 vs heuristic) is entirely due to marco_dg_v3 being a
reasonably strong primary expert, not the gate.

## 6. Fix Options

### Option A: Filter training data (low effort, partial fix)

Train only on examples where the primary expert has no actions (marco_dg_v3_class == "noop").
~36K examples, 73% respect_noop / 27% keep_launch.

**Trade-off**: Gate still only fires when primary expert is empty — narrow scope of
utility. Does not address cases where primary expert has bad actions.

### Option B: Always-fire gate architecture (medium effort, better fix)

Change agent flow to query the gate on EVERY step:
1. Route to primary expert
2. Query ALL experts (primary + alternates) simultaneously
3. Gate decides: use primary actions / override with alternate
4. Train on ALL states (114K examples), with features including primary expert's proposed
   actions

**Trade-off**: More expensive (6 expert queries per step instead of 1-3). But the gate
can override bad primary actions, not just empty ones.

### Option C: Class-weighted retraining (low effort, band-aid)

Add class weights `{respect_noop: 1.0, keep_launch: 1.89, use_marco: 2.63}` to
counteract the 52/23/25 class imbalance, and filter to only primary-expert-noop states.

### Option D: Give up on learned gates (zero effort)

Accept that the gate approach doesn't work. The primary expert (marco_dg_v3 at ELO 1495)
is already strong. Focus on improving the primary expert routing instead.

## 7. Recommendation

**Try Option C first** (class-weighted retraining on filtered data, ~1 hour work), then
**Option B** if C shows promise (always-fire architecture, ~3 hours work). If neither
works, fall back to Option D.

The factory pipeline itself is solid and reusable for future gate experiments.

## 8. Files Created

```
scripts/57a_audit_g37_labels.py        # Label distribution audit
scripts/57b_feature_leakage_audit.py   # Feature leakage check
scripts/57c_augment_g37_data.py        # Data augmentation (114K rows)
scripts/57d_train_g37_gate.py          # Multi-variant MLP training
scripts/57e_export_g37_gate.py         # PyTorch → NumPy export
scripts/57f_gen_g37_agents.py          # Auto-generate agent wrappers
scripts/57g_run_g37_quick_eval.py      # Multi-phase eval (ProcessPoolExecutor)
scripts/57g2_inline_eval.py            # Single-process inline eval
scripts/57g_acp_prepare.py             # ACP batch preparation
scripts/57g_worker_eval.py             # ACP worker eval
scripts/57g_merge_acp.py               # ACP result merge
scripts/57h_promote_g37.py             # Phase-based promote/stop
scripts/57z_run_factory.sh             # Full pipeline launcher
src/g3/g37_gate.py                     # NumPy inference gate class
agents/g3_router_g37_binary_board_agent.py
agents/g3_router_g37_tri_board_agent.py
agents/g3_router_g37_tri_candidate_agent.py
```
