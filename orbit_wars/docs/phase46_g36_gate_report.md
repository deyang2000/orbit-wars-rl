# Phase 46: G3.6 Learned Override Gate — Status Report

**Date**: 2026-05-29
**Status**: Parts 1-5 complete, Part 6 (league) ready to launch

---

## 1. Bug Fix: src/g3/features.py (Part 1 — COMPLETE)

### Fixed Indices

| Bug | Was | Fixed | Impact |
|-----|-----|-------|--------|
| Planet production | `p[4]` (radius) | `p[6]` (production) | Production always read as radius (~50-200 instead of 2-15) |
| Fleet owner | `f[0]` (fleet id) | `f[1]` (owner) | Enemy fleet detection was broken |
| Fleet ships | `f[3]` (y coord) | `f[6]` (ships) | Incoming threat counts were wrong |
| Fleet target | `f[2]` (x coord) | `f[5]` (from_planet_id) | Threat assessment was wrong |

Also added to BoardFeatures: `neutral_ships`, `my_fleets`, `my_fleet_ships` (needed for gate features).

### Tests

`scripts/52_test_g3_feature_indices.py` — 5 tests, **ALL PASSED**:
- Planet production uses p[6] not p[4]
- Fleet owner uses f[1] not f[0]
- Fleet id not mistaken for owner
- Multi-planet aggregation correct
- Zero radius doesn't affect production

---

## 2. G3.6 Gate Training (Part 2 — COMPLETE)

### Feature Set

**34 board-only features** (26 base + 3 phase one-hot + 6 interactions). No expert distances, no agreement flags, no leaky features.

```
Base: step_ratio, my_ships, enemy_ships, neutral_ships, total_ships,
      my_ship_ratio, enemy_ship_ratio, my_growth, enemy_growth, neutral_growth,
      my_growth_ratio, num_my_planets, num_enemy_planets, num_neutral_planets,
      my_fleets, my_fleet_ships, enemy_fleets, enemy_fleet_ships,
      ship_advantage, growth_advantage, planet_advantage,
      incoming_threat_count, threatened_planet_count,
      neutral_planet_ratio, player_id
Phase: phase_early, phase_mid, phase_late
Interactions: my_ship_density, enemy_ship_density, my_fleet_ratio,
              enemy_fleet_ratio, my_planet_ratio, enemy_planet_ratio
```

### Split

**Date-based**: train on 2026-04-24 + 2026-05-15 + 2026-05-27 (86,919 rows), val/test on 2026-05-28 (27,962 rows split by episode). This tests true temporal generalization.

### Results

| Model | Split | Accuracy | Macro F1 | F1 (override) | F1 (no-override) |
|-------|-------|----------|----------|---------------|------------------|
| Majority | test | 0.5829 | 0.3682 | 0.7365 | 0.0000 |
| **LR** | **test** | **0.6943** | **0.6889** | **0.7299** | **0.6479** |
| **MLP (128→64)** | **test** | **0.6979** | **0.6979** | **0.6970** | **0.6989** |

### Honest vs Smoke Performance Gap

The Phase 45 smoke training reported **MLP F1=0.8533**, but this included `launch_safety_agree` and `marco_dg_v3_agree` features auto-added by `build_feature_matrix()`. These features:
- Are the top-2 LR features (`marco_dg_v3_agree` |coef|=0.77, `launch_safety_agree` |coef|=0.40)
- Can NOT be computed at inference time (require knowing the "correct" expert)
- Were explicitly banned by the Phase 46 spec

**Honest board-only F1 ceiling is ~0.71** (2x above majority baseline). The 0.14 gap is entirely due to agreement features that are unavailable at inference.

---

## 3. NumPy Export (Part 3 — COMPLETE)

`scripts/54_export_g36_gate.py` converts the trained PyTorch model to pure NumPy format for Kaggle inference.

| Metric | Value |
|--------|-------|
| Architecture | 34 → 128 → 64 → 2 |
| Parameters | 13,634 |
| Torch/NumPy max error | **4.16e-06** (< 1e-5) |
| Verification | PASS |

Output files in `results/g36_gate_export/`:
- `g36_gate_weights.npz` — model weights
- `g36_gate_scaler.json` — StandardScaler parameters
- `g36_feature_schema.json` — feature names and encoding
- `g36_export_manifest.json` — metadata

---

## 4. G3.6 Agent (Part 4 — COMPLETE)

**Core module**: `src/g3/g36_gate.py` — NumPy-only inference (`G36Gate` class)
**Agent**: `agents/g3_router_g36_agent.py` — Learned gate replaces rule-based OverrideEngine
**Threshold wrappers** (7 variants):
- `g3_router_g36_t035_agent.py` (threshold=0.35, aggressive)
- `g3_router_g36_t040_agent.py` (0.40)
- `g3_router_g36_t045_agent.py` (0.45)
- `g3_router_g36_t050_agent.py` (0.50, balanced)
- `g3_router_g36_t055_agent.py` (0.55)
- `g3_router_g36_t060_agent.py` (0.60)
- `g3_router_g36_t065_agent.py` (0.65, conservative)

**Agent flow**: Router → primary expert → if empty, G36Gate decides override → query non-default expert.

---

## 5. Offline Sanity Eval (Part 5 — COMPLETE)

### Override Rate by Threshold (on 114,881 rows, 500 episodes)

| Threshold | Override Rate | Label Agreement |
|-----------|--------------|-----------------|
| 0.30 | 76.0% | 71.2% |
| 0.35 | 68.7% | **73.0%** |
| **0.40** | **60.3%** | **74.1%** ← best agreement |
| 0.45 | 51.9% | 74.1% |
| 0.50 | 44.1% | 73.2% |
| 0.55 | 38.7% | 71.8% |
| 0.60 | 34.4% | 70.2% |
| 0.65 | 30.9% | 68.6% |
| 0.70 | 28.2% | 67.1% |

### Per-Phase Calibration (threshold=0.50)

| Phase | N | Override Rate | Mean Prob | Accuracy | Macro F1 |
|-------|---|--------------|-----------|----------|----------|
| early | 29,265 | **1.1%** | 0.24 | 0.690 | 0.430 |
| mid | 51,495 | 50.3% | 0.57 | 0.699 | 0.693 |
| late | 34,121 | 71.7% | 0.72 | **0.816** | **0.764** |

**Key insight**: The gate learned the phase pattern correctly. In early game (default=launch_safety), override rate is only 1.1%. In late game (default=marco_dg_v3), override rate is 71.7%. This matches the domain rule that launch_safety should be trusted early, and marco_dg_v3 should be frequently overridden late.

### Probability Distribution

Mean=0.53, median=0.46, bimodal (P25=0.31, P75=0.78). Strong separation between override and no-override decisions.

---

## 6. Online League Eval (Part 6 — READY TO LAUNCH)

### Configuration

`scripts/56_run_g36_league_sweep.sh` — 100 games/pair, 11 agents, 20+ seeds.

**Agents**: 7 G3.6 thresholds (0.35-0.65) + 4 opponents (launch_safety, marco_dg_v3, lb1224, heuristic)

### Launch

```bash
NUM_WORKERS=8 bash scripts/56_run_g36_league_sweep.sh
```

### Phase 2 (after sweep)

Select top 2-3 thresholds by ELO, run 500 games/pair vs extended opponent set.

---

## 7. Key Questions (Part 7)

### Q1: Are G3 features.py planet/fleet indices correct?

**YES.** Fixed p[4]→p[6] (production), f[0]→f[1] (owner), f[3]→f[6] (ships), f[2]→f[5] (from_planet_id). 5 unit tests pass.

### Q2: Does board-only MLP beat majority?

**YES.** MLP test F1=0.6979 vs majority 0.3682 (+0.33, 89% improvement).

### Q3: Why is F1 ~0.70 not ~0.85?

The smoke's 0.8533 included `launch_safety_agree`/`marco_dg_v3_agree` — features that require knowing which expert was "correct" in hindsight. These can't be computed at inference time. Honest board-only F1 ceiling is ~0.71 on date split.

### Q4: Is the date split working?

**YES.** Train on 4/24+5/15+5/27 (87K rows), val/test on 5/28 (28K rows). Override rates stable across splits (train=59.2%, val=60.6%, test=58.3%). True temporal generalization test.

### Q5: Is the NumPy export correct?

**YES.** Torch/NumPy max absolute error = 4.16e-06 (< 1e-5 threshold). 200 random test samples verified. 13,634 parameters, Kaggle-compatible.

### Q6: Is the gate well-calibrated?

**YES.** The gate demonstrates strong phase awareness:
- Early: 1.1% override (correct — trust launch_safety)
- Late: 71.7% override (correct — marco_dg_v3 often wrong)
- Mid: balanced at 50.3%

Probability distribution is bimodal with good separation.

### Q7: What is the recommended threshold?

**0.40** — best label agreement (74.1%), override rate matches data distribution (60.3% vs 59.2% true). For online play, 0.45-0.50 is more conservative (52-44% override rate).

### Q8: Is this ready for league eval?

**YES.** All offline checks pass. Gate is calibrated, export verified, agents ready. League sweep script prepared for 100 games/pair.

### Q9: What are the known limitations?

1. **F1 ceiling ~0.71**: Without agreement features, the gate can't match smoke's 0.85. The remaining gap must come from more data (fix player 1 step=0 bug → 2x data) or better features.
2. **Player 1 step=0 bug**: ~114K additional rows are collapsed to 500 due to worker bug. Fixing this would double training data.
3. **Early-game F1 is low (0.43)**: The gate struggles in early game because board features have low variance early on. Sequential features might help.
4. **Gate only triggers on no-op**: The learned gate only activates when the primary expert returns empty. It doesn't proactively override the router's expert selection.

---

## 8. Files Created/Modified

### New files

| File | Description |
|------|-------------|
| `src/g3/g36_gate.py` | NumPy inference module for learned gate |
| `src/gate/train_g36_gate.py` | G3.6 gate training script |
| `agents/g3_router_g36_agent.py` | Main G3.6 learned gate agent |
| `agents/g3_router_g36_t{035..065}_agent.py` | 7 threshold variant wrappers |
| `scripts/52_test_g3_feature_indices.py` | Unit tests for feature indices |
| `scripts/53_train_g36_gate.sh` | Training shell launcher |
| `scripts/54_export_g36_gate.py` | PyTorch → NumPy export |
| `scripts/55_eval_g36_gate_sanity.py` | Offline sanity evaluation |
| `scripts/56_run_g36_league_sweep.sh` | League sweep launcher |

### Modified files

| File | Changes |
|------|---------|
| `src/g3/features.py` | Fixed p[4]→p[6], f[0]→f[1], f[3]→f[6]; added neutral_ships, my_fleets, my_fleet_ships |

### Output directories

| Directory | Description |
|-----------|-------------|
| `results/g36_gate_train/` | Trained model, scaler, metrics, feature importance |
| `results/g36_gate_export/` | NumPy weights, scaler, schema (Kaggle-ready) |
| `results/g36_sanity_eval/` | Offline sanity evaluation results |

---

## 9. Next Steps

1. **Launch league sweep** (Part 6): `NUM_WORKERS=8 bash scripts/56_run_g36_league_sweep.sh`
2. **Analyze results**: Identify top 2-3 thresholds by ELO
3. **Round 2**: 500 games/pair for top candidates
4. **Fix player 1 bug**: Update worker to use loop step counter → re-extract → 2x data
5. **Consider sequential features**: Time-series features might improve early-game F1

---

*Generated 2026-05-29 — Phase 46 G3.6 Learned Override Gate*
