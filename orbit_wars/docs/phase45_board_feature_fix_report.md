# Phase 45 Completion Report — Board Feature Extraction Fix

**Date**: 2026-05-29  
**Goal**: Fix the all-zero board feature extraction bug discovered in Phase 44, re-extract with correct planet/fleet indices, and assess whether board features improve override prediction.

---

## 1. Root Cause

### The Bug

In `scripts/45_worker_gate_extract.py` and `scripts/45_extract_gate_examples.py`, planet ownership was checked with:

```python
isinstance(p, dict) and p.get("owner") == player_id
```

**Planets are lists, not dicts** — format is `[id, owner, x, y, radius, ships, production]`. The `isinstance(p, dict)` check filtered **100% of planets** to neutral/ignored, producing all-zero ship counts, planet counts, and growth rates.

### Index errors (also fixed)

| Field | Wrong index (old) | Wrong value | Correct index | Correct value |
|-------|-------------------|-------------|---------------|---------------|
| Planet production | `p[4]` | radius | `p[6]` | production (growth rate) |
| Planet ships | `p[4]` | radius | `p[5]` | ship count |
| Fleet owner | `f[0]` | fleet id | `f[1]` | owner |
| Fleet ships | `f[3]` | x coordinate | `f[6]` | ship count |

Verified from Kaggle source code (`orbit_wars.py`).

---

## 2. What We Fixed

### New files

| File | Role |
|------|------|
| `src/gate/board_parser.py` | Correct `BoardState` dataclass + `parse_observation()` with verified indices |
| `scripts/49_audit_observation_schema.py` | Samples episodes to verify observation structure against source |
| `scripts/50_validate_gate_features.py` | Hard validation — exits 1 if critical features are all-zero |

### Edited files

| File | Changes |
|------|---------|
| `scripts/45_worker_gate_extract.py` | Helper functions `_get_planet_owner()`, `_get_planet_ships()`, `_get_planet_growth()` for list/dict/object; fleet features; threat features; episode metadata |
| `scripts/45_extract_gate_examples.py` | Same helper functions + fleet/threat features + episode metadata |
| `scripts/48_gate_smoke_train.py` | 3-way feature comparison (expert/board/combined); episode-level split; label leakage detection |

---

## 3. Re-extraction Results

**Configuration**: 4 ACP jobs × 125 episodes = 500 total episodes  
**Output**: `data/gate_dataset/gate_featurefix_500ep.parquet` — **224,762 rows, 496 unique episodes**

### Validation (Phase 44 vs Phase 45)

| Feature | Phase 44 (broken) | Phase 45 (fixed) |
|---------|-------------------|-------------------|
| `my_ships` | ALL ZERO | mean=1102.5, 90.5% non-zero |
| `enemy_ships` | ALL ZERO | mean=1460.1, 95.7% non-zero |
| `num_my_planets` | ALL ZERO | mean=9.1, 90.5% non-zero |
| `num_enemy_planets` | ALL ZERO | mean=11.7, 95.7% non-zero |
| `my_growth` | ALL ZERO | mean=25.9, 90.5% non-zero |
| `enemy_growth` | ALL ZERO | mean=33.3, 95.7% non-zero |
| `my_fleets` | MISSING | mean=7.4 |
| `my_fleet_ships` | MISSING | mean=210.0 |

All 44 features now populated and validated. Script `50_validate_gate_features.py` passes (exit 0).

---

## 4. Gate Smoke Training — 3-Way Feature Comparison

**Split**: Episode-level 80/20 (397 train / 99 val episodes) — no data leakage across episodes.  
**Models**: Logistic Regression + MLP (2-layer, 64 hidden).

### Results Table

| Feature Set | Model | Accuracy | Macro F1 | F1 (override) | F1 (no-override) |
|-------------|-------|----------|----------|---------------|------------------|
| Majority Baseline | — | 0.5338 | 0.3480 | 0.0000 | 0.6960 |
| Expert-only | LR | 0.7322 | 0.7284 | 0.6960 | 0.7607 |
| Expert-only | MLP | 0.9943 | 0.9943 | — | — |
| **Board-only** | **LR** | **0.7574** | **0.7555** | **0.7341** | **0.7769** |
| **Board-only** | **MLP** | **0.8677** | **0.8674** | **0.8616** | **0.8732** |
| Combined | LR | 0.7391 | 0.7360 | 0.7075 | 0.7645 |
| Combined | MLP | 0.9936 | 0.9936 | — | — |

### Key Findings

**Finding 1 — Board features beat expert features in honest comparison**  
Board-only LR F1=0.7555 vs expert-only LR F1=0.7284. Board state is genuinely more predictive of override decisions than expert distances.

**Finding 2 — Expert features have LABEL LEAKAGE**  
Expert-only MLP hits 99.4% F1 — but this is because `launch_safety_dist` and `marco_dist` are direct inputs to the `override_label` formula (`best_expert = argmin(ls_dist, md_dist)`). The MLP memorizes the label definition, not the underlying game dynamics. The board-only MLP at **86.7%** is the honest, usable signal.

**Finding 3 — Combined features don't help**  
Combined LR F1 (0.7360) is lower than board-only (0.7555). Combining expert distances with board features adds noise because the distances correlate with the label definition.

**Finding 4 — Early phase is most predictable**  
Board-only LR accuracy by phase: early=81.2%, mid=59.7%, late=77.0%. Mid-phase override detection is hardest — partial board dynamics make decisions ambiguous.

### Top Board Features (LR |coef|)

| Rank | Feature | |coef| |
|------|---------|-------|
| 1 | `step_ratio` | 0.5493 |
| 2 | `my_fleet_ships` | 0.2901 |
| 3 | `enemy_growth` | 0.1865 |
| 4 | `my_growth` | 0.1395 |
| 5 | `my_growth_ratio` | 0.1369 |
| 6 | `total_ships` | 0.1019 |
| 7 | `enemy_ships` | 0.0904 |

Ship counts, fleet presence, and growth rates are the strongest board predictors of override need.

---

## 5. Comparison: Phase 44 vs Phase 45

| Metric | Phase 44 (broken) | Phase 45 (fixed) |
|--------|-------------------|-------------------|
| Data rows | 448,092 | 224,762 (500 episodes) |
| Board features | ALL ZERO | All populated, validated |
| Best honest LR F1 | 0.7284 (expert, no board) | **0.7555** (board only) |
| Best honest MLP F1 | N/A (no board) | **0.8674** (board only) |
| Split | Step-threshold (leaky) | Episode-level (clean) |
| Label leakage detected? | No (missed) | **Yes** — flagged |

Phase 45 achieves better prediction from real board state with a clean split, while Phase 44's "good" results were inflated by (a) expert distance label leakage and (b) step-threshold split leakage.

---

## 6. Key Questions Answered

### Q1: Was the root cause found and fixed?
**YES**. Planets are lists `[id, owner, x, y, radius, ships, production]` not dicts. `isinstance(p, dict)` filtered all planets to zero. Fixed with format-agnostic helpers. Also fixed production index (p[6] not p[4]) and fleet ship index (f[6] not f[3]).

### Q2: Are board features now non-zero and plausible?
**YES**. Validation passes. Mean values are sensible: ~9 my planets, ~12 enemy planets, ~1100 my ships, ~1460 enemy ships, ~26 my growth. 90.5-95.7% non-zero rates.

### Q3: Do board features improve override prediction?
**YES**. Board-only LR F1=0.7555 beats expert-only LR F1=0.7284 (+2.7pp). Board-only MLP achieves 0.8674 honest F1 — from board state alone, without label-leaking expert distances.

### Q4: Is the override signal learnable?
**YES**. Best honest F1 of 0.8674 (board-only MLP) far exceeds majority baseline 0.3480 (+51.9pp). The override decision can be predicted from board state.

### Q5: What happened with the expert-only MLP scoring 99.4%?
**Label leakage**. `launch_safety_dist` and `marco_dist` are used to compute `override_label` (via `best_expert = argmin(ls_dist, md_dist)`). Including these features in training leaks the label formula. The model isn't learning game dynamics — it's memorizing the rule that generated the labels. For G3.6, we must exclude expert distance features from the learned gate.

### Q6: Is G3.6 learned override gate ready?
**YES**, with caveats:
- **Use board features only** (not expert distances) for honest signal
- **Expect ~86-87%** honest accuracy from board state
- 500 episodes (224K steps) with episode-level split is adequate for smoke validation
- Full-scale extraction (1000+ episodes) would improve statistical power but isn't required before starting G3.6

### Q7: What about the `src/g3/features.py` bug?
`src/g3/features.py` still reads production at wrong index (`p[4]` instead of `p[6]`) and fleet ships at wrong index (`f[3]` instead of `f[6]`). This affects G3 router agent feature quality. Fixing it is a separate task — the Phase 45 fix is in the gate extraction pipeline only, not in G3's feature extraction.

---

## 7. Next Steps

1. **G3.6 Learned Override Gate** — Train a lightweight gate classifier using board-only features + phase, excluding expert distances. Expected honest accuracy ~86-87%.
2. **Fix `src/g3/features.py`** — Correct planet/fleet indices in G3's feature pipeline (separate task).
3. **Full-scale extraction** (optional) — Expand from 500 to 1000+ episodes for more robust training data.

---

## 8. Files Changed / Created

### New
- `src/gate/board_parser.py` — Correct board state parsing
- `scripts/49_audit_observation_schema.py` — Observation schema audit
- `scripts/50_validate_gate_features.py` — Hard validation with exit codes

### Modified
- `scripts/45_worker_gate_extract.py` — Fixed planet/fleet parsing
- `scripts/45_extract_gate_examples.py` — Fixed planet/fleet parsing
- `scripts/48_gate_smoke_train.py` — 3-way comparison, episode split, label leakage detection

### Output
- `data/gate_dataset/gate_featurefix_500ep.parquet` — 224,762 rows, all features validated
- `data/gate_dataset/feature_validation_report.md` — Validation pass
- `results/gate_smoke_featurefix_v2/gate_smoke_report.md` — Smoke training report
- `results/official_replay_analysis/feature_stats.csv` — Per-feature statistics

---

*Generated 2026-05-29 — Phase 45 complete*
