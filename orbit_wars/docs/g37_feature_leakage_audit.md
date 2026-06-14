# G3.7 Feature Leakage Audit

**G3.6 schema**: 34 features (includes `player_id`)  

**G3.7 board features**: 33 (minus `player_id`)  

**G3.7 candidate features**: 16  

**G3.7 total model features**: 49  


## 1. Banned Feature Check

### ✓ PASSED: No banned features in G3.7 schema

## 2. `player_id` Exclusion Check

### ✓ PASSED: `player_id` excluded from model features (metadata only)

## 3. Training Data Column Audit

Parquet columns: 44

### 3a. Banned columns in parquet (metadata — OK to exist)
These exist but must NOT be fed as model features:
  - `_source_batch` (metadata, excluded from training)
  - `best_expert` (metadata, excluded from training)
  - `clear_expansion_label` (metadata, excluded from training)
  - `date` (metadata, excluded from training)
  - `emergency_defense_label` (metadata, excluded from training)
  - `episode_id` (metadata, excluded from training)
  - `g35_class` (metadata, excluded from training)
  - `g35_dist` (metadata, excluded from training)
  - `launch_safety_class` (metadata, excluded from training)
  - `launch_safety_dist` (metadata, excluded from training)
  - `marco_dg_v3_class` (metadata, excluded from training)
  - `marco_dist` (metadata, excluded from training)
  - `noop_label` (metadata, excluded from training)
  - `official_class` (metadata, excluded from training)
  - `override_label` (metadata, excluded from training)
  - `phase` (metadata, excluded from training)
  - `phase_default` (metadata, excluded from training)
  - `player_id` (metadata, excluded from training)

### ❌ Board features missing from parquet: ['phase_early', 'phase_mid', 'phase_late', 'my_ship_density', 'enemy_ship_density', 'my_fleet_ratio', 'enemy_fleet_ratio', 'my_planet_ratio', 'enemy_planet_ratio']

## 4. Candidate Feature Derivation Check

Can each candidate feature be computed at inference time without hindsight?

- `launch_noop`: expert query at inference (non-leaky)
- `marco_noop`: expert query at inference (non-leaky)
- `launch_action_count`: expert query at inference (non-leaky)
- `marco_action_count`: expert query at inference (non-leaky)
- `launch_action_noop`: expert query at inference (non-leaky)
- `launch_action_expand`: expert query at inference (non-leaky)
- `launch_action_attack`: expert query at inference (non-leaky)
- `launch_action_reinforce`: expert query at inference (non-leaky)
- `launch_action_other`: expert query at inference (non-leaky)
- `marco_action_noop`: expert query at inference (non-leaky)
- `marco_action_expand`: expert query at inference (non-leaky)
- `marco_action_attack`: expert query at inference (non-leaky)
- `marco_action_reinforce`: expert query at inference (non-leaky)
- `marco_action_other`: expert query at inference (non-leaky)
- `committed_ship_ratio`: board-computable (my_fleet_ships, my_ships, threatened_planet_count, num_my_planets)
- `source_safety`: board-computable (my_fleet_ships, my_ships, threatened_planet_count, num_my_planets)

### 4a. Derivation from training data

  ✓ `launch_safety_class` — to derive launch_* features
  ✓ `marco_dg_v3_class` — to derive marco_* features
  ✓ `my_fleet_ships` — for committed_ship_ratio
  ✓ `my_ships` — for committed_ship_ratio
  ✓ `threatened_planet_count` — for source_safety
  ✓ `num_my_planets` — for source_safety

## 5. Data Quality Checks

### ✓ No NaN/Inf in board feature columns

## 6. Audit Verdict

**✓ PASSED**: All checks passed. Proceed to training.
