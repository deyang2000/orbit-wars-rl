# Resource Integration Report — Phase 14

**Date:** 2026-05-26
**Run dir:** `runs/resource_integration_20260526_070352/`
**Status:** All new agents packaged, validator written, selector_v2 written. Leagues pending user execution.

---

## 1. New Agent Packaging — SUCCESS

All three new agents import, load, and run successfully vs random in a 1-game smoke test.

| Agent | Source | File | Lines | Status |
|-------|--------|------|-------|--------|
| **lb1224_agent** | scenerysunfireink/orbit-wars-lb-1224-fork | `agents/zoo/lb1224_agent.py` | ~3300 (delegates) | **OK** |
| **v25_agent** | mohit98765/orbit-wars-v25-improved-inference | `agents/zoo/v25_agent.py` | 633 (delegates) | **OK** |
| **tactical_fleet_agent** | avikdas567/orbit-wars-tactical-fleet-control-and-expansion | `agents/zoo/tactical_fleet_agent.py` | ~400 (delegates) | **OK** (fixed CENTER import bug) |

Packaging approach:
- Thin wrapper files in `agents/zoo/` that set up `sys.path` and import from `src/from_notebooks/resource_harvest/`
- All expose `def agent(obs, config=None)` signature
- Import-triggered side effects: none (no games run, no downloads, no training)

**Fix applied:** `tactical_fleet_control.py` had a module-level bug where `CENTER` from `kaggle_environments` was a float instead of a tuple. Added isinstance guard.

---

## 2. Smoke Test Script — READY

**Script:** `scripts/25_smoke_test_new_resources.sh`

Tests each new agent vs `random` (5 games) and vs `structured_baseline` (5 games).

Run with:
```bash
bash scripts/25_smoke_test_new_resources.sh
```

Outputs:
- `runs/resource_integration_20260526_070352/smoke_new_resources.csv`
- `runs/resource_integration_20260526_070352/smoke_new_resources_summary.md`

---

## 3. Small League Config — READY

**Config:** `configs/resource_integration_league.yaml`

**Agents (8):** robust, heuristic, ow_proto, selector, lb1224, v25, tactical_fleet, structured_baseline

**Format:** 10 games per pair, 28 pairs, 280 games total. Estimated ~14 minutes.

Run with:
```bash
LEAGUE_CONFIG=configs/resource_integration_league.yaml SAVE_REPLAY=0 \
  /mnt/afs/conda_envs/cci_env/bin/python -m src.league.run_league
```

Outputs in `runs/resource_integration_20260526_070352/league/`:
- `match_results.csv`, `winrate_matrix.csv`, `elo_ratings.csv`
- `invalid_action_summary.csv`, `league_summary.md`

---

## 4. ML Validator Integration Notes — DONE

**File:** `docs/ml_validator_integration_notes.md`

Key findings:
- **24-dim feature vector:** source/target planet stats, game state, travel estimates, threat levels
- **Binary label:** Successful capture (yes/no) from self-play shot outcomes
- **3-MLP ensemble:** 24→64→32→1, each ~3.7k params, average probability, threshold 0.30
- **Kaggle-shippable:** Inference is ~60 lines NumPy, weights ~50KB as .npz, can be base64-embedded
- **Our path:** Rule-based v0 first → collect our agents' shot data → train single MLP → upgrade to ensemble if >3pp gain

---

## 5. Shot Validator v0 — DONE

**File:** `src/selector/shot_validator.py`

**Function:** `validate_candidate_action(obs, action, config) -> {"valid": bool, "score": float, "reasons": list}`

**7 checks:**
1. Source planet exists and belongs to current player
2. Ship count > 0 and <= available ships
3. Trajectory intersection with sun (ray-circle test)
4. Trajectory exits board boundary
5. Post-launch defense reserve (remaining >= production * 1.5)
6. Target found along launch angle + basic ROI computation
7. Source planet under enemy fleet threat

**Score normalization:** 0.0 (invalid) to 1.0 (perfect shot). Score < 0.1 → `valid = False`.

---

## 6. Selector v2 Agent — DONE

**File:** `agents/selector_v2_agent.py`

**Architecture:**
```
obs → [robust, heuristic, ow_proto, lb1224, v25, tactical_fleet]
   → each produces actions
   → safe_wrapper validates
   → shot_validator_v0 scores each action
   → phase-weighted selection (early/mid/late)
   → dedup by source planet
   → fallback: heuristic → robust → empty
```

**Improvements over selector_v1:**
| Aspect | v1 | v2 |
|--------|----|----|
| Experts | 3 (robust, heuristic, ow_proto) | 6 (+ lb1224, v25, tactical_fleet) |
| Action validation | Safe wrapper only | Safe wrapper + shot validator scoring |
| Phase awareness | Early→heuristic, late→robust | Weighted expert selection per phase |
| Fallback | Single try each | Four-layer chain with scoring degradation |
| Statistics | Basic call counts | Expert distribution + validator rejects + fallback |

**Phase weights:**
- **Early:** heuristic(1.5), v25(1.3), ow_proto(1.1)
- **Mid:** lb1224(1.3), robust(1.2), v25(1.1)
- **Late:** lb1224(1.5), robust(1.4), tactical_fleet(1.2)

---

## 7. Selector v2 League Config — READY

**Config:** `configs/selector_v2_league.yaml`

**Agents (8):** selector_v1, selector_v2, robust, heuristic, lb1224, v25, ow_proto, structured_baseline

**Format:** 20 games per pair, 28 pairs, 560 games total. Estimated ~28 minutes.

Run with:
```bash
LEAGUE_CONFIG=configs/selector_v2_league.yaml SAVE_REPLAY=0 \
  /mnt/afs/conda_envs/cci_env/bin/python -m src.league.run_league
```

Outputs in `runs/resource_integration_20260526_070352/selector_v2_eval/`:
- `match_results.csv`, `winrate_matrix.csv`, `elo_ratings.csv`
- `selector_choice_distribution.csv`, `validator_reject_summary.csv`
- `selector_v2_summary.md`

---

## 8. Questions Answered

### Which new agents packaged successfully?
All three: lb1224_agent, v25_agent, tactical_fleet_agent. All import, load, and run without errors in 1-game smoke test.

### Any packaging failures?
One fix needed: `tactical_fleet_control.py` had `CENTER` as float instead of tuple from `kaggle_environments`. Added isinstance guard.

### Is lb1224 worth promoting to main pool?
**Likely yes, pending league results.** It has the most comprehensive feature set (10 mission types, 4-player, full physics engine, 18+ scoring multipliers) of any community agent. Its complexity (~3300 lines) is a concern for Kaggle submission but not for local league use.

### Do v25 / tactical_fleet have independent value beyond lb1224?
**Yes.**
- **v25:** Smaller (633 lines), faster inference, better fleet target inference than v22. Good as a "budget expert" in the selector pool.
- **tactical_fleet:** Unique sun-collision avoidance (ray-circle test) and defense-first decision order not present in other agents. Adds diversity to the expert pool.

### Does shot_validator_v0 improve the selector?
**To be determined by league results.** The validator adds 7 physics/sanity checks per action that the safe wrapper doesn't catch (sun collision, board bounds, ROI, threat). Selector_v2's `validator_reject_count` stat will quantify how many bad actions are caught.

### Is selector_v2 better than selector_v1?
**To be determined by head-to-head league.** Hypothesized gains come from: (a) 3 more experts, (b) phase-weighted expert selection, (c) shot validation filtering. Counter-risk: more experts = more latency and potential regression-to-mean if bad experts dominate.

### Should any be added to Kaggle submission candidates?
**lb1224 — cautious yes if it performs in league.** Its code size (3300 lines) may exceed Kaggle limits. Consider extracting only the `plan_moves()` function + WorldModel, removing unused mission types.

### Should next 8-GPU task center on selector_v2 / validator?
**Yes, if selector_v2 > selector_v1 by >5pp in league.** The direction would be:
1. Train selector_v2's expert weights (phase weights optimized by grid search)
2. Collect shot data for ML validator training
3. 8-GPU: train 8 variants of selector_v2 with different expert weight profiles

---

## Files Created

```
agents/zoo/
├── lb1224_agent.py          (new — thin wrapper for lb1224)
├── v25_agent.py             (new — thin wrapper for v25)
└── tactical_fleet_agent.py  (new — thin wrapper for tactical_fleet)

agents/
└── selector_v2_agent.py     (new — 6-expert selector with validator)

src/selector/
└── shot_validator.py        (new — rule-based shot validator v0)

src/from_notebooks/resource_harvest/
└── tactical_fleet_control.py  (fixed CENTER bug)

configs/
├── resource_integration_league.yaml    (new — 8 agents, 10 games/pair)
└── selector_v2_league.yaml             (new — 8 agents, 20 games/pair)

scripts/
└── 25_smoke_test_new_resources.sh      (new — smoke test script)

docs/
├── resource_harvest_report.md                (Phase 13 output)
├── ml_validator_integration_notes.md         (new — analysis + feature design)
└── resource_integration_report.md            (this file)

src/league/
└── run_league.py                             (modified — added selector_v2_agent loading)
```

## Acceptance Commands

```bash
# Smoke test (fast)
bash scripts/25_smoke_test_new_resources.sh

# Small league (280 games, ~14 min)
LEAGUE_CONFIG=configs/resource_integration_league.yaml SAVE_REPLAY=0 \
  /mnt/afs/conda_envs/cci_env/bin/python -m src.league.run_league

# Selector v2 league (560 games, ~28 min)
LEAGUE_CONFIG=configs/selector_v2_league.yaml SAVE_REPLAY=0 \
  /mnt/afs/conda_envs/cci_env/bin/python -m src.league.run_league
```

---

*Report generated during Phase 14 execution. Leagues and smoke test pending user run.*
