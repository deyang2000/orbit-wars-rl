# Orbit Wars Kernel Analysis -- Kernel 7 & Kernel 8

---

## Kernel 7: Expert Imitation for RL

**Notebook**: `fedorbaart/data-generation-expert-imitation-for-rl`
**File**: `notebooks/resource_harvest/07_expert_imitation_for_rl/data-generation-expert-imitation-for-rl.ipynb`
**Extracted script**: `src/from_notebooks/resource_harvest/data_generation_expert_imitation.py`

### Summary

1. Generates an imitation-learning dataset by running self-play matches of a heuristic expert agent (loaded from an external `submission.py`).
2. Contains `resolve_target()` -- a high-fidelity trajectory resolver that simulates physics over 250 steps to map a continuous launch angle back to a discrete target planet ID.
3. Balances the dataset by keeping 100% of active turns but only 5% of passive turns, preventing the neural net from learning a bias toward inaction.
4. Stores results in a compressed Parquet file (`imitation_data.parquet`) with JSON blobs for raw observations and resolved actions.
5. Supports both 2-player and 4-player match configurations, though no special 4-player logic is encoded.

### Criteria Scores

| # | Criterion | Score | Evidence |
|---|-----------|-------|----------|
| 1 | Contains directly wrappable agent? | **NO** | The notebook loads an agent from an external `submission.py` file via `importlib` -- no agent function is defined within the notebook itself. |
| 2 | Contains new strategy module? | **NO** | This is a pure data-generation pipeline; there is no strategy, decision-making, or fleet-routing logic. |
| 3 | Has fleet inference? | **YES** | `resolve_target()` performs a full physics-based trajectory simulation to infer which planet a launched fleet will strike. |
| 4 | Has shot validator / ML validator? | **PARTIAL** | `resolve_target` acts as a physics-based validator that checks where a shot lands, but it is deterministic geometry, not a learned ML model. |
| 5 | Has better target scoring? | **NO** | No target scoring or planet-value heuristics are present. |
| 6 | Has multi-source attack / swarm? | **NO** | No swarm or coordinated multi-source attack logic. |
| 7 | Has defense / evacuation? | **NO** | No defense or evacuation logic. |
| 8 | Has 4-player special logic? | **PARTIAL** | The `run_gen` config includes `(4, 50)` for 4-player matches, but the data collection loop treats all configs identically -- no specialised 4-player diplomatic or targeting logic. |
| 9 | Suitable for selector_v2 integration? | **PARTIAL** | `resolve_target()` could be reused by `selector_v2` as a stand-alone utility for verifying shot destinations, but the notebook contributes no agent structure itself. |
| 10 | Suitable as imitation teacher? | **YES** | This is the notebook's entire purpose: it produces observation-action pairs ready for behavioral cloning / RL training. |

---

## Kernel 8: Tactical Visualizer

**Notebook**: `fedorbaart/utility-tactical-visualizer-for-orbit-wars`
**File**: `notebooks/resource_harvest/08_tactical_visualizer/utility-tactical-visualizer-for-orbit-wars.ipynb`
**Extracted script**: `src/from_notebooks/resource_harvest/tactical_visualizer.py`

### Summary

1. Imports a custom `render()` function from an external Kaggle Dataset (`orbit-wars-visualizer`) to produce improved episode visualisations.
2. Runs a 2-player random-vs-random game via `kaggle_environments` and renders the result with enhanced aesthetics, APM sparklines, and combat-impact effects.
3. Can render both live `env` objects and pre-recorded JSON replay files.
4. Contains no agent logic, strategy, or decision-making code of any kind.
5. Serves purely as a demonstration / debugging tool for visualising agent behaviour.

### Criteria Scores

| # | Criterion | Score | Evidence |
|---|-----------|-------|----------|
| 1 | Contains directly wrappable agent? | **NO** | The notebook uses `"random"` agents with zero custom logic. |
| 2 | Contains new strategy module? | **NO** | No strategy code is present anywhere in the notebook. |
| 3 | Has fleet inference? | **NO** | No trajectory or intent-inference logic. |
| 4 | Has shot validator / ML validator? | **NO** | No validation logic. |
| 5 | Has better target scoring? | **NO** | No scoring logic. |
| 6 | Has multi-source attack / swarm? | **NO** | No attack orchestration. |
| 7 | Has defense / evacuation? | **NO** | No defense logic. |
| 8 | Has 4-player special logic? | **NO** | Only 2-player random matches are shown. |
| 9 | Suitable for selector_v2 integration? | **NO** | Pure visualisation; contributes no decision-making or agent infrastructure. |
| 10 | Suitable as imitation teacher? | **NO** | Produces no training data and demonstrates no expert behaviour. |

---

## Key Takeaway

**Kernel 7** is the only useful one: its `resolve_target()` physics resolver and `run_gen()` data-harvesting pipeline are directly reusable for imitation-learning experiments. The `resolve_target` function could be extracted into a shared utility for verifying shots in `selector_v2`. The 5% passive-step downsampling heuristic is a notable design choice worth preserving.

**Kernel 8** adds zero agent value -- it is a one-cell visualisation wrapper around an external dataset. No code from it is useful for agent development.
