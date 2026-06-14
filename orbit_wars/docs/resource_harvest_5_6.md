# Resource Harvest: Kernel 5 & Kernel 6 Analysis

---

## Kernel 5: `konbu17/train-submit-v4-ml-validator-topk2-tutorial`

**File:** `notebooks/resource_harvest/05_train_submit_v4_ml_validator/train-submit-v4-ml-validator-topk2-tutorial.ipynb`

### 5-Line Summary

1. Trains a 3-model ensemble of small MLP shot validators (24-dim features, 3.5k params each) on self-play data collected from v4 rule-based agent versus 5 inline opponents plus v4-vs-v4 games.
2. The MLP validator acts as a binary classifier predicting whether a proposed attack will capture its target, filtering out low-probability moves before they reach the topk1 throttle.
3. Uses a 3-layer hybrid: v4 rule base proposes ~6.7 moves/turn, ensemble MLP drops moves with probability < 0.30, then topk1 keeps only the single largest-fleet move.
4. Exports ensemble weights to NumPy `.npz` so inference runs without PyTorch inside the Kaggle submission environment (pure matmul + ReLU + sigmoid).
5. Targets LB ~970-1000; local eval shows ensemble (+topk1) gains +5 pp overall and +31 pp on the obn_v4 opponent cluster versus a single MLP validator.

### Criteria Scores

| # | Criterion | Score | Evidence |
|---|---|---|---|
| 1 | **Contains directly wrappable agent?** | PARTIAL | The notebook assembles a `main.py` submission by splicing v4 source (external dependency) with the hybrid wrapper, but the v4 base is not included inline; the wrapper plus validator can be extracted. |
| 2 | **Contains new strategy module?** | YES | Introduces the ensemble-shot-validator + topk1 hybrid strategy, a novel 3-layer filtering approach not present in prior kernels. |
| 3 | **Has fleet inference?** | NO | No fleet movement prediction or enemy-fleet intent modeling; it only evaluates v4's own proposed attacks. |
| 4 | **Has shot validator / ML validator?** | YES | Core contribution: a 3-model ensemble MLP (24->64->32->1) binary classifier trained on self-play shot outcomes with game-level validation split. |
| 5 | **Has better target scoring?** | PARTIAL | The target scoring is inherited from v4's rule-base; the validator is a meta-classifier on top, not a replacement scoring function. |
| 6 | **Has multi-source attack / swarm?** | NO | No swarm coordination or multi-source synchronization; topk1 actually *reduces* to single-move-per-turn. |
| 7 | **Has defense / evacuation?** | NO | No defense logic, reinforcement, or evacuation; depends entirely on what v4's rule base produces. |
| 8 | **Has 4-player special logic?** | NO | Trained and evaluated exclusively in 2-player mode using the `kaggle_environments` make() API. |
| 9 | **Suitable for selector_v2 integration?** | YES | The 24-dim feature encoder and trained ensemble weights can be called as a standalone scoring module from a selector; numpy-only inference is ideal for fast integration. |
| 10 | **Suitable as imitation teacher?** | NO | The ensemble validator does not produce actions; the v4 base is complex rule code, and the notebook only collects shot-level labels, not full action distributions. |

---

## Kernel 6: `avikdas567/orbit-wars-tactical-fleet-control-and-expansion`

**File:** `notebooks/resource_harvest/06_tactical_fleet_control/orbit-wars-tactical-fleet-control-and-expansion.ipynb`

### 5-Line Summary

1. Self-contained rule-based agent with orbit-aware targeting: predicts planet positions by rotating them around the sun given angular velocity, enabling intercept calculations for moving celestial bodies.
2. Implements a two-phase decision loop: (a) defense/reinforcement phase sends ships to threatened planets under enemy pressure, then (b) offensive phase selects high-value targets using a production-weighted scoring formula with distance and travel-time penalties.
3. Sun-collision avoidance: checks every launch trajectory against the sun's exclusion zone and rejects any flight path that would intersect the sun's radius.
4. Uses a reserve system: each owned planet retains a base garrison (scaling with production and incoming enemy fleet pressure), preventing over-extension.
5. Includes a matplotlib visualization cell for debugging board states and a smoke-test cell that runs a single game vs `random` opponent.

### Criteria Scores

| # | Criterion | Score | Evidence |
|---|---|---|---|
| 1 | **Contains directly wrappable agent?** | YES | Exports a clean `agent(obs)` function with no external dependencies beyond `math` and `collections`; can be imported directly as a callable. |
| 2 | **Contains new strategy module?** | YES | Orbit-prediction intercept, two-phase defense-then-offense loop, and sun-collision ray-check constitute a novel strategy not found in other examined kernels. |
| 3 | **Has fleet inference?** | PARTIAL | `_enemy_pressure_on()` does ray-circle intersection to estimate incoming enemy fleet eta and pressure magnitude, but does not predict future fleet positions or classify intent. |
| 4 | **Has shot validator / ML validator?** | NO | Pure rule-based agent; no learned component, no shot-level binary classifier. |
| 5 | **Has better target scoring?** | YES | `_target_score()` uses a production × remaining-time future-value model combined with ownership bonuses, solar-distance penalty, and comet-specific adjustments -- more sophisticated than simple distance-priority. |
| 6 | **Has multi-source attack / swarm?** | PARTIAL | Offensive phase sorts sources by available ships and iterates, claiming targets so multiple sources do not target the same planet, but does not coordinate simultaneous arrival or synchronized multi-prong attacks. |
| 7 | **Has defense / evacuation?** | YES | Dedicated defense phase sorts threatened planets by need and dispatches reinforcements from nearest donors with available ships; `_reserve_for()` and `_enemy_pressure_on()` implement defensive garrisons. |
| 8 | **Has 4-player special logic?** | NO | Agent logic checks only `owner == me` vs `owner != me` binary; no multi-player alliance, neutral-player, or free-for-all considerations. |
| 9 | **Suitable for selector_v2 integration?** | YES | Self-contained callable `agent()` with well-separated helper functions (`_target_score`, `_attack_requirement`, `_reserve_for`) can each be called individually from a selector. |
| 10 | **Suitable as imitation teacher?** | PARTIAL | The agent is clean and deterministic, suitable for generating demonstration trajectories, but does not expose action probabilities or Q-values needed for BC weighting. |

---

## Comparison Summary

| Criterion | Kernel 5 | Kernel 6 |
|---|---|---|
| Directly wrappable agent | PARTIAL | **YES** |
| New strategy module | **YES** | **YES** |
| Fleet inference | NO | PARTIAL |
| Shot validator / ML validator | **YES** | NO |
| Better target scoring | PARTIAL | **YES** |
| Multi-source attack / swarm | NO | PARTIAL |
| Defense / evacuation | NO | **YES** |
| 4-player special logic | NO | NO |
| selector_v2 integration | **YES** | **YES** |
| Imitation teacher | NO | PARTIAL |

### Key Takeaways

- **Kernel 5** is the strongest candidate for **selector_v2** integration: its 24-dim feature extractor and pretrained ensemble weights provide a drop-in shot-quality scoring module that runs in pure NumPy with no framework dependencies.
- **Kernel 6** is the strongest candidate for **defense/reinforcement logic** and **orbit-aware targeting**: its two-phase loop, pressure estimation, and sun-collision avoidance fill gaps the other kernels do not address.
- Neither kernel handles **4-player logic** -- this remains an open gap.
- Kernel 6's deterministic `agent()` is a better **imitation teacher** candidate than Kernel 5's hybrid, though neither provides probabilistic action outputs.
