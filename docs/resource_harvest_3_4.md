# Resource Harvest: Notebook Analysis 3 & 4

---

## Kernel 3: scenerysunfireink/orbit-wars-lb-1224-fork

**File:** `/mnt/afs/orbit_wars/notebooks/resource_harvest/03_orbit_wars_lb_1224_fork/orbit-wars-lb-1224-fork.ipynb`

**Extracted:** `/mnt/afs/orbit_wars/src/from_notebooks/resource_harvest/03_orbit_wars_lb_1224_fork.py`

### 5-Line Summary

Single-file Kaggle agent (113K chars, 1 code cell) built on a mission-based planning architecture. Contains a full physics engine for orbital mechanics, fleet pathfinding, sun collision avoidance, comet trajectory prediction, and speed modeling. The WorldModel class simulates planet timelines (ship counts, ownership changes, fall turns) and provides query methods for shot planning, reactive times, and ownership requirements. The strategy layer builds missions across multiple phases: reinforce, rescue, recapture, elimination, gang-up, snipe, swarm (2-source and 3-source), single capture, crash exploit, followup, doomed evacuation, rear forwarding, and total war endgame. All missions are scored and executed greedily by score with precise ship counts and arrival timing constraints. Exposes a standard `agent(obs, config)` entry point and `build_world(obs)` helper for Kaggle environment integration.

---

## Kernel 4: romantamrazov/orbit-star-wars-lb-max-1224

**File:** `/mnt/afs/orbit_wars/notebooks/resource_harvest/04_orbit_star_wars_lb_max_1224/orbit-star-wars-lb-max-1224.ipynb`

**Extracted:** `/mnt/afs/orbit_wars/src/from_notebooks/resource_harvest/04_orbit_star_wars_lb_max_1224.py`

### 5-Line Summary

**Identical code to Kernel 3.** The notebook is byte-for-byte identical in source code content (same 113,389 chars). The metadata differs (different author, kernel title, kernel slug in kernel-metadata.json), but the code cell is a direct copy. All descriptions, function signatures, configuration constants, and the agent entry point match exactly.

---

## Scoring Matrix (Both Kernels Identical)

| # | Criterion | Score | Evidence |
|---|-----------|-------|----------|
| 1 | **Contains directly wrappable agent?** | **YES** | Exposes `def agent(obs, config)` returning list of moves, plus `def build_world(obs)` helper that parses Kaggle observation dict into a `WorldModel`. |
| 2 | **Contains new strategy module?** | **YES** | Full `plan_moves()` function with mission-based architecture: builds 10+ mission types (snipe, swarm, rescue, recapture, reinforce, elimination, gang-up, crash exploit, single capture, followup) and executes them greedily by score. |
| 3 | **Has fleet inference?** | **YES** | `fleet_target_planet()` computes which planet a fleet will hit; `build_arrival_ledger()` aggregates incoming fleets per planet; `resolve_arrival_event()` simulates combat between multiple attackers. |
| 4 | **Has shot validator / ML validator?** | **YES** | `settle_plan()` is a full shot validator: it uses `plan_shot()` for trajectory, `min_ships_to_own_by()` for ownership need, and iteratively refines ship count via probe candidates until need is met with safety margin. No ML component, but a complete geometric/simulative validator. |
| 5 | **Has better target scoring?** | **YES** | `target_value()` computes production * remaining_turns, then applies 18+ multipliers (static/rotating/hostile/neutral/safe/contested/comet/snipe/swarm/reinforce/crash/exploit/exposed/late-ships/elimination/weakest-enemy/finishing/behind/dominating). `apply_score_modifiers()` applies further mission-specific and situational modifiers. |
| 6 | **Has multi-source attack / swarm?** | **YES** | `build_swarm_missions` (inline in `plan_moves`) collects per-source ShotOptions, then pairs and triples them via `MIN_ETA > pair_tol` checks. Both 2-source (`multi_source_top_k = 5`, `pair_tol = 2`) and 3-source swarms (`three_source_min_target_ships = 20`) with penalties (`multi_source_plan_penalty = 0.97`, `three_source_plan_penalty = 0.93`). |
| 7 | **Has defense / evacuation?** | **YES** | Three defense mechanisms: (a) `build_rescue_missions()` sends ships to friendly planets before the predicted fall turn, (b) `build_reinforce_missions()` proactively bolsters garrisons with `reinforcement_needed_to_hold_until()`, (c) Doomed Planet Evacuation evacuates ships from planets that cannot be held, sending them to attack nearest target or retreating to safest ally. |
| 8 | **Has 4-player special logic?** | **YES** | Extensive 4P support: `FOUR_PLAYER_*` constants controlling send ratios, turn limits, reaction gaps, and target margins; `weakest_enemy` tracking and elimination missions with `ELIMINATION_BONUS`; `build_gang_up_missions()` exploits inter-enemy battles; `build_crash_exploit_missions()` pounces on enemy-vs-enemy crash sites. |
| 9 | **Suitable for selector_v2 integration?** | **YES** | `plan_moves(world, deadline)` can be directly called by a selector with a `WorldModel` instance. It accepts a deadline for time budgeting. The function returns `finalize_moves()` (list of `[src_id, angle, ships]` tuples). A selector would need to call `build_world(obs)` first, then call `plan_moves()`. |
| 10 | **Suitable as imitation teacher?** | **PARTIAL** | The agent uses handcrafted heuristics (value multipliers, margin calculations, score thresholds) rather than learned policies. It CAN generate training data (state -> action pairs) for imitation learning, but the policy is complex and may contain noisy decisions from many nested conditions and cached probe results. Would require careful state logging and possibly filtering low-confidence moves. |
