# Resource Harvest Kernels 1 & 2: Analysis

---

## Kernel 1: mohit98765/orbit-wars-v25-improved-inference

**File:** `/mnt/afs/orbit_wars/notebooks/resource_harvest/01_orbit_wars_v25_improved_inference/orbit-wars-v25-improved-inference.py`
**Copied to:** `/mnt/afs/orbit_wars/src/from_notebooks/resource_harvest/orbit_wars_v25_inference.py`

### 5-Line Summary

v25 is an incremental improvement over v22 that refines enemy fleet target inference by using `from_planet_id` (fleet[5]) to compute the expected launch angle from the origin planet rather than from the fleet's current in-flight position, yielding more accurate target classification for non-orbiting source planets. It preserves all v22 capabilities: N-way coordinated multi-planet attacks, production-ratio-aware aggression/defense modes, tight neutral racing via binary-search ship allocation, doomed-planet evacuation, and late-game surplus routing to the frontline. The agent uses ROI-based scoring for both neutral and enemy targeting with travel-time compensation, in-flight fleet tracking to prevent double-sending, and phase-aware defense reserves. The single `agent(obs)` function handles dict and object observations uniformly, returning a list of `[source_planet_id, angle, num_ships]` commands. Standalone script with no external dependencies beyond Python `math`.

### Scoring

| # | Criterion | Score | Evidence |
|---|-----------|-------|----------|
| 1 | **Contains directly wrappable agent?** | **YES** | Exports a single `agent(obs)` function (line 232) that accepts dict or object observations and returns a list of `[planet_id, angle, ships]` moves -- no wrapping needed. |
| 2 | **Contains new strategy module?** | **NO** | All strategies are inlined in `agent()` (neutral flood, enemy attack, surplus flow) rather than factored into reusable strategy classes; no strategy module pattern. |
| 3 | **Has fleet inference?** | **YES** | `_infer_fleet_target()` (line 152) uses angle similarity between fleet heading and target intercept, with an improved origin-based branch that uses `from_planet` when available for non-orbiting sources. |
| 4 | **Has shot validator / ML validator?** | **NO** | No ML model, shot validation, or learned component anywhere in the file -- purely geometric/heuristic decision-making. |
| 5 | **Has better target scoring?** | **YES** | Uses ROI scoring (`_roi_neutral` / `_roi_enemy`, lines 122-136) that factors production gain, travel time, and turns remaining; enemy ROI doubles weight to account for production denial. |
| 6 | **Has multi-source attack / swarm?** | **YES** | Step 7 (line 485) collects all non-doomed planets as contributors for each enemy target, sorts by travel time, then finds the smallest winning N-way group and distributes ships proportionally across planets for simultaneous arrival. |
| 7 | **Has defense / evacuation?** | **YES** | Step 4 (line 360) marks planets as doomed if incoming > 2.5x garrison; Step 5 allocates phase-aware reserves (2 early, production*2 late, 1.3x threat when actively attacked). |
| 8 | **Has 4-player special logic?** | **PARTIAL** | Accepts any `player` index from observation and groups enemies as all planets not owned by `player` or `-1` (neutral), but no special multi-player diplomacy, targeting priority, or threat balancing across multiple opponents. |
| 9 | **Suitable for selector_v2 integration?** | **YES** | Clean `agent(obs)` signature with no side effects; could be added as a selector choice alongside other agents; v25's better inference gives it an edge over v22 for the same strategy base. |
| 10 | **Suitable as imitation teacher?** | **YES** | Produces full action lists each turn from pure heuristic logic; could generate training trajectories for behavioral cloning, though the inlined nature means actions are not decomposed into "which strategy fired" labels. |

---

## Kernel 2: mohit98765/orbit-wars-v22-domination

**File:** `/mnt/afs/orbit_wars/notebooks/resource_harvest/02_orbit_wars_v22_domination/orbit-wars-v22-domination.py`
**Copied to:** `/mnt/afs/orbit_wars/src/from_notebooks/resource_harvest/orbit_wars_v22_domination.py`

### 5-Line Summary

v22 "Domination" introduces N-way coordinated attacks that pool ships from all available planets and time them to arrive simultaneously, replacing the earlier 2-planet coordination limit and enabling capture of heavily fortified enemy worlds. It adds production-ratio awareness that switches between aggressive attack mode (when ahead) and defensive core-protection mode (when behind), along with doomed-planet evacuation that redirects ships from unwinnable battles. Tight neutral racing uses binary search to find the minimum ship count that outruns an enemy fleet to a neutral target, and late-game surplus flow routes idle ships from rear planets toward the frontline via BFS-style nearest-neighbor routing. The agent is entirely heuristic and geometric -- it computes intercept points for orbiting planets, estimates arrival times with nonlinear speed scaling, and scores targets by ROI over a 500-turn horizon. Like v25, it exposes a single `agent(obs)` function that handles both dict and object observation formats.

### Scoring

| # | Criterion | Score | Evidence |
|---|-----------|-------|----------|
| 1 | **Contains directly wrappable agent?** | **YES** | Exports a single `agent(obs)` function (line 193) with the same dict/object dual-mode dispatch as v25; returns standard `[planet_id, angle, ships]` list. |
| 2 | **Contains new strategy module?** | **NO** | All logic (neutral racing, coordinated attack, defense, surplus) lives inline in `agent()`; no strategy class hierarchy or module abstraction exists. |
| 3 | **Has fleet inference?** | **PARTIAL** | `_infer_fleet_target()` (line 147) checks planet position and orbiting intercept point via angle cosine similarity, but does NOT use `from_planet_id` (fleet[5]) -- this is the key gap that v25 fixes. |
| 4 | **Has shot validator / ML validator?** | **NO** | Zero ML components; all decisions are deterministic geometric/heuristic computations with hardcoded thresholds. |
| 5 | **Has better target scoring?** | **YES** | Same ROI engine as v25 (`_roi_neutral` / `_roi_enemy`, lines 117-131) with production-weighting, travel compensation, and double-weight for enemy targets to model production denial. |
| 6 | **Has multi-source attack / swarm?** | **YES** | Step 7 (line 445) collects ALL non-doomed planets as contributors, sorts by travel time, and finds the smallest winning group; proportional ship distribution across contributing planets. |
| 7 | **Has defense / evacuation?** | **YES** | Same doomed-planet logic (2.5x threshold) and phase-aware reserves as v25, though without v25's from_planet improvement in threat classification. |
| 8 | **Has 4-player special logic?** | **PARTIAL** | Groups all non-self, non-neutral owners as enemies, but applies the same targeting logic to all; no prioritization between multiple enemy players, no alliance awareness, no threat-tiering by player strength. |
| 9 | **Suitable for selector_v2 integration?** | **YES** | Clean `agent(obs)` interface compatible with the selector pattern; slightly weaker inference than v25 makes it a reasonable lower-tier selector choice for cost/risk trade-offs. |
| 10 | **Suitable as imitation teacher?** | **YES** | Generates full deterministic action sequences each turn; suitable for BC teacher data, though missing the from_planet inference refinement means v25 would produce slightly higher-quality demonstrations. |

---

## Key Differences Between v22 and v25

| Aspect | v22 | v25 |
|--------|-----|-----|
| Fleet inference | Uses fleet current position + orbiting intercept check only | Also uses `from_planet_id` (fleet[5]) for origin-based angle computation when source planet is non-orbiting |
| `_infer_fleet_target` signature | `(fleet_x, fleet_y, fleet_angle, planets, angular_velocity, fleet_ships)` | Adds optional `from_planet` parameter; includes origin-based branch with higher cosine threshold (0.93 vs 0.85) |
| Threat classification threshold | Uses 0.4 cosine for threat-to-own-planets (inline loop in agent) | Delegates to `_infer_fleet_target` with from_planet, yielding more accurate threat attribution |
| Overall | Base for v25 improvements | Incremental improvement focused on inference accuracy |

## Recommendation

Both kernels are strong candidates for agent selection and imitation learning. v25 is strictly superior to v22 on fleet inference accuracy and should be preferred for selector_v2 and BC teacher roles. v22 remains useful as a baseline for ablation studies and as a lower-cost selector option when inference budget is constrained. Neither contains ML components or separable strategy modules -- any RL integration would treat the entire `agent()` call as the demonstration policy.
