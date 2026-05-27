# RL Tutorial Extraction Report

Source: `notebooks/orbit-wars-reinforcement-learning-tutorial.ipynb` (kashiwaba)
Converted: `src/from_notebooks/orbit-wars-reinforcement-learning-tutorial.py` (1982 lines)

## 1. State Representation

The tutorial uses **scalar features**, not images. Observation is encoded into 3 groups:

### self_features (11 dims)
| Index | Feature | Normalization |
|-------|---------|---------------|
| 0 | bias | 1.0 |
| 1 | src.x | / board_size |
| 2 | src.y | / board_size |
| 3 | src.radius | / 5.0 |
| 4 | src.ships (clamped) | / max_ships |
| 5 | src.production | / max_production |
| 6 | is_rotating_planet | 0/1 |
| 7 | num_my_planets | / max_planets |
| 8 | num_enemy_planets | / max_planets |
| 9 | total_my_ships | / (max_planets * max_ships) |
| 10 | total_enemy_ships | / (max_planets * max_ships) |

### candidate_features (14 dims)
| Index | Feature |
|-------|---------|
| 0 | bias (1.0) |
| 1 | is_neutral |
| 2 | is_friendly |
| 3 | is_enemy |
| 4 | tgt.x / board_size |
| 5 | tgt.y / board_size |
| 6 | dx / board_size |
| 7 | dy / board_size |
| 8 | distance / board_size |
| 9 | tgt.ships / max_ships |
| 10 | tgt.production / max_production |
| 11 | is_rotating |
| 12 | crosses_sun |
| 13 | src.ships / max_ships |

### global_features (8 dims)
| Index | Feature |
|-------|---------|
| 0 | step / episode_steps |
| 1 | num_my_planets / max_planets |
| 2 | num_enemy_planets / max_planets |
| 3 | num_neutral_planets / max_planets |
| 4 | total_my_planet_ships / (max_planets * max_ships) |
| 5 | total_enemy_planet_ships / (max_planets * max_ships) |
| 6 | total_my_fleet_ships / (max_planets * max_ships) |
| 7 | total_enemy_fleet_ships / (max_planets * max_ships) |

## 2. Action Space

- **Per-planet decision**: one policy call per owned planet per turn
- **Discrete target selection**: `target_index ∈ {0, 1, ..., candidate_count-1}`
  - 0 = no-op (do nothing)
  - 1..K = target candidate planet
- **Ship count is NOT learned**: fixed rule `max(target.ships + 1, 20)`
- **Candidate selection**: up to candidate_count=8 targets per source planet, filled with:
  - enemy_quota (candidate_count//3) nearest enemies
  - neutral_quota (candidate_count//3) nearest neutrals
  - remaining: nearest friendlies (for reinforce)
  - fallback: nearest remaining planets
- **Invalid candidates masked**: sun-crossing shots, not enough ships on source

### How action → moves conversion works:
```
for each owned planet:
    target_index = policy_output[planet]
    if target_index == 0: skip (no-op)
    ship_count = max(target.ships + 1, 20)  # fixed rule
    angle = atan2(target.y - src.y, target.x - src.x)  # direct line
    emit [src.id, angle, ship_count]
```

## 3. Reward Design

- **Step reward**: 0.0 (sparse)
- **Terminal reward**: from Kaggle env — 1 (win), -1 (loss), 0 (draw)
- Episode return = discounted terminal reward only
- This is a **sparse reward** design — PPO needs many episodes to learn

## 4. PPO Training Entry Point

`src/train.py` → `main()`:
1. Load config from YAML
2. Seed everything
3. Resolve device (cpu/cuda)
4. Build opponent (random or self-play)
5. Create N parallel OrbitWarsEnv wrappers
6. Initialize PlanetPolicy MLP
7. Collect rollout (rollout_steps steps across all envs)
8. Compute returns/advantages (no GAE, simple discounted return)
9. PPO update (4 epochs, minibatch)
10. Log + checkpoint periodically
11. Repeat until total_updates

## 5. Reusable Code (✅)

| Module | Content | Reusability |
|--------|---------|-------------|
| `config.py` | TrainConfig, EnvConfig, PPOConfig dataclasses + YAML loader | High — clean, no notebook deps |
| `game_types.py` | PlanetState, FleetState, GameState, parse_observation() | High — pure data parsing |
| `features.py` | encode_turn(), build_candidates(), build_*_features(), shot_crosses_sun() | High — core encoding logic |
| `policy.py` | PlanetPolicy MLP | High — clean PyTorch |
| `ppo.py` | sample_actions(), ppo_update() | High — clean PPO implementation |

## 6. Issues Requiring Modification (⚠️)

| Issue | Severity | Fix |
|-------|----------|-----|
| `%%writefile` notebook magic in source | Blocking | Code already extracted in `.py`; ignore magic lines |
| Internal relative imports (`from .config import`) | Blocking | Convert to absolute imports (`from rl.config import`) or package init |
| `default_train_config_path()` uses `__file__` relative path | Blocking | Use absolute path `/mnt/afs/orbit_wars/src/rl/configs/default.yaml` |
| `sys.modules` hacking in `register_checkpoint_module_aliases()` | Medium | Replace with explicit import mapping |
| `opponents.py` — SelfPlayOpponent depends on features/policy | Medium | Keep but make self-play optional |
| `env.py` — OrbitWarsEnv depends on features/opponents | Medium | Keep as training env wrapper |
| Config path hardcoded for Kaggle (`/kaggle/working/artifacts`) | Medium | Change to `/mnt/afs/orbit_wars/checkpoints` |
| No GPU available → CPU is slow but works | Low | Acceptable for smoke test |

## 7. Risk Points for Minimal Training Loop

1. **Sparse reward + short training**: With `total_updates=50-100` (smoke test scale), the agent may learn nothing because reward only comes at episode end (>= 100 steps). **Mitigation**: accept that smoke test verifies infrastructure, not agent quality.

2. **Random opponent is weak**: Learning against random may not produce meaningful policy. **Mitigation**: for smoke test this is fine; later switch to self-play or structured baseline.

3. **No PyTorch installed**: If pip install torch fails on this machine, need fallback. **Mitigation**: verify PyTorch availability early.

4. **Memory on CPU**: 2-4 parallel envs × 500 steps × 48 planets → manageable on CPU for smoke test scale.

5. **Checkpoint module aliasing**: Original tutorial uses `sys.modules` hacks to bridge package names. **Mitigation**: our extraction uses a flat module structure under `src/rl/` with `__init__.py`, eliminating this hack.

6. **Deterministic vs stochastic**: Training uses stochastic sampling; eval uses deterministic (argmax). Must ensure both modes work.

## 8. Architecture Decision: Flat vs Package

**Decision: Flat module under `src/rl/` with explicit `__init__.py`**

Rationale:
- Original uses `src.config`, `src.features`, etc. as relative imports
- Our extraction eliminates `%%writefile` and internal package deps
- All modules live in `src/rl/` as flat `.py` files
- Imports use `from rl.config import ...` (after adding `src/` to path)
- This avoids the `sys.modules` patching nightmare in checkpoint loading
