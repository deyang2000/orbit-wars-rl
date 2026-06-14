# Orbit Wars — Agent Zoo Registry

## successfully wrapped agents

| # | agent name | file path | source | agent signature | can import | issues |
|---|-----------|-----------|--------|-----------------|------------|--------|
| 1 | ow_proto | agents/zoo/ow_proto_agent.py | djenkivanov OW-Proto | `agent(obs)` | yes | global mutable state (fleet_trajectories, reinforcement_trajectories, moving_planets); may launch from ex-own planets after capture; safe_wrapper will clip |
| 2 | robust | agents/zoo/robust_agent.py | yusufmurtaza01 Robust Agent v8 | `agent(obs)` | yes | large codebase (1689 lines); complex physics model with intercept solvers; no known invalid move issues |
| 3 | domination | agents/zoo/domination_agent.py | amanatar Domination Agent | `agent(observation, configuration)` | yes | simpler heuristic (~325 lines); uses custom Planet/Fleet classes; safe_wrapper compatible |
| 4 | heuristic | agents/zoo/heuristic_agent.py | zacharymaronek Heuristic Agent 1000 | `agent(obs, config)` | yes | similar to structured_baseline with extra heuristics; safe_wrapper compatible |
| 5 | omega | agents/zoo/omega_agent.py | beraterolelk OMEGA v6 ULTRA | `agent(obs, config)` | yes | 20 mission types; large codebase; complex priority system; safe_wrapper compatible |
| 6 | structured_public | agents/zoo/structured_public_agent.py | pilkwang Structured Baseline | `agent(obs, config)` | yes | similar to our structured_baseline but from public notebook; safe_wrapper compatible |

## disabled agents

| # | agent name | file path | reason |
|---|-----------|-----------|--------|
| 1 | agent_iteration | agents/zoo/agent_iteration.py | Source notebook is a TESTING HARNESS (round-robin evaluator), not an agent. References external files (main_v38.py, main_v37.py) not included in the notebook. Raises NotImplementedError. The heuristic_agent.py from the same author is the closest available agent. |

## non-zoo agents (baselines)

| # | agent name | location | signature | status |
|---|-----------|----------|-----------|--------|
| 1 | random_agent | agents/random_agent.py | `agent(obs, config)` | always available |
| 2 | structured_baseline | agents/structured_baseline_agent.py | `agent(obs, config)` | always available |
| 3 | ppo_agent | agents/ppo_agent.py | `agent(obs, config)` | needs checkpoint: checkpoints/orbit_wars_ppo/ckpt_last.pt |
| 4 | bc_agent | agents/bc_agent.py | `agent(obs, config)` | needs checkpoint: checkpoints/bc/bc_best.pt |

## known issues

### ow_proto: global mutable state
- uses module-level lists (fleet_trajectories, reinforcement_trajectories, moving_planets)
- `fill_moving_planets()` called once on step 2, populates `moving_planets` globally
- running multiple episodes in the same process will accumulate stale state
- **fix**: safe_wrapper resets globals between episodes via `ow_proto_agent.fleet_trajectories = []` etc.

### ow_proto: invalid moves from ex-owned planets
- agent tracks `exhausted_planets_id` per turn but NOT which planets changed ownership
- if a planet is captured by enemy between turns, agent may still issue launch orders from it
- **fix**: safe_wrapper validates source planet ownership before emitting move

### agent signature variance
- `agent(obs)` — ow_proto, robust
- `agent(obs, config)` — heuristic, omega, structured_public, random, structured_baseline, ppo, bc
- `agent(observation, configuration)` — domination
- The safe_wrapper normalizes these by inspecting `inspect.signature()`.

