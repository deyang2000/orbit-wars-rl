# Orbit Wars — Agent Zoo & League Evaluation Report

**Date**: 2026-05-25
**Project**: `/mnt/afs/orbit_wars`

---

## 1. Agent Zoo Registry (6 agents loaded)

### ow_proto_agent
- **Source**: `djenkivanov/orbit-wars-agent-ow-proto-passed-1-000` (201 votes)
- **File**: `agents/zoo/ow_proto_agent.py` (826 lines)
- **Signature**: `def agent(obs)`
- **Invalid moves in raw mode**: YES (37–100 per game vs random, ~144/game in league)
- **Root cause**: Launches ships from planets it no longer owns, or overspends available ships. Safe wrapper catches all cases.
- **Smoke test**: 3-0 vs random (all modes)
- **Small league ELO**: 1276 (rank 3/6)

### structured_public_agent
- **Source**: `pilkwang/orbit-wars-structured-baseline` (227 votes)
- **File**: `agents/zoo/structured_public_agent.py` (3174 lines)
- **Signature**: `def agent(obs, config=None)`
- **Invalid moves**: None
- **Smoke test**: 3-0 vs random
- **Small league**: Not included (will appear in full league)

### robust_agent
- **Source**: `yusufmurtaza01/orbit-wars-robust-agent` (25 votes)
- **File**: `agents/zoo/robust_agent.py` (1681 lines)
- **Signature**: `def agent(obs)`
- **Invalid moves**: None
- **Smoke test**: 3-0 vs random
- **Small league ELO**: 1366 (rank 1/6)

### domination_agent
- **Source**: `amanatar/orbit-wars-domination-agent` (2 votes)
- **File**: `agents/zoo/domination_agent.py` (317 lines)
- **Signature**: `def agent(observation, configuration)`
- **Invalid moves**: None
- **Smoke test**: 3-0 vs random (one game ran to 500 turns)
- **Small league ELO**: 1039 (rank 5/6) — 0% win rate vs all non-random agents

### heuristic_agent
- **Source**: `zacharymaronek/orbit-wars-heuristic-agent-scored-1000` (74 votes)
- **File**: `agents/zoo/heuristic_agent.py` (572 lines)
- **Signature**: `def agent(obs)`
- **Invalid moves**: None
- **Smoke test**: 3-0 vs random
- **Small league ELO**: 1356 (rank 2/6)

### omega_agent
- **Source**: `beraterolelk/omega-v6-ultra-orbit-wars-supreme-agent` (5 votes)
- **File**: `agents/zoo/omega_agent.py` (1974 lines)
- **Signature**: `def agent(obs, config=None)`
- **Invalid moves**: None
- **Smoke test**: 2-0-1 vs random (one draw at 500 turns)
- **Small league**: Not included (will appear in full league)

### Failed: agent_iteration
- **Source**: `zacharymaronek/orbit-wars-agent-iteration` (0 votes)
- **Reason**: This is a test harness, not an agent. References external files (`main_v38.py`, etc.) not included in the notebook. The same author's `heuristic_agent` is available as a substitute.

---

## 2. Smoke Test Results (Phase 6)

All 6 zoo agents tested vs random, 3 games each, in both raw and safe modes.

| Agent | Raw Mode | Safe Mode | Raw Invalid/Game |
|-------|----------|-----------|-------------------|
| ow_proto | 3-0-0 | 3-0-0 | 37–100 |
| structured_public | 3-0-0 | 3-0-0 | 0 |
| robust | 3-0-0 | 3-0-0 | 0 |
| domination | 3-0-0 | 3-0-0 | 0 |
| heuristic | 3-0-0 | 3-0-0 | 0 |
| omega | 3-0-0 | 2-0-1 | 0 |

**Finding**: ow_proto is the ONLY agent that produces invalid moves. The safe wrapper eliminates all of them. No crashes in any mode.

---

## 3. League Results

### Tiny League (Phase 7) — 4 agents, 2 games/pair, 12 matches total

| Rank | Agent | ELO | Win% |
|------|-------|-----|------|
| 1 | ow_proto_agent | 1279 | 100% |
| 2 | heuristic_agent | 1233 | 67% |
| 3 | structured_baseline | 1177 | 33% |
| 4 | random | 1112 | 0% |

### Small League (Phase 8) — 6 agents, 5 games/pair, 75 matches total

| Rank | Agent | ELO | Win% |
|------|-------|-----|------|
| 1 | robust_agent | 1366 | 80% |
| 2 | heuristic_agent | 1356 | 80% |
| 3 | ow_proto_agent | 1276 | 72% |
| 4 | structured_baseline | 1179 | 48% |
| 5 | domination_agent | 1039 | 16% |
| 6 | random | 985 | 4% |

Key head-to-head observations:
- **robust vs heuristic**: 3-2, very close — top two agents are nearly even
- **domination vs all non-random**: 0% win rate — weakest zoo agent
- **heuristic vs structured_baseline**: 5-0 sweep — heuristic dominates
- **ow_proto vs robust**: 2-3 — robust edges out ow_proto

### Full League Dry-Run (Phase 9)

```
Config:      configs/agent_league_full.yaml
Enabled:     8 agents (incl. omega, structured_public)
Disabled:    1 (ppo — No module named 'torch')
Pairs:       28
Games/pair:  20
Total games: 560
```

Ready to run on larger hardware.

---

## 4. Invalid Move Diagnostics

ow_proto_agent is the only agent that produces invalid moves. In the small league (25 games), it generated 3607 invalid moves (144/game), all caught by the safe wrapper.

Breakdown from safe wrapper stats:
- **dropped_source_not_owned**: Majority — agent tries to launch from planets it captured this turn but already spent ships from, or planets lost to the opponent mid-turn
- **dropped_ships_zero_or_neg**: Minority — edge cases where available ships go to zero

No invalid moves reach the environment. Zero crashes across all runs.

---

## 5. Architecture

### Safe Wrapper (`src/league/safe_agent.py`)
- Validates move format (must be [src, angle, ships])
- Checks source planet exists and is owned by player
- Clips ships to available (prevents overspend)
- Tracks per-episode stats: drops by category, clips, final action count

### League Runner (`src/league/run_league.py`)
- Streaming CSV output — append+flush after each match
- Resume from existing match_results.csv via (agent_a, agent_b, seed) tuples
- SIGALRM timeout per match (120s default)
- All agents use safe wrapper by default
- gc.collect() after each match for memory hygiene
- Round-robin with alternating sides

### Summarizer (`src/league/summarize_league.py`)
- ELO ratings, winrate matrix, league summary markdown
- Per-agent error summary (agent_error_summary.csv)
- Per-agent invalid action summary (invalid_action_summary.csv)

### Config Files
- `configs/agent_league_tiny.yaml` — 4 agents, 2 games/pair (quick diagnostics)
- `configs/agent_league_small.yaml` — 6 agents, 5 games/pair (acceptance test)
- `configs/agent_league_full.yaml` — 8 agents, 20 games/pair (production)

---

## 6. Recommendations

1. **Top agent**: robust_agent (1366 ELO) — best for PPO opponent and imitation teacher
2. **Runner-up**: heuristic_agent (1356 ELO) — nearly tied, simpler codebase
3. **Most improved by safe wrapper**: ow_proto_agent — ~144 invalid moves/game eliminated
4. **Weakest zoo agent**: domination_agent — 0% vs non-random, consider deprioritizing for training
5. **Missing from small league**: omega_agent and structured_public_agent — run full league to determine true #1
6. **Run full league**: `LEAGUE_CONFIG=configs/agent_league_full.yaml LEAGUE_GAMES=20 python src/league/run_league.py`
