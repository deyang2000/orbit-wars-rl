# Orbit Wars — League Runner System Report

**Date**: 2026-05-25
**Project**: `/mnt/afs/orbit_wars`

---

## 1. System Overview

The league runner system evaluates Orbit Wars agents in round-robin tournaments with streaming output, crash recovery, and diagnostic tooling. It replaces the previous OOM-prone batch runner with a memory-safe streaming architecture.

### Components

| Component | File | Purpose |
|-----------|------|---------|
| Safe Wrapper | `src/league/safe_agent.py` | Validates/fixes agent moves before env submission |
| League Runner | `src/league/run_league.py` | Round-robin tournament with streaming CSV + resume |
| Summarizer | `src/league/summarize_league.py` | ELO, winrate matrix, error/invalid summaries |
| Smoke Test | `src/league/smoke_test_zoo.py` | Per-agent validation vs random (raw + safe modes) |
| Config (Tiny) | `configs/agent_league_tiny.yaml` | 4 agents, 2 games/pair |
| Config (Small) | `configs/agent_league_small.yaml` | 6 agents, 5 games/pair |
| Config (Full) | `configs/agent_league_full.yaml` | 8 agents, 20 games/pair |

---

## 2. Key Design Decisions

### Streaming Output (OOM Prevention)
Every match result is written to CSV immediately after completion with `flush()`. No in-memory accumulation. The previous runner collected all results in memory and crashed with exit code 137 (OOM).

### Resume Support
Before each match, the runner checks if `(agent_a, agent_b, seed)` already exists in `match_results.csv`. If so, it skips. This allows the league to be interrupted and resumed without replaying completed matches. Controlled by `LEAGUE_RESUME=1` env var (default: on).

### Timeout Per Match
`SIGALRM`-based timeout (120s default, configurable via `LEAGUE_MATCH_TIMEOUT`). Prevents hung agents from blocking the entire league.

### Safe Wrapper by Default
All agents run through `SafeAgent` which:
- Validates move format `[src_id, angle, ships]`
- Checks source planet exists and is owned by the player
- Clips ships to available
- Tracks per-episode statistics

### Memory Cleanup
`gc.collect()` is called after each match. Environment and state objects are explicitly deleted.

### Agent Signature Normalization
Three different agent signatures are handled automatically:
- `agent(obs)` — ow_proto, robust, heuristic
- `agent(obs, config)` — structured_public, omega
- `agent(observation, configuration)` — domination

---

## 3. Acceptance Test Results

### Phase 6: Smoke Test (6 agents vs random)
- **Raw mode**: 18 games, 0 crashes. ow_proto: 37–100 invalid moves/game. All others: 0.
- **Safe mode**: 18 games, 0 crashes. All agents: 0 invalid moves.
- **Data**: `results/agent_zoo/smoke_test_raw.csv`, `smoke_test_safe.csv`

### Phase 7: Tiny League (4 agents, 2 games/pair)
- **12 matches**, completed in **65 seconds**
- **0 crashes**, 0 errors
- **Disabled**: ppo (no torch)
- **Rankings**: ow_proto (1279) > heuristic (1233) > structured_baseline (1177) > random (1112)
- **Data**: `results/league/tiny_20260525_131311/`

### Phase 8: Small League (6 agents, 5 games/pair)
- **75 matches**, completed in **349 seconds (5.8 min)**
- **0 crashes**, 0 errors
- **Disabled**: ppo (no torch)
- **Rankings**: robust (1366) > heuristic (1356) > ow_proto (1276) > structured_baseline (1179) > domination (1039) > random (985)
- **Data**: `results/league/small_20260525_131446/`

### Phase 9: Full League Dry-Run
- 8 agents, 28 pairs, 20 games/pair, **560 total games** confirmed
- Only ppo disabled (no torch)

---

## 4. ow_proto Invalid Move Analysis

ow_proto_agent is the only agent that produces invalid moves. In the small league:

| Metric | Value |
|--------|-------|
| Games played (as ow_proto) | 25 |
| Total invalid moves (raw) | 3607 |
| Avg invalid per game | 144.3 |
| Matches with invalid moves | 24/25 (96%) |
| Invalid moves after safe wrapper | 0 |

The safe wrapper categorizes drops:
- **dropped_source_not_owned**: Majority — agent launches from planets no longer owned
- **dropped_ships_zero_or_neg**: Minority — edge cases near zero available ships

The root cause is ow_proto's internal `available` tracking falling out of sync with the real game state, particularly when planets change hands within a turn or when multiple moves target the same source planet.

---

## 5. Output Files

Each league run produces:

| File | Description |
|------|-------------|
| `match_results.csv` | Per-game results with raw/final invalid counts |
| `winrate_matrix.csv` | Pairwise win rate matrix |
| `elo_ratings.csv` | ELO ratings sorted by rank |
| `league_summary.md` | Human-readable summary with rankings and matrix |
| `agent_error_summary.csv` | Per-agent crash rates and error messages |
| `invalid_action_summary.csv` | Per-agent invalid move statistics |

---

## 6. Usage

```bash
# Smoke test
SMOKE_N_GAMES=3 python src/league/smoke_test_zoo.py

# Quick diagnostic league
LEAGUE_CONFIG=configs/agent_league_tiny.yaml \
  LEAGUE_GAMES=2 \
  LEAGUE_OUT_DIR=results/league/tiny \
  LEAGUE_RESUME=1 \
  SAVE_REPLAY=0 \
  python src/league/run_league.py

# Full production league
LEAGUE_CONFIG=configs/agent_league_full.yaml \
  LEAGUE_GAMES=20 \
  LEAGUE_OUT_DIR=results/league/full \
  LEAGUE_RESUME=1 \
  python src/league/run_league.py

# Dry-run (inspect config without playing)
python src/league/run_league.py --dry-run --config configs/agent_league_full.yaml

# Summarize existing results
python src/league/summarize_league.py \
  --results_csv results/league/full/match_results.csv \
  --out_dir results/league/full
```

### Env Var Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `LEAGUE_CONFIG` | `configs/agent_league.yaml` | YAML config path |
| `LEAGUE_GAMES` | from config | Override games_per_pair |
| `LEAGUE_OUT_DIR` | from config | Output directory |
| `LEAGUE_RESUME` | `1` | Skip completed matches |
| `SAVE_REPLAY` | `0` | Save replay HTML |
| `LEAGUE_MATCH_TIMEOUT` | `120` | Seconds per match timeout |
| `SMOKE_N_GAMES` | `3` | Games per agent in smoke test |

---

## 7. Known Limitations

1. **ppo_agent disabled**: Requires PyTorch + checkpoint at `checkpoints/orbit_wars_ppo/ckpt_last.pt`
2. **bc_agent disabled**: Requires checkpoint at `checkpoints/bc/bc_best.pt`
3. **No parallel execution**: Matches run sequentially. For 560 games (full league), expect ~40–60 minutes.
4. **ow_proto global state**: The `moving_planets` and fleet trajectory arrays accumulate across games within the same process. Safe wrapper mitigates correctness issues; memory impact is minor since leagues are short-lived processes.
5. **Single-process only**: kaggle_environments `make()` is not thread-safe.
