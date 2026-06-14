# Orbit Wars — Replay Resource Report

**Date:** 2026-05-26
**Phase:** 15 — Replay Mining
**Scope:** 2 replay notebooks + 2 replay datasets

---

## 1. Resources Pulled

| # | Resource | Type | Author | Status |
|---|----------|------|--------|--------|
| 1 | orbit-wars-episodes-index | Dataset (manifest) | Kaggle | OK (6KB csv) |
| 2 | orbit-wars-replay-parquet | Dataset (parquet) | nbridelancetb | OK (252MB) |
| 3 | orbit-wars-replay-eda | Notebook | nbridelancetb | OK |
| 4 | am-i-in-the-top-10-replays-yet | Notebook | slawekbiel | OK |

---

## 2. Replay Parquet Dataset — Detailed Schema

Source: `notebooks/replay_mining/replay_parquet/`
Total size: 252 MB (vs ~15 GB raw JSON)
License: CC-BY-4.0

### File Summary

| File | Rows | Size | Description |
|------|------|------|-------------|
| `episodes.parquet` | 4,992 | 98 KB | Episode metadata: seed, n_players, winner_slot |
| `player_episodes.parquet` | 11,852 | 57 KB | Per-player results: name, reward, is_winner |
| `actions.parquet` | 3,507,229 | 24 MB | Every action: (episode_id, tick, slot, src_planet_id, angle, n_ships) |
| `tick_summary.parquet` | 2,665,270 | 20 MB | Per-tick economy: total_ships, production, n_planets, n_fleets |
| `planet_state.parquet` | 32,287,432 | 196 MB | Full state: (owner, ships) for every planet × tick |
| `episode_planets.parquet` | 141,440 | 2.2 MB | Planet topology: initial position, production, orbit_radius, is_comet |

### Schema Details

**episodes:** episode_id, dataset, n_players, n_steps, seed, angular_velocity, n_planets, n_comets, winner_slot

**actions:** episode_id, tick, slot, src_planet_id, angle, n_ships
→ 3.5M step-level actions with full context

**planet_state:** episode_id, tick, planet_id, owner, x, y, ships
→ 32M rows covering every planet at every tick — complete game state reconstruction

**player_episodes:** episode_id, slot, name, reward, is_winner

**tick_summary:** episode_id, tick, slot, ships_planets, ships_fleets, total_ships, production, n_planets, n_fleets

**episode_planets:** episode_id, planet_id, initial_x, initial_y, radius, production, orbit_radius, is_static, is_comet, initial_ships, initial_owner

### Coverage

- **4,992 episodes** from top-20 leaderboard players (May 2026)
- **73 unique players**
- **4,058 1v1** (81.3%), **934 FFA** (18.7%)
- **Median game length:** 175 ticks (mean 217), 11.5% hit tick 500 cap
- **Top players:** Vadasz (709 games, 53.3% WR), 3Comets (742 games, 49.5%), bowwowforeach (702 games, 50.0%)

---

## 3. EDA Notebook Analysis (replay_eda.py)

The replay EDA notebook performs 10+ analyses on the parquet dataset:

1. **Win rate leaderboard** — Top 20 players by win rate (min 30 games)
2. **Game length distribution** — Histograms, split by 2P vs 4P
3. **Winner vs loser economy curves** — Total ships, production, planets over time
4. **Activity rate analysis** — % of ticks with ≥1 action per top-10 player
5. **Target classification** — Neutral/enemy/own target profiles via angle matching
6. **Planet topology** — Production distribution, planet type breakdown
7. **Early-game prediction** — Production lead at tick 50 as win predictor

Key EDA finding: Player leading in production at tick 50 is a strong win predictor.

---

## 4. Top-10 Replay Query Notebook (top10_replay_query.py)

Fetches daily top-10% replay archives from Kaggle. Streams JSON to find team names and reward/winner data without loading entire files. Outputs:

- Daily appearance counts of a specific team name
- "Arch Nemesis" analysis: most frequent opponent and head-to-head record
- Empirical matchup data for leaderboard presence tracking

Engineering highlight: streaming JSON parser that avoids loading multi-MB replay files into memory.

---

## 5. Suitability Assessment

| Use Case | Suitability | Rationale |
|----------|-------------|-----------|
| **Shot validator training** | EXCELLENT | 3.5M labeled actions + 32M planet states with winner labels. Can train binary classifier: "did this shot contribute to winning?" |
| **Expert selector training** | EXCELLENT | 73 players, 4,992 episodes with winner labels. Can extract actions from winning players as positive examples. |
| **Post-submission diagnostics** | EXCELLENT | Full state reconstruction lets us replay any episode and compare agent decisions against what winning players did. |
| **Imitation learning data** | GOOD | 3.5M actions with state context, but no explicit "expert" label — need to filter by winner slot. |
| **FFA / 4-player analysis** | GOOD | 934 FFA episodes, enough for basic analysis but limited for training. |
| **Physical shot validation** | EXCELLENT | Full planet trajectory data (planet_state with x, y per tick) enables physics-based shot outcome verification. |

---

## 6. Files Created

### Raw Notebooks
```
notebooks/replay_mining/
├── 01_replay_eda/
├── 02_top10_replay_query/
└── replay_parquet/
    ├── README.md
    ├── actions.parquet
    ├── episode_planets.parquet
    ├── episodes.parquet
    ├── planet_state.parquet
    ├── player_episodes.parquet
    └── tick_summary.parquet
```

### Extracted Python Scripts
```
src/from_notebooks/replay_mining/
├── replay_eda.py
└── top10_replay_query.py
```

### Report
```
docs/replay_resource_report.md   ← this file
```

---

## 7. Recommendations

1. **P0 — Use actions.parquet + planet_state.parquet to train a shot validator.** The 3.5M action samples with winner labels from 73 players provide far more training data than self-play alone.
2. **P0 — Build a "what would the winner do?" diagnostic.** For any given game state, query actions.parquet for what top players did in similar states. Use this to score our agent's decisions.
3. **P1 — Extract target classification from replay_eda.py** — the angle-matching algorithm for classifying neutral/enemy/own targeting is reusable for validating our own agent's target selection.
4. **P2 — Set up daily leaderboard tracking** using the top10_replay_query approach to monitor our submissions' presence in top-10% replays.

---

*Report generated by Claude Code based on systematic analysis of 4 replay resources.*
