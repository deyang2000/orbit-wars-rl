# Excluded Files Summary

## What was excluded and why

| Directory | Original Size | Reason |
|-----------|--------------|--------|
| `runs/` | ~88 GB | Experiment outputs, regenerable |
| `results/` | ~7.5 GB | Evaluation results, regenerable |
| `checkpoints/` (most) | ~3.2 GB → 9.5 MB kept | Only kept bc/, bc_fixed/, orbit_wars_ppo/ essentials |
| `data/` (most) | ~1.2 GB → 65 MB kept | Only kept baseline_vs_random/ + ppo_vs_random/ traces |
| `.cache/` | variable | Ephemeral cache |
| `.claude/` | variable | Session-local memory |
| `logs/` | variable | Training logs, regenerable |
| `dist/` | variable | Build artifacts |
| `replays/` | ~48 MB | Game replays, regenerable |

## What was kept

| Directory | Kept Size | Rationale |
|-----------|----------|-----------|
| `src/` | 4.7 MB | All source code |
| `agents/` | 1.5 MB | All agent implementations |
| `scripts/` | 3.1 MB | All utility scripts |
| `configs/` | 124 KB | All YAML configs |
| `checkpoints/` | 9.3 MB | 7 essential checkpoints (bc, bc_fixed, ppo) |
| `data/traces/` | 65 MB | Baseline + PPO traces for BC training |
| `git/` | 4.5 MB | Full git history bundle |
| `notebooks/` | 2.3 MB | Reference notebooks |
| `docs/` | 384 KB | Project documentation |
| `env/` | 28 KB | Dependency info |
| `work_plan/` | 12 KB | Experiment plans |

## Total Reduction

**164 GB → 87 MB** (99.95% reduction)

## How to regenerate excluded data

```bash
# Regenerate traces
python -m src.traces.record_matches --agent_a structured_baseline --agent_b random --episodes 20

# Regenerate league results
python -m src.league.run_league --config configs/agent_league_comprehensive.yaml

# Regenerate training runs
python -m src.rl.train --config configs/rl_ppo_sweep.yaml
```
