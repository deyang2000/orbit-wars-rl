# Orbit Wars — Canonical Pipeline

## Overview

Two parallel PPO training pipelines (Torch and JAX) plus BC imitation learning and league evaluation.

## Pipeline 1: Torch PPO (`src/rl/`)

**Entry point**: `python -m src.rl.train --config configs/rl_ppo_sweep.yaml`

```
record_matches.py          train_bc.py              train.py
     │                         │                       │
     ▼                         ▼                       ▼
transitions.jsonl ──────► BCDataset ──────► BC Policy warm-start
                                                │
                                                ▼
                                        PPO training loop
                                     (self-play or vs opponent)
                                                │
                                                ▼
                                         checkpoint.pt
                                                │
                                                ▼
                                     league evaluation
```

### Key Files

| File | Role |
|------|------|
| `src/rl/train.py` | PPO training loop, rollout collection, checkpointing |
| `src/rl/policy.py` | PlanetPolicy MLP (actor + critic heads) |
| `src/rl/features.py` | Feature encoding: self/candidate/global tensors |
| `src/rl/env.py` | Vectorized environment wrapper |
| `src/rl/config.py` | EnvConfig, ModelConfig, PPOConfig, TrainConfig |
| `src/rl/opponents.py` | Opponent pool for training |

### BC Init Path

1. `record_matches.py` → expert traces (transitions.jsonl)
2. `train_bc.py` → BC policy (bc_best.pt)
3. `train.py --bc_init checkpoints/bc/bc_best.pt` → PPO warm-start

## Pipeline 2: JAX PPO (`src/jax_rl/`)

**Entry point**: `python -m src.jax_rl.train`

```
jax_env/                  jax_rl/
(environment)             (training)
     │                       │
     ▼                       ▼
Vectorized JAX env ────► JAX PPO loop
                              │
                              ▼
                         checkpoint
```

### Key Files

| File | Role |
|------|------|
| `src/jax_rl/train.py` | JAX PPO training entry point |
| `src/jax_rl/ppo.py` | PPO implementation in JAX |
| `src/jax_env/` | JAX-accelerated environment |

**Status**: Newer, actively developed (Phase 33RA+). JAX is an optional dependency.

## Pipeline 3: BC Imitation Learning (`src/imitation/`)

**Entry point**: `python -m src.imitation.train_bc`

```
transitions.jsonl ──► BCDataset ──► BCPolicy MLP ──► bc_best.pt
```

### Key Files

| File | Role |
|------|------|
| `src/imitation/train_bc.py` | BC training loop (CrossEntropyLoss) |
| `src/imitation/eval_bc.py` | BC evaluation vs opponents |
| `src/imitation/dataset.py` | BCDataset with noop downsampling |

## Pipeline 4: League Evaluation (`src/league/`)

**Entry point**: `python -m src.league.run_league`

```
YAML config ──► run_league.py ──► CSV results ──► summarize_league.py ──► ELO rankings
                    │
                    ▼
              safe_agent.py (wrapper)
                    │
                    ▼
              env.run([agent_a, agent_b])
```

### Key Files

| File | Role |
|------|------|
| `src/league/run_league.py` | League runner with worker partitioning |
| `src/league/safe_agent.py` | Wrapper: catches invalid actions, timeout |
| `src/league/summarize_league.py` | ELO computation from match CSVs |

## Trace Recording & Analysis (`src/traces/`)

```
record_matches.py ──► transitions.jsonl + episodes.csv + summary.json
analyze_traces.py ──► trace_summary.md + trace_stats.json
```

## G3 Gate Agent System (`src/g3/`)

Expert pool + routing logic for multi-expert agent composition.

| File | Role |
|------|------|
| `src/g3/features.py` | Gate-specific feature encoding |
| `src/g3/router.py` | Expert routing logic |

## Dependency Chain

```
torch, numpy, kaggle-environments, pyyaml  (required)
jax, jaxlib                                 (optional, for jax_rl)
```

## Quick Reference

```bash
# Record expert traces
python -m src.traces.record_matches --agent_a structured_baseline --agent_b random --episodes 20

# Train BC
python -m src.imitation.train_bc --transitions data/traces/baseline_vs_random/transitions.jsonl

# Train PPO
python -m src.rl.train --config configs/rl_ppo_sweep.yaml

# Run league
python -m src.league.run_league --config configs/agent_league_tiny.yaml
```
