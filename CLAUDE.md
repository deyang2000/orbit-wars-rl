# CLAUDE.md — Orbit Wars Project Rules & Conventions

## Project Identity

Orbit Wars Kaggle competition: multi-agent RL + behavior cloning + league evaluation.
~21 own agents + ~10 zoo agents (community harvest). Not a git repo — no git commands.

## Paths (absolute, hard-coded)

```
/mnt/afs/orbit_wars/                          # PROJECT_ROOT
/mnt/afs/conda_envs/cci_env/bin/python        # PYTHON_BIN (Python 3.12)
/mnt/afs/orbit_wars/.kaggle/                  # Kaggle API credentials
/mnt/afs/orbit_wars/.setup_kaggle.sh          # ln -sf .kaggle → ~/.kaggle
```

`PYTHON_BIN` is the single source of truth for all scripts. Do NOT use `python3` or `python` bare — always `"$PYTHON_BIN"` or the full path.

## Source Architecture

```
agents/                  # Agent implementations (thin wrappers)
  zoo/                   #   Community harvest agents (thin wrappers → src/from_notebooks/)
  selector_agent.py      #   Multi-expert voting selector v1
  selector_v2_agent.py   #   v2 with shot_validator (BROKEN, ELO 955)
  selector_variants.py   #   Ablation variants factory
  bc_agent.py            #   Behavior cloning + BC hybrid variants
  ppo_agent.py           #   PPO-RL agents

src/
  rl/          train.py, ppo.py, policy.py, features.py, env.py, config.py
  league/      run_league.py, safe_agent.py, summarize_league.py, smoke_test_zoo.py
  imitation/   train_bc.py, eval_bc.py, dataset.py
  selector/    shot_validator.py
  traces/      record_matches.py, analyze_traces.py
  from_notebooks/   agent_zoo/, resource_harvest/, resource_harvest_extra/, replay_mining/

configs/       League YAML configs (tiny/small/full/comprehensive/selector_v2/resource_integration)
scripts/       01-29 shell scripts + Python helpers
notebooks/     14 Kaggle notebooks (SOURCE OF TRUTH for zoo agents — never modify)
work_plan/     Overnight experiment plans
runs/          Experiment outputs
results/       Evaluation results
checkpoints/   bc/, orbit_wars_ppo/
data/traces/   Expert trajectory JSONL files
```

## Agent Architecture Patterns

- **Thin wrapper pattern**: `agents/zoo/X_agent.py` imports core logic from `src/from_notebooks/agent_zoo/X.py`, wraps in `agent(obs, config=None)` signature
- **Selector pattern**: `selector_agent.py` calls multiple experts, scores/votes on actions
- **BC hybrid pattern**: `bc_heuristic_agent.py` = BC model inference + heuristic fallback on low confidence
- **Safe wrapper** (`src/league/safe_agent.py`): catches invalid actions, counts drops, handles timeouts

## League System Conventions

```
LEAGUE_CONFIG=configs/xxx.yaml    # YAML with agents list, games_per_pair, seeds
LEAGUE_OUT_DIR=runs/xxx/league    # Output directory
LEAGUE_WORKER_ID=0                # Worker index (0..NUM_WORKERS-1)
LEAGUE_NUM_WORKERS=8              # Total worker count
LEAGUE_SKIP_SUMMARIZE=1           # Workers skip summarize (leader merges)
LEAGUE_RESUME=1                   # Skip already-completed matches
LEAGUE_GAMES=20                   # Override games_per_pair
SAVE_REPLAY=0                     # Default off for overnight runs

# Entry point:
python -m src.league.run_league

# After all workers: merge CSVs + summarize
python scripts/merge_league_results.py "$LEAGUE_OUT_DIR" --games-per-pair "$gpp"
```

Key league scripts:
- `scripts/run_single_league.sh` — single-machine, N CPU workers, `CUDA_VISIBLE_DEVICES=""`
- `scripts/run_leagues_acp.sh` — 8-GPU parallel league runner (reference)

## BC Training Conventions

```
python -m src.imitation.train_bc \
  --transitions data/traces/merged_traces.jsonl \
  --output_dir runs/xxx/bc_full \
  --epochs 30 --batch_size 256 --hidden_size 256 --lr 1e-3 --device cuda
```

BCPolicy: 3-encoder MLP (self, candidate, global) → joint → target_head → 8 logits.
dataset.py: BCDataset with episode-level train/val split, noop downsampling, NaN filtering.
328K merged traces available from selector sweep.

## Dangerous Operation Bans (NEVER DO THESE)

1. **NEVER `rm -rf`** — no destructive deletion, period
2. **NEVER print kaggle.json** or expose API credentials in logs/output
3. **NEVER modify notebooks** — they are immutable source of truth
4. **NEVER overwrite existing checkpoints or runs** — always write to new directories
5. **NEVER run `git push --force`** or destructive git ops (not a repo anyway)
6. **NEVER skip hooks** (`--no-verify`, `--no-gpg-sign`) in scripts
7. **NEVER use `CUDA_VISIBLE_DEVICES=""` with GPU training** — only for CPU-only league workers
8. **NEVER run long experiments in short-lived CCI sessions** — only `bash -n` + `DRY_RUN=1`

## Run Conventions

- All Phase scripts write `status.json` per phase: `{"status": "success"|"failed"|"timeout"|"running", …}`
- Resume: check `status.json` before running; skip if `status == "success"`
- Phase failure does NOT block subsequent phases
- `DRY_RUN=1` prints plan and exits without executing
- `SAVE_REPLAY=0` default (replays are ~100KB each and unnecessary for league ranking)
- `timeout <seconds>` command wraps each phase for time limits
- Output always goes under `RUN_DIR/phase{N}_{name}/`

## Current Experiment Mainline (2026-05-26)

**Tonight's overnight run**: `runs/overnight_20260526_200000/`

Pipeline: `scripts/29_overnight_full_pipeline.sh`

```
Phase 0: Preflight    — env snapshot, py_compile, import agents, check traces
Phase 1: Fix + Wrap   — Fix selector_v2 (threshold 0.2→0.05 + min-action fallback),
                        wrap 3 new zoo agents (marco_dg_v3, launch_safety, v5_adaptive),
                        smoke tests vs random/structured/heuristic
Phase 2: League       — 18-agent comprehensive league, 20 games/pair, 8 CPU workers
Phase 3: BC Training  — 4 variants (bc_full/bc_heuristic/bc_robust/bc_selector), GPU
Phase 4: BC Eval      — Each BC model vs 5 opponents, 20 games each
Phase 5: Dashboard    — Aggregate via scripts/29b_collect_full_pipeline.py
```

Phases 2 + 3 run in parallel (CPU league + GPU BC training).

**Key unknowns to resolve tonight:**
1. Is selector_v2 fixable? (threshold 0.05 + safeties)
2. Do any new resource agents beat selector/heuristic?
3. Does any BC model beat structured baseline?
4. Which 3 candidates to submit tomorrow?

**Top agents by ELO**: lb1224 (1492), heuristic (1465), robust (1454), selector_heuristic_only (1392), selector (1358)

**Dead agents**: tactical_fleet (844), v25 (1072), selector_v2 [broken] (955), random (847)

## Script Editing Rules

- New scripts go in `scripts/`, numbered sequentially
- Aggregation/report scripts use Python (`scripts/29b_*.py`)
- All shell scripts: `set -euo pipefail`, use `"$PYTHON_BIN"` not bare `python`
- Long scripts: split into functions, add `write_status()` helper
- Test with `bash -n` + `DRY_RUN=1` before committing to long runs
- No hard-coded run directories — use `RUN_DIR` variable or timestamp generation

## Interactive Tools

- `kaggle_environments` simulator: `make` environment, `env.run([a1, a2])` for matches
- Agent signature: `agent(observation, configuration)` → `dict` of actions
- Observation keys: `player`, `step`, `remainingOverageTime`, `players`, `planets`, `expeditions`
- Action keys: must match `player` index; each action: `ship_count`, `origin`, `destination`

## Testing Quick Reference

```bash
# Smoke test a single agent
LEAGUE_CONFIG=configs/agent_league_tiny.yaml \
  LEAGUE_OUT_DIR=/tmp/smoke_test \
  NUM_WORKERS=1 bash scripts/run_single_league.sh

# Validate scripts without running
bash -n scripts/29_overnight_full_pipeline.sh
DRY_RUN=1 bash scripts/29_overnight_full_pipeline.sh

# Python syntax check
python -c "import py_compile; py_compile.compile('scripts/X.py', doraise=True)"
```
