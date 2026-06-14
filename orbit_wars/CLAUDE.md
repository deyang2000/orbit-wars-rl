# CLAUDE.md — Orbit Wars Project Rules & Conventions

## Memory & Persistence

CCI containers are ephemeral — `/root/` is lost on restart. Memory files live at:
`/mnt/afs/orbit_wars/.claude/memory/`. On session start, copy them to `/root/.claude/memory/`:
```bash
cp -r /mnt/afs/orbit_wars/.claude/memory/* /root/.claude/memory/
```
Before container expiry, copy them back:
```bash
cp -r /root/.claude/memory/* /mnt/afs/orbit_wars/.claude/memory/
```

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

## SCO CLI & ACP Job Automation

### SCO Setup

SCO CLI is installed in-CCI (not conda): binary at `/root/.sco/sco`, AFS backup at `/mnt/afs/250010059/.sco/bin/sco`.

**Every new session must add SCO to PATH:**

```bash
export PATH="/root/.sco:/mnt/afs/250010059/.sco/bin:$PATH"
```

Or symlink once: `ln -sf /root/.sco/sco /usr/local/bin/sco`

Verify: `sco acp jobs list --workspace-name share-space --limit 3`

**SCO profile**: user `250010059`, zone `cn-sh-01g`, workspace `share-space`, cluster `share-cluster`.

### ACP Job Submit Template

```bash
sco acp jobs create \
  --workspace-name share-space \
  --aec2-name share-cluster \
  --job-name <unique_name> \
  --container-image-url registry.cn-sh-01g.sensecore.cn/ccr-zhicheng-05/nlp_train:yanfei-20251215043557 \
  --training-framework pytorch \
  --worker-spec n6ls.iu.i40.64c256g \
  --worker-nodes 1 \
  --priority NORMAL \
  --quota-type reserved \
  --storage-mount 01995892-d478-76d8-aec7-13fd8284477e/250010059:/mnt/afs,01995892-d478-76d8-aec7-13fd8284477e/share:/mnt/share \
  --command 'cd /mnt/afs/orbit_wars && <worker command>'
```

**Worker command pattern** (probes conda envs):
```bash
cd /mnt/afs/orbit_wars && \
  if [ -x /mnt/afs/conda_envs/orbit_wars/bin/python ]; then PYTHON=/mnt/afs/conda_envs/orbit_wars/bin/python; \
  elif [ -x /mnt/afs/conda_envs/cci_env/bin/python ]; then PYTHON=/mnt/afs/conda_envs/cci_env/bin/python; \
  else PYTHON=$(which python3); fi && \
  $PYTHON -u scripts/<worker>.py --batch-file=... --output-dir=... --batch-id=N --num-workers=64
```

**CPU worker spec**: `n6ls.iu.i40.64c256g` (64-core, 256GB RAM).  
**GPU worker spec**: `n6ls.iu.i40.1` (1-GPU).  
**Spot cluster**: `--aec2-name computing-cluster-5090-01g --quota-type spot --worker-spec n12lp.nn.i10a.8` (image registry differs: `registry.cn-sh-01g.sensecore.cn`).

### Safety Rules for ACP

1. **NEVER submit jobs without explicit user request** — always show DRY_RUN first
2. **NEVER read/print secrets** (`.kaggle/`, `~/.config/sco/`)
3. **Query before mutate**: `sco acp jobs list` → review → then `create`
4. **Destructive ops** (`delete`, `stop`): show command and confirm first
5. **Job names must be unique per run** — use timestamp or RUN_ID prefix
6. **Always verify** with `sco acp jobs list --name <prefix>` after submission

### G3 Night Burn Pipeline (39/40 series)

Four-stage successive-halving hyperparameter search for G3 router agent (1440 config variants).

```
Stage A: 1440 configs × 3 opponents × 20 games → top 96   (86,400 games)
Stage B:   96 configs × 5 opponents × 100 games → top 16  (48,000 games)
Stage C:   16 configs × 5 opponents × 300 games → top 4   (24,000 games)
Stage D:  top 4 + 4 baselines, round-robin × 1000/pair    (28,000 games)
```

**Opponents by stage**:  
Stage A: `launch_safety`, `marco_dg_v3`, `lb1224`  
Stage B/C: above + `heuristic`, `robust`  
Stage D: G3 top-4 + `g3_router_launch_primary` + `launch_safety` + `marco_dg_v3` + `lb1224`

**Key files**:
| File | Role |
|------|------|
| `scripts/39_worker_eval_batch.py` | ACP worker: evaluates batch of (config, opponent) units |
| `scripts/39_multi_acp_orchestrator.py` | Orchestrator for multi-ACP search |
| `scripts/39_launch_parallel_search.sh` | Shell launcher (PILOT mode, stage selection) |
| `scripts/40_g3_night_burn_orchestrator.py` | Night Burn: 4-stage pipeline with auto-sizing |
| `scripts/40_run_g3_night_burn.sh` | Shell launcher for Night Burn |
| `scripts/40_merge_g3_night_burn.py` | Standalone merge + final report (8 required questions) |
| `scripts/_39_shared.py` | Shared config generation, scoring, ELO, opponent definitions |
| `docs/multi_acp_g3_search_plan.md` | Architecture design doc |

**Launch**:
```bash
# Full pipeline (auto-resume)
RESUME=1 MAX_ACTIVE_JOBS=10 \
  RUN_ID=g3nb_20260528_163631 \
  OUTPUT_DIR=results/g3_night_burn_g3nb_20260528_163631 \
  python scripts/40_g3_night_burn_orchestrator.py

# Single stage
RESUME=1 STAGE=B MAX_ACTIVE_JOBS=10 \
  RUN_ID=g3nb_... OUTPUT_DIR=results/g3_night_burn_... \
  python scripts/40_g3_night_burn_orchestrator.py

# Merge manually if orchestrator dies
python scripts/40_merge_g3_night_burn.py \
  --output-dir results/g3_night_burn_XXX --stage B
```

### CPU Utilization Auto-Sizing

The orchestrator auto-computes optimal job count per stage: `num_jobs = min(MAX_ACTIVE_JOBS, ceil(work_units / 64))`. This ensures **1-wave execution** with minimal idle slots.

| Stage | Units | Auto Jobs | Slots | Waves | Utilization |
|-------|-------|-----------|-------|-------|-------------|
| A | 4320 | 10 | 640 | 7 | ~96% |
| B | 480 | 8 | 512 | 1 | 94% |
| C | 80 | 2 | 128 | 1 | 62% |
| D | 28 pairs | local 64 | 64 | 1 | 44% |

Never hard-code `MAX_ACTIVE_JOBS=6` — let auto-sizing pick the right number per stage.

### Resume & Recovery

```bash
# Check status
cat results/g3_night_burn_<RUN_ID>/pipeline_status.json

# Check batch completion
ls results/g3_night_burn_<RUN_ID>/B/batch_*_complete

# Check for failed batches
ls results/g3_night_burn_<RUN_ID>/*/batch_*_failed.json

# Resume from where it left off
RESUME=1 RUN_ID=<id> OUTPUT_DIR=results/g3_night_burn_<id> \
  python scripts/40_g3_night_burn_orchestrator.py

# Merge a stage manually
python scripts/40_merge_g3_night_burn.py \
  --output-dir results/g3_night_burn_<id> --stage B

# View progress
sco acp jobs list --workspace-name share-space --name g3nb | head -20
```

**How resume works**: orchestrator checks for existing `stage*_results.csv` → skips completed stages. If CSV missing but JSONL exists, re-merges from JSONL. Batch `_complete` markers prevent re-running done batches.

### Troubleshooting

```
# Jobs stuck in WAITING/CREATING
sco acp jobs list --workspace-name share-space --state WAITING,CREATING,QUEUEING

# Check job details
sco acp jobs describe <job-name> --workspace-name share-space

# Worker logs (if job is running)
sco acp jobs log <job-name> --workspace-name share-space --tail 50

# Batch failed — read error
cat results/g3_night_burn_<RUN_ID>/<stage>/batch_*_failed.json
```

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
## Mandatory RL Experiment Guardrails

Before proposing, modifying, or launching any PPO, self-play, architecture, feature, reward, or long-running training experiment, read and obey:

`RL_LONGRUN_GUARDRAILS.md`

These rules are mandatory:

* Preserve the known-good baseline.
* Change only one meaningful experimental variable at a time.
* Do not launch expensive runs before passing the documented promotion gates.
* Treat diagnoses as hypotheses and validate them with controlled experiments.
* Never promote a checkpoint using training reward or self-play performance alone.
* Prefer reverting and isolating failures over stacking additional patches.


## Mandatory Long-Running Objective

At the start of every session, after context compaction, and before launching
any experiment longer than 30 minutes, read and obey:

1. `docs/LOCAL_LONGRUN_GOAL.md`
2. `docs/RL_LONGRUN_GUARDRAILS.md`
3. `docs/local_longrun_progress.md`
4. `results/local_longrun/manifest.json`

Do not rely on remembered context. Re-read these files and continue from the
highest-value unfinished phase.