# Multi-ACP Parallel G3 Parameter Search

## Why This Exists

The single-job G3 focused search (`scripts/38_g3_focused_search.py`) bottlenecks on **config-level dispatch**. The `ProcessPoolExecutor` submits one `evaluate_config()` call per config, which runs ALL games for that config sequentially in one worker. So with N configs and 64 workers, only N workers are active — the other (64-N) sit idle.

This is devastating for Stage 2, where 10 configs × 5 opponents × 100 games leaves 54/64 workers idle, taking **275 minutes**.

### The Fix: (config, opponent) Work Units

Instead of dispatching at the config level, we dispatch at the (config, opponent) level. Each work unit = one config vs one opponent for N games. This gives us way more parallelism:

| Stage | Configs | Opponents | Old units | New units | Workers usable |
|-------|---------|-----------|-----------|-----------|----------------|
| 1a    | 240     | 3         | 240       | 720       | 64 → 720       |
| 1b    | 48      | 3         | 48        | 144       | 48 → 144       |
| 2     | 10      | 5         | 10        | 50        | 10 → 50        |
| 3     | 4+3     | 3         | 7         | 15        | 7 → 15         |

## Architecture

```
┌──────────────────────────────────────────────────┐
│ 39_launch_parallel_search.sh                     │
│   ├── Python detection (orbit_wars > cci > PATH) │
│   ├── RUN_ID generation                          │
│   ├── PILOT check                                │
│   └── → 39_multi_acp_orchestrator.py             │
├──────────────────────────────────────────────────┤
│ Orchestrator (local or acp mode)                 │
│   ├── generate_configs()    → 1440 configs       │
│   ├── generate_work_units() → (config, opp) pairs│
│   ├── split_batches()       → N batches          │
│   ├── submit_acp_job()      → sco acp create     │
│   ├── poll_batches()        → AFS markers        │
│   ├── merge_results()       → JSONL → CSV        │
│   └── select top-K          → next stage         │
├──────────────────────────────────────────────────┤
│ ACP Worker Jobs (N parallel)                     │
│   └── 39_worker_eval_batch.py                    │
│       ├── Read batch JSON                        │
│       ├── ProcessPoolExecutor(64 workers)        │
│       ├── evaluate_work_unit() per subprocess    │
│       │   ├── Set G3_CONFIG env                  │
│       │   ├── Fresh import g3_router_agent       │
│       │   ├── Run N games (side-alternated)      │
│       │   └── Return {wins, losses, telemetry}   │
│       ├── Append+flush to JSONL                  │
│       ├── Atomic _complete marker (.tmp→rename)  │
│       └── On failure: _failed.json               │
└──────────────────────────────────────────────────┘
```

## Modes

### local (default)
Orchestrator runs in this CCI session. Submits jobs stage-by-stage, polls AFS, merges. Good for pilot/testing. Keep session alive (~1-3h).

### acp
All worker jobs + 1 merge-orchestrator ACP job submitted upfront. Later-stage workers poll for batch files. Merge-orchestrator handles successive halving. Fire-and-forget — no need to keep CCI session alive.

## Pilot

Always run pilot first:
```bash
PILOT=1 STAGE=1a NUM_JOBS=2 bash scripts/39_launch_parallel_search.sh
```

This validates:
- ACP job submission works
- Worker script runs correctly
- JSONL output format is valid
- Merge produces correct schema
- Completion markers work

If pilot passes, run full search:
```bash
STAGE=1a NUM_JOBS=10 bash scripts/39_launch_parallel_search.sh
```

## Resume

If the orchestrator dies mid-stage:
```bash
RESUME=1 STAGE=1a NUM_JOBS=10 bash scripts/39_launch_parallel_search.sh
```

Resume checks:
1. Stage CSV exists → load and skip
2. Batch JSONL exists → skip completed `unit_id`s
3. `_complete` markers exist → skip batch

## Finding Failed Jobs

```bash
# List jobs for this run
sco acp jobs list --workspace-name share-space --name g3s_g3multi_ | head -20

# Check job state
sco acp jobs describe <job-name> --workspace-name share-space

# Check batch status on AFS
ls results/g3_multi_acp_search/<RUN_ID>/<stage>/batch_*_complete
ls results/g3_multi_acp_search/<RUN_ID>/<stage>/batch_*_failed.json

# Read batch error
cat results/g3_multi_acp_search/<RUN_ID>/<stage>/batch_*_failed.json
```

## Merging Results Manually

If the orchestrator's merge step fails:
```bash
python -c "
import sys; sys.path.insert(0, '.')
from scripts._39_shared import generate_configs, STAGE_3_OPPONENTS
from scripts.39_multi_acp_orchestrator import merge_results, write_stage_csv
results = merge_results('results/g3_multi_acp_search/RUN_ID', '1a')
write_stage_csv(results, STAGE_3_OPPONENTS, 'results/.../stage1a_results.csv')
print(f'{len(results)} configs merged')
"
```

## Stage Chaining

Each stage produces a `stage{X}_top{K}.json` file. The next stage reads it:

```
Stage 1a → stage1a_top48.json → Stage 1b
Stage 1b → stage1b_top10.json → Stage 2
Stage 2  → stage2_top3.json   → Stage 3
```

To continue from a completed stage:
```bash
STAGE=1b RESUME=1 NUM_JOBS=10 bash scripts/39_launch_parallel_search.sh
```

## Env Var Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `ORCHESTRATOR_MODE` | `local` | `local` or `acp` |
| `STAGE` | (all) | `1a`, `1b`, `2`, `3` |
| `NUM_JOBS` | `10` | Parallel ACP jobs per stage |
| `NUM_WORKERS` | `64` | Workers per ACP job |
| `PILOT` | `0` | `1` to run pilot first |
| `DRY_RUN` | `0` | `1` to print plan, no submit |
| `RESUME` | `0` | `1` to skip completed stages |
| `SEED` | `42` | Base random seed |
| `STAGE3_LOCAL` | `1` | `1` = run Stage 3 locally, `0` = distribute |
| `ACP_WORKSPACE_NAME` | `share-space` | ACP workspace |
| `ACP_AEC2_NAME` | `share-cluster` | ACP cluster |
| `ACP_IMAGE` | `nlp_train:yanfei-...` | Container image |
| `ACP_WORKER_SPEC` | `n6ls.iu.i40.64c256g` | CPU worker spec |
| `ACP_WORKER_NODES` | `1` | Nodes per job |
| `ACP_PRIORITY` | `NORMAL` | Job priority |
| `ACP_QUOTA_TYPE` | `reserved` | `reserved` or `spot` |
| `ACP_STORAGE_MOUNT` | `volume/250010059:/mnt/afs,...` | Storage mounts |

## Time Estimates

Based on current single-job Stage 1a: 7200 games in 76 min.

| Stage | Optimistic | Expected | Pessimistic |
|-------|-----------|----------|-------------|
| 1a (10 jobs) | 15 min | 30 min | 60 min |
| 1b (6 jobs)  | 20 min | 45 min | 90 min |
| 2 (5 jobs)   | 15 min | 35 min | 75 min |
| 3 (3-5 jobs) | 30 min | 60 min | 120 min |

**Total: 1.5h optimistic, 3h expected, 6h pessimistic** (vs ~10h single-job).

## Troubleshooting

### Worker jobs stuck in WAITING/CREATING
ACPP queue may be full. Wait or reduce `NUM_JOBS`. Check with:
```bash
sco acp jobs list --workspace-name share-space --state WAITING,CREATING,QUEUEING
```

### Batch timeout
Increase the orchestrator's poll timeout (default 10h per stage). If a batch genuinely failed, delete its `_failed.json` marker and re-submit:
```bash
# Re-submit a single batch
python scripts/39_multi_acp_orchestrator.py --stage 1a --output-dir results/.../ --run-id ...
```

### G3_CONFIG not found
Check that config YAMLs exist:
```bash
ls results/g3_multi_acp_search/<RUN_ID>/population_configs/*.yaml | head
```

### Python env not found in ACP job
The worker command probes both `orbit_wars` and `cci_env` conda envs. If neither exists, it falls back to system Python (which likely lacks `kaggle_environments`). Check the AFS mount in the job config:
```bash
sco acp jobs describe <job-name> --workspace-name share-space | grep mount -A5
```

## Files

| File | Purpose |
|------|---------|
| `scripts/_39_shared.py` | Shared config generation, scoring, ELO |
| `scripts/39_worker_eval_batch.py` | Worker: evaluates batch of units in ACP job |
| `scripts/39_multi_acp_orchestrator.py` | Orchestrator: submit, poll, merge, select |
| `scripts/39_launch_parallel_search.sh` | Shell launcher |
| `docs/multi_acp_g3_search_plan.md` | This document |
