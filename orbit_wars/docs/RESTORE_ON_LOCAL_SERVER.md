# Orbit Wars — Restore on Local Server

## Prerequisites

- Linux server with Python 3.12+
- NVIDIA GPU with CUDA 12.x (optional, for training)
- 500 MB free disk space (core + assets)

## Step 1: Extract Archives

```bash
# Extract core pack
tar -I zstd -xf orbit_wars_core_portable_20260605_063116.tar.zst
cd orbit_wars/

# Extract assets (trace data) into the same directory
tar -I zstd -xf orbit_wars_resume_assets_20260605_063116.tar.zst
```

## Step 2: Set Up Environment

```bash
# Option A: Create new conda/venv from minimal requirements
python -m venv venv
source venv/bin/activate
pip install -r env/requirements-minimal.txt

# Option B: Use system Python with existing packages
# Just ensure torch, numpy, kaggle-environments, pyyaml are installed
```

## Step 3: Configure

```bash
# Copy and edit the environment template
cp .env.example .env
# Edit .env:
#   ORBIT_WARS_ROOT=<path to extracted directory>
#   PYTHON=<path to python interpreter>
#   DEVICE=cuda (or cpu)

# Source it
source .env
```

Or just set the environment variable:

```bash
export ORBIT_WARS_ROOT="$(pwd)"
```

## Step 4: Verify

```bash
# Run verification script
bash scripts/verify_portable.sh

# Run smoke tests
bash scripts/run_minimal_smoke.sh
```

Expected output: all 4 tests pass.

## Step 5: Restore Git History (Optional)

```bash
git clone git/repository.bundle orbit_wars_git/
cd orbit_wars_git/
git remote add origin <your-remote>
git push origin main
```

## Step 6: Start Developing

```bash
# Train BC from traces
python -m src.imitation.train_bc \
  --transitions data/traces/baseline_vs_random/transitions.jsonl \
  --output_dir checkpoints/bc_local \
  --epochs 30 --batch_size 256 --hidden_size 256

# Evaluate BC
python -m src.imitation.eval_bc \
  --checkpoint checkpoints/bc/bc_best.pt \
  --opponent random --episodes 10

# Train PPO
python -m src.rl.train --config configs/rl_ppo_sweep.yaml

# Run league evaluation
python -m src.league.run_league --config configs/agent_league_tiny.yaml
```

## Step 7: Verify Integrity

```bash
sha256sum -c SHA256SUMS | grep -v "OK$"
# Should have no output (all checksums match)
```

## File Layout After Extraction

```
orbit_wars/
├── CLAUDE.md                      # Project rules & conventions
├── .env.example                   # Environment template
├── SHA256SUMS                     # Integrity checksums
├── MANIFEST_CORE.tsv              # Core pack file manifest
├── MANIFEST_ASSETS.tsv            # Assets pack file manifest
├── EXCLUDED_FILES_SUMMARY.md      # What was excluded
├── agents/                        # Agent implementations
├── configs/                       # YAML configs
├── checkpoints/                   # Pre-trained models
│   ├── bc/
│   ├── bc_fixed/
│   └── orbit_wars_ppo/
├── data/traces/                   # Expert trajectory data
│   ├── baseline_vs_random/
│   └── ppo_vs_random/
├── docs/                          # Documentation
├── env/                           # Dependency info
├── git/                           # Git history bundle
├── notebooks/                     # Reference notebooks
├── scripts/                       # Utility scripts
├── src/                           # Source code
│   ├── rl/                        # Torch PPO pipeline
│   ├── jax_rl/                    # JAX PPO pipeline
│   ├── jax_env/                   # JAX environment
│   ├── imitation/                 # BC training
│   ├── league/                    # League evaluation
│   ├── traces/                    # Trace recording/analysis
│   ├── g3/                        # G3 gate agents
│   ├── selector/                  # Selector agent
│   └── from_notebooks/            # Zoo agent source
└── work_plan/                     # Experiment plans
```

## Troubleshooting

### "ORBIT_WARS_ROOT not set"
The dynamic root detection walks up from the file looking for `CLAUDE.md`. Make sure `CLAUDE.md` exists in the project root.

### "No module named 'kaggle_environments'"
Install: `pip install kaggle-environments>=1.29`

### "CUDA not available"
Set `DEVICE=cpu` in `.env` or use `--device cpu` flag. BC training works on CPU; PPO training is GPU-recommended.

### "transitions.jsonl not found"
Extract the assets pack: the trace data is in the separate `orbit_wars_resume_assets_*.tar.zst` archive.
