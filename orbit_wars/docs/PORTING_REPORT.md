# Orbit Wars — Porting Report

**Date**: 2026-06-05
**From**: `/mnt/afs/orbit_wars/` (CCI ephemeral container)
**To**: `/mnt/share/250010059/orbit_wars_portable_20260605_063116/` (AFS persistent storage)

## What Was Done

### Phase 1: Canonical Pipeline Audit
Identified 4 pipelines: Torch PPO, JAX PPO, BC Imitation Learning, League Evaluation.
Confirmed 4 core dependencies: torch, numpy, kaggle-environments, pyyaml.
JAX is optional (experimental jax_rl pipeline only).

### Phase 2: Build Core + Assets Packs
- **Reduced from 164 GB → 87 MB** total
- Excluded: runs/ (88 GB), results/ (7.5 GB), most checkpoints/ (3.2 GB → 9.5 MB kept), .cache/, logs/
- Core pack (~22 MB): source code, agents, configs, scripts, essential checkpoints, git history
- Assets pack (~65 MB): trace data for BC training (baseline_vs_random, ppo_vs_random)

### Phase 3: Git History Preservation
- `git/repository.bundle` — full git history (4.4 MB)
- `git/git_status.txt` — working tree snapshot
- `git/git_log.txt` — recent commit history
- `git/working_tree.patch` — uncommitted changes
- Restore: `git clone repository.bundle orbit_wars/`

### Phase 4: Portability Fixes
- **231 files**: Replaced hardcoded `/mnt/afs/orbit_wars` paths with dynamic `_ORBIT_WARS_ROOT` detection
- **125 files**: Fixed `from __future__ import annotations` ordering (Python requires it first)
- **~30 files**: Fixed `_PROJECT_ROOT` → `_ORBIT_WARS_ROOT` naming consistency
- **4 files**: Fixed broken `parser.add_argument` parentheses after regex replacement
- Pattern: Uses `ORBIT_WARS_ROOT` env var with `CLAUDE.md` marker file fallback

### Phase 5: Dependency Solidification
- `env/requirements-minimal.txt` — 4 core packages
- `env/requirements-optional.txt` — JAX + analysis
- `env/system-info.txt` — Python 3.12.12, PyTorch 2.9.1+cu128, CUDA 12.8, H100
- `env/environment-full-snapshot.json` — 219 packages (reference only)
- `.env.example` — template for local configuration

### Phase 6: Smoke Test Validation
- All 4 smoke tests passed on staging copy
- 85/85 source files compile without errors
- BC agent import works
- Policy forward pass works

### Phase 7: Manifests & Archives
- `MANIFEST_CORE.tsv` — 616 files with SHA256 checksums
- `MANIFEST_ASSETS.tsv` — 6 files with SHA256 checksums
- `SHA256SUMS` — 622 entries
- `EXCLUDED_FILES_SUMMARY.md` — what was excluded and why
- `docs/CANONICAL_PIPELINE.md` — architecture reference
- `docs/PORTABLE_VALIDATION_REPORT.md` — validation results
- `docs/RESTORE_ON_LOCAL_SERVER.md` — setup instructions
- `orbit_wars_core_portable_20260605_063116.tar.zst`
- `orbit_wars_resume_assets_20260605_063116.tar.zst`

## Files Modified (from original)

All path references updated from hardcoded `/mnt/afs/orbit_wars` to dynamic detection. Key files:
- `src/rl/config.py` — `save_dir` default changed to relative `"checkpoints"`
- `src/imitation/train_bc.py` — parser defaults use relative paths
- `src/imitation/eval_bc.py` — parser defaults use relative paths
- `src/traces/record_matches.py` — all paths dynamic
- `src/traces/analyze_traces.py` — all paths dynamic
- All agent files — checkpoint paths use `ORBIT_WARS_ROOT`

## Known Limitations

1. **JAX pipeline not smoke-tested** — `src/jax_rl/` and `src/jax_env/` exist but were not part of smoke tests (JAX is optional)
2. **Zoo agent wrappers not smoke-tested** — `agents/zoo/` wrappers point to `src/from_notebooks/` which was excluded from compilation checks
3. **Notebooks excluded from compilation** — source of truth for zoo agents, but not executable as-is
4. **Kaggle API credentials** — not included; user must provide their own `.kaggle/kaggle.json`
5. **ACP/SCO infrastructure** — not included; remote job submission requires separate SCO CLI setup
