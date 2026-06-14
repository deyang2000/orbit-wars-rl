# Orbit Wars — Portable Validation Report

**Export timestamp**: 2026-06-05 06:31:16 UTC
**Export base**: `/mnt/share/250010059/orbit_wars_portable_20260605_063116/`
**Source**: `/mnt/afs/orbit_wars/`

## 1. Compilation Check

All Python files in `src/` (excluding `from_notebooks/`) and `agents/` (excluding `zoo/`) pass `py_compile`:

```
Result: 85 passed, 0 failed
```

## 2. Portability Check

All hardcoded `/mnt/afs/orbit_wars` paths replaced with dynamic `_ORBIT_WARS_ROOT` detection. Pattern:

```python
import os as _os
from pathlib import Path as _Path
_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", "")
if not _ORBIT_WARS_ROOT:
    _p = _Path(__file__).resolve().parent
    for _ in range(10):
        if (_p / "CLAUDE.md").exists():
            _ORBIT_WARS_ROOT = str(_p)
            break
        _p = _p.parent
    if not _ORBIT_WARS_ROOT:
        _ORBIT_WARS_ROOT = _os.getcwd()
```

- **231 files** fixed for path portability
- **125 files** re-ordered for `__future__` import compliance
- No hardcoded AFS paths remain (ACP infrastructure paths excluded from check)

## 3. Smoke Tests (4/4 passed)

| Test | Description | Result |
|------|-------------|--------|
| 1 | Environment creation & step | PASS |
| 2 | Minimal rollout (50 steps) | PASS |
| 3 | BC agent import | PASS |
| 4 | Policy forward pass | PASS |

## 4. Dependency Check

### Required (core)
- `torch>=2.0` → 2.9.1+cu128 ✓
- `numpy>=1.24` → installed ✓
- `kaggle-environments>=1.29` → installed ✓
- `pyyaml>=6.0` → installed ✓

### Optional
- `jax`, `jaxlib` — for experimental JAX PPO pipeline

## 5. Size Summary

| Component | Size |
|-----------|------|
| Core pack (source + checkpoints + git) | ~22 MB |
| Assets pack (trace data) | ~65 MB |
| **Total** | **~87 MB** |

## 6. Checkpoints Included

| Checkpoint | Size |
|------------|------|
| `checkpoints/bc/bc_best.pt` | 460 KB |
| `checkpoints/bc/bc_last.pt` | 368 KB |
| `checkpoints/bc_fixed/bc_best.pt` | 1.6 MB |
| `checkpoints/bc_fixed/bc_last.pt` | 1.6 MB |
| `checkpoints/orbit_wars_ppo/ckpt_last.pt` | 1.8 MB |
| `checkpoints/orbit_wars_ppo/ckpt_000025.pt` | 1.8 MB |
| `checkpoints/orbit_wars_ppo/ckpt_000050.pt` | 1.8 MB |

## 7. Integrity

- SHA256SUMS: 622 files checksummed
- MANIFEST_CORE.tsv: 616 entries
- MANIFEST_ASSETS.tsv: 6 entries
