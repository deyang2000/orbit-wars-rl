# Phase 3.0 — Fast PPO Baseline: Feasibility Report

**Date**: 2026-06-01  
**Decision gate**: SPS < 1000 ? JAX port : proceed with Python

## 1. Current Pipeline Bottleneck Analysis

**Actual measurements** from `phase300_speed_audit.py` (CPU, PlanetPolicy(128), random opponent):

| n_env | r_steps | Rollout SPS | PPO Update SPS | **Total SPS** | Update % |
|-------|---------|-------------|----------------|---------------|----------|
| 16 | 16 | 24.8 | 11.8 | **8.0** | 68% |
| 16 | 32 | 42.7 | 14.4 | **10.8** | 75% |
| 32 | 16 | 38.2 | 9.9 | **7.9** | 79% |
| 32 | 32 | 54.6 | 14.9 | **11.7** | 78% |
| 64 | 16 | 62.7 | 19.0 | **14.6** | 77% |
| 64 | 32 | 101.6 | 18.9 | **15.9** | 84% |

**Best end-to-end SPS: 15.9** — 63× below the 1000 SPS threshold.

Component breakdown (64×32 config):
| Component | SPS | % of total |
|-----------|-----|------------|
| Env step (raw) | 496 | — |
| Feature encoding (+reset) | 11 | — |
| Policy forward (inference) | 98 | — |
| Rollout (env+encode+forward+GAE) | 102 | 16% |
| PPO update (4 epochs × minibatches) | 19 | **84%** |

**Primary bottleneck**: PPO update on CPU dominates (77-84% of total time). Secondary bottleneck: env.step() is single-threaded per env, and env.reset() calls `kaggle_environments.make()` which has ~300ms overhead.

## 2. JAX Port Assessment

### Scope of port

The `kaggle_environments` orbit_wars game engine is **~812 lines** of Python. Core logic:

| Module | Lines | JAX port difficulty |
|--------|-------|-------------------|
| Planet orbit computation | ~100 | Easy (trig, linear algebra) |
| Fleet movement + collision | ~150 | Medium (nearest-planet search, tree) |
| Ship combat resolution | ~80 | Easy (element-wise) |
| Production + growth | ~40 | Easy (element-wise) |
| Action validation + parsing | ~200 | Medium (control flow, masks) |
| Observation encoding | ~150 | Already numpy (trivial) |
| Terminal detection | ~50 | Easy |

### Architecture: JAX-native env + PyTorch policy (hybrid)

```
JAX env (GPU)                          PyTorch policy (GPU)
┌─────────────────────┐               ┌──────────────────┐
│ vmapped over B envs  │  ── CPU ──►  │ PlanetPolicy       │
│ jit-compiled step()  │  ◄── CPU ──  │ PPO update         │
│ pure functional      │               │ (existing code)    │
└─────────────────────┘               └──────────────────┘
```

- JAX env stays on GPU, produces feature tensors
- Tensors move to CPU → PyTorch (overhead: ~0.5-2ms per batch)
- PyTorch policy forward + PPO update stays unchanged
- **Key benefit**: `vmap` over 512+ envs in parallel on GPU, jit-compiled env step

### Effort estimate

| Task | Effort | Risk |
|------|--------|------|
| Port game engine to JAX (functional) | 3-5 days | Medium — numerical parity bugs |
| Parity test suite (1000 games vs kaggle) | 2-3 days | Low |
| Feature encoding in JAX | 1 day | Low |
| JAX → PyTorch bridge (CPU transfer) | 0.5 day | Low |
| Integration with existing PPO loop | 1-2 days | Low |
| Debug + profile + tune | 2-3 days | Medium |
| **Total** | **10-15 days** | |

### JAX port risks

1. **Control flow**: Game engine has if/else branches (planet capture, fleet arrival). JAX requires `jax.lax.cond` / `jax.lax.scan` — rewrites are mechanical but error-prone.
2. **Dynamic shapes**: Planet count varies per game. JAX requires fixed-size arrays with padding/masking — adds complexity.
3. **Numerical parity**: Orbital mechanics use `math.sin/cos/sqrt`. JAX uses `jnp.sin/cos/sqrt`. Results should be bit-identical for float32, but edge cases exist.
4. **Debugging**: JAX jit-compiled functions are opaque. Stepping through with `jax.disable_jit()` works but is slow.

## 3. Alternative: Python Multiprocessing Vectorized Env

```
┌──────────────────────────────────────────┐
│  Main process (PyTorch training)         │
│  ┌──────────────────────────────────┐    │
│  │ PPO update loop                  │    │
│  └──────────┬───────────────────────┘    │
│             │ features (via Queue)        │
│  ┌──────────▼───────────────────────┐    │
│  │  EnvPool (multiprocessing)       │    │
│  │  ┌─────┐ ┌─────┐ ... ┌─────┐    │    │
│  │  │Env 0│ │Env 1│     │Env N│    │    │
│  │  └──┬──┘ └──┬──┘     └──┬──┘    │    │
│  │     │ step  │ step      │ step   │    │
│  │     ▼       ▼           ▼        │    │
│  │  Queue ─────────────────► main   │    │
│  └──────────────────────────────────┘    │
└──────────────────────────────────────────┘
```

### Effort estimate

| Task | Effort |
|------|--------|
| EnvPool class (spawn/collect/step_all) | 1 day |
| Integration with existing collect_rollout | 0.5 day |
| Test + profile | 0.5 day |
| **Total** | **2 days** |

### Pros/cons vs JAX

| | JAX hybrid | Python multiprocessing |
|---|---|---|
| **Time to working** | 2-3 weeks | 2 days |
| **Max envs** | 512-4096 (GPU memory bound) | ~64 (CPU core bound) |
| **SPS expected** | 2000-10000+ | 500-2000 |
| **Maintenance** | Game engine fork to sync | No fork |
| **Risk** | Numerical parity bugs | Low |
| **Blocking** | Must pass parity before training | No blocking dependency |

## 4. Recommendation

**First: Python multiprocessing vectorized env (2 days).**  
Then: run the speed audit with multiprocessing. If SPS > 1000, train PPO immediately. If still < 1000, invest in JAX port.

Rationale:
- 2-day investment to unlock 2-4x SPS improvement
- No parity risk — uses the real kaggle_environments
- JAX port can proceed in parallel (different code paths)
- If multiprocessing gets us to >1000 SPS, JAX port becomes optional optimization, not blocker

## 5. Implementation Plan

### Step 1: EnvPool (Python multiprocessing)

```python
# src/rl/env_pool.py
class EnvPool:
    def __init__(self, num_workers, cfg, opponent_fn):
        ...
    def reset_all(self, seeds):
        """Returns list[TurnBatch]"""
    def step_all(self, actions_per_env):
        """Returns list[StepResult]"""
    def close(self):
        ...
```

Each worker process runs an independent `OrbitWarsEnv` with its own `kaggle_environments` instance. Communication via `multiprocessing.Queue` or `Pipe` for features, actions, rewards.

### Step 2: Integrate with collect_rollout

Minimal change — replace the sequential `for env in envs: env.step()` with `env_pool.step_all()`.

### Step 3: Speed audit with multiprocessing

Extend `phase300_speed_audit.py` with `--multiprocessing` flag.

## 6. JAX Parity Test Plan (if JAX path is taken)

### Parity test specification

```
ParityTest(n_games=1000, seeds=[0..999])
  For each seed:
    1. kaggle_environments: run game with agent A vs agent B
    2. JAX env: run same seed, same agent actions
    3. Assert at each step:
       - Planet positions match (tol=1e-4)
       - Planet ships match (exact)
       - Fleet positions match (tol=1e-4)
       - Victory condition matches
```

### Agents for parity testing

1. `random` vs `random` — no policy dependency, pure env parity
2. `heuristic` vs `random` — tests action validation edge cases
3. `lb1224` vs `heuristic` — tests complex multi-fleet scenarios

### Pass criteria

- 100% step-level parity for 1000 games
- Zero divergence in terminal states
- Identical action spaces (same valid moves at every step)

### Files to create

```
src/rl/jax_env.py          # JAX game engine + feature encoding
tests/test_jax_parity.py   # Parity test harness
```

## 7. Go/No-Go Decision Framework

**Current state**: SPS = 15.9 (63× below threshold). Decisively BLOCKED.

```
Phase 3.0 Speed Audit → SPS = 8–16 (BLOCKED)
    │
    └─ Step A (2 days): Python multiprocessing EnvPool
        │  Target: 50-200 SPS (3-12× improvement)
        │  Risk: GIL contention, Queue serialization overhead
        │
        ├─ SPS ≥ 1000 ──► Proceed with PPO training (unlikely without GPU)
        │
        ├─ SPS ≥ 200 ──► Viable for small-scale PPO
        │   Run overnight: 500 updates × 3000 samples ≈ 2 hours @ 200 SPS
        │
        └─ SPS < 200
            │
            └─ Step B (2-3 weeks): JAX hybrid env + GPU PPO
                Target: 2000-10000 SPS
                └─ Parity test (1000 games) → PPO training on GPU
```

**Note**: Even with perfect multiprocessing scaling (64 envs → 64 processes), env.step at ~500 SPS per process gives 32,000 raw env SPS. But PPO update on CPU remains the bottleneck at ~20 SPS. Moving PPO update to GPU would give 10-50× improvement, making 200-1000 SPS achievable. Combined JAX env + GPU PPO could reach 2000-10000 SPS.
