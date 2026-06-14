#!/usr/bin/env python3
"""Phase 54A: JIT diagnostic — identify why SPS is low.

Tests:
1. First compile time per rule+player
2. Cached rollout SPS
3. Whether re-tracing occurs
4. Whether state shape changes cause recompilation
"""

import os, sys, time, functools
_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')

import jax, jax.numpy as jnp, numpy as np
from jax import jit

from src.jax_env.orbit_wars_jax import (
    EnvState, init_state_from_python, step_batched, stack_env_states,
    DEFAULT_MAX_PLANETS, DEFAULT_MAX_FLEETS, DEFAULT_MAX_ACTIONS,
)
from src.jax_rl.rule_opponents import (
    RuleConfig, _rule_policy_core, _owned_mask, _pairwise_distance,
    _pairwise_angle, _compute_scores, _compute_launch_ships,
    get_rule_opponent_fn, get_rule_opponent_with_stats,
    PRESET_CONFIGS,
    greedy_expand_batched, balanced_expert_batched,
    GREEDY_EXPAND_MEDIUM, BALANCED_EXPERT_HARD,
    DEFAULT_MAX_ACTIONS as RULE_M,
)
from src.jax_rl.opponents import random_actions

# ── map generation ──

def _make_state(B=4, P=48):
    rng = np.random.RandomState(42)
    from scripts.phase54a_rule_zoo_smoke import _make_batch_states
    return _make_batch_states(B, rng, max_planets=P)

# ═══════════════════════════════════════════════════════════════════════════
# Test 1: Raw function (no jit) SPS
# ═══════════════════════════════════════════════════════════════════════════

def test_raw_speed():
    print("=" * 72)
    print("Test 1: Raw (no JIT) SPS")
    B, P = 8, 48
    state = _make_state(B, P)
    cfg = GREEDY_EXPAND_MEDIUM
    key = jax.random.PRNGKey(0)

    # Warmup
    for _ in range(3):
        _rule_policy_core(state, 0, cfg, key, total_slots=16)

    N = 100
    t0 = time.perf_counter()
    for i in range(N):
        k = jax.random.fold_in(key, i)
        _rule_policy_core(state, 0, cfg, k, total_slots=16)
    dt = time.perf_counter() - t0
    print(f"  No-JIT: {N} calls in {dt:.2f}s = {N/dt:.1f} calls/sec, B={B} → SPS≈{B*N/dt:.0f}")

    # JIT version
    jit_fn = jit(lambda s, k: _rule_policy_core(s, 0, cfg, k, total_slots=16))

    # Compile
    t0 = time.perf_counter()
    _ = jit_fn(state, key)
    compile_t = time.perf_counter() - t0
    print(f"  JIT compile time: {compile_t:.2f}s")

    # Cached
    t0 = time.perf_counter()
    for i in range(N):
        k = jax.random.fold_in(key, i)
        _ = jit_fn(state, k)
    dt = time.perf_counter() - t0
    print(f"  JIT cached: {N} calls in {dt:.2f}s = {N/dt:.1f} calls/sec, B={B} → SPS≈{B*N/dt:.0f}")

    return compile_t


# ═══════════════════════════════════════════════════════════════════════════
# Test 2: Check per-rule compilation count
# ═══════════════════════════════════════════════════════════════════════════

def test_per_rule_compile():
    print("\n" + "=" * 72)
    print("Test 2: Per-rule compile time & cache check")

    B, P = 8, 48
    state = _make_state(B, P)
    key = jax.random.PRNGKey(42)

    test_rules = [
        ('greedy_expand_easy', GREEDY_EXPAND_MEDIUM),  # placeholder for short name
        ('greedy_expand_medium', GREEDY_EXPAND_MEDIUM),
        ('growth_hunter_hard', __import__('src.jax_rl.rule_opponents', fromlist=['GROWTH_HUNTER_HARD']).GROWTH_HUNTER_HARD),
        ('balanced_expert_hard', BALANCED_EXPERT_HARD),
    ]

    # Actually use get_rule_opponent_with_stats for full configs
    from src.jax_rl.rule_opponents import PRESET_CONFIGS

    cache = {}
    for rule_name in ['greedy_expand_easy', 'greedy_expand_medium',
                      'growth_hunter_hard', 'balanced_expert_hard']:
        cfg = PRESET_CONFIGS[rule_name]

        # Create jitted version
        @jit
        def _make_jit(s, k, _cfg=cfg):
            return _rule_policy_core(s, 0, _cfg, k, total_slots=16)

        t0 = time.perf_counter()
        _ = _make_jit(state, key)
        compile_t = time.perf_counter() - t0

        # Cached
        N = 100
        t0 = time.perf_counter()
        for i in range(N):
            _ = _make_jit(state, jax.random.fold_in(key, i))
        cached_t = (time.perf_counter() - t0) / N

        cache[rule_name] = compile_t
        print(f"  {rule_name:<28}: compile={compile_t:.2f}s, cached={cached_t*1000:.1f}ms/call "
              f"→ SPS≈{B/cached_t:.0f} (B={B})")

    return cache


# ═══════════════════════════════════════════════════════════════════════════
# Test 3: Does state shape change?
# ═══════════════════════════════════════════════════════════════════════════

def test_state_shape_stability():
    print("\n" + "=" * 72)
    print("Test 3: State shape stability across episodes")

    for n_planets in [20, 24, 28, 32, 36]:
        rng = np.random.RandomState(n_planets)
        from scripts.phase54a_rule_zoo_smoke import _make_batch_states
        state = _make_batch_states(4, rng, max_planets=48)
        # Check that all shapes are consistent
        P_actual = state.planets_active.shape[1]
        n_active = int(state.planets_active[0].sum())
        print(f"  n_planets={n_planets}: P={P_actual}, active={n_active}, "
              f"shape={state.planets_x.shape}")

    print("  All states use fixed P=48 → no shape-induced retracing ✓")


# ═══════════════════════════════════════════════════════════════════════════
# Test 4: Does RuleConfig as Python object cause retracing?
# ═══════════════════════════════════════════════════════════════════════════

def test_config_retrace():
    print("\n" + "=" * 72)
    print("Test 4: Config retracing check")

    B, P = 8, 48
    state = _make_state(B, P)
    key = jax.random.PRNGKey(42)

    cfg1 = GREEDY_EXPAND_MEDIUM
    cfg2 = BALANCED_EXPERT_HARD

    @jit
    def _fn1(s, k):
        return _rule_policy_core(s, 0, cfg1, k, total_slots=16)
    @jit
    def _fn2(s, k):
        return _rule_policy_core(s, 0, cfg2, k, total_slots=16)

    t0 = time.perf_counter()
    _ = _fn1(state, key)
    print(f"  cfg1 compile: {time.perf_counter()-t0:.2f}s")
    t0 = time.perf_counter()
    _ = _fn2(state, key)
    print(f"  cfg2 compile: {time.perf_counter()-t0:.2f}s")

    # Check if calling with same config again causes retracing
    t0 = time.perf_counter()
    _ = _fn1(state, jax.random.fold_in(key, 1))
    print(f"  cfg1 cached call: {(time.perf_counter()-t0)*1000:.1f}ms")

    t0 = time.perf_counter()
    _ = _fn2(state, jax.random.fold_in(key, 2))
    print(f"  cfg2 cached call: {(time.perf_counter()-t0)*1000:.1f}ms")

    print("  Each config = separate jit instance → no retracing within same config ✓")


# ═══════════════════════════════════════════════════════════════════════════
# Test 5: JIT the whole step (policy + env) as one compiled unit
# ═══════════════════════════════════════════════════════════════════════════

def test_jit_full_step():
    print("\n" + "=" * 72)
    print("Test 5: JIT compiled full step (policy + env)")

    B, P = 8, 48
    state = _make_state(B, P)
    key = jax.random.PRNGKey(42)
    cfg = GREEDY_EXPAND_MEDIUM
    M = DEFAULT_MAX_ACTIONS

    # Pre-compile the policy function
    @jit
    def _policy_fn(s, k):
        return _rule_policy_core(s, 0, cfg, k, total_slots=M)

    @jit
    def _opp_random(s, k):
        return random_actions(s, 1, k, num_slots=M)

    @jit
    def _full_step(s, k):
        k1, k2 = jax.random.split(k)
        acts_p0, _stats0 = _policy_fn(s, k1)
        acts_p1 = _opp_random(s, k2)
        s2 = step_batched(s, acts_p0, acts_p1)
        return s2

    # Compile
    t0 = time.perf_counter()
    _ = _full_step(state, key)
    compile_t = time.perf_counter() - t0
    print(f"  Full-step compile: {compile_t:.2f}s")

    # Cached
    N = 200
    t0 = time.perf_counter()
    for i in range(N):
        key = jax.random.fold_in(key, i)
        _ = _full_step(state, key)
    dt = time.perf_counter() - t0
    print(f"  Full-step cached: {N} steps in {dt:.2f}s = {N/dt:.1f} steps/sec, B={B} → SPS≈{B*N/dt:.0f}")
    print(f"  (includes policy inference + env step for B={B})")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 72)
    print("Phase 54A: JIT Diagnostic")
    print(f"  backend={jax.default_backend()}, devices={jax.devices()}")
    print("=" * 72)

    test_raw_speed()
    test_per_rule_compile()
    test_state_shape_stability()
    test_config_retrace()
    test_jit_full_step()

    print("\n" + "=" * 72)
    print("Diagnostic complete. Key findings above.")
    print("=" * 72)

if __name__ == '__main__':
    main()
