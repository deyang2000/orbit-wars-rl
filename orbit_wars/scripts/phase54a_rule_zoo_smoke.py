#!/usr/bin/env python3
"""Phase 54A: Rule Zoo Smoke Test — JIT-compiled fast validation.

Tests each JAX rule opponent with batch rollouts through the actual JAX env.
Uses a single jit-compiled rollout function for speed.

Usage:
  python scripts/phase54a_rule_zoo_smoke.py [--batch-size 64] [--episodes 100]
"""

import argparse, os, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')

import jax, jax.numpy as jnp

from src.jax_env.orbit_wars_jax import (
    EnvState, init_state_from_python, step_batched, stack_env_states,
    DEFAULT_MAX_PLANETS, DEFAULT_MAX_FLEETS, DEFAULT_MAX_ACTIONS,
)
from src.jax_rl.rule_opponents import (
    get_rule_opponent_fn, get_rule_opponent_with_stats,
    PRESET_CONFIGS,
    DEFAULT_MAX_ACTIONS as RULE_DEFAULT_M,
)
from src.jax_rl.opponents import random_actions


# ═══════════════════════════════════════════════════════════════════════════
# Map generation (Python)
# ═══════════════════════════════════════════════════════════════════════════

def _generate_random_map(rng: np.random.RandomState, n_planets: int = 24):
    """Generate a random orbit_wars map."""
    from math import sqrt
    planets = []
    center_x, center_y = 50.0, 50.0
    sun_radius = 10.0
    rotation_limit = 50.0
    for i in range(n_planets):
        while True:
            x = rng.uniform(5, 95); y = rng.uniform(5, 95)
            dist = sqrt((x - center_x)**2 + (y - center_y)**2)
            if dist < sun_radius + 3: continue
            radius = rng.uniform(1.5, 5.5)
            if dist + radius < rotation_limit:
                production = rng.randint(1, 5)
            else:
                production = rng.randint(1, 5)
            ships = rng.randint(10, 60)
            break
        owner = 0 if i < 4 else (1 if i < 8 else -1)
        planets.append([i, owner, float(x), float(y), float(radius), float(ships), float(production)])
    # Mirror p0→p1 symmetry
    for j in range(4):
        planets[j+4][2] = 100.0 - planets[j][2]
        planets[j+4][3] = 100.0 - planets[j][3]
    return planets


def _make_batch_states(batch_size: int, rng: np.random.RandomState, max_planets: int = 48):
    states = []
    for b in range(batch_size):
        n_planets = rng.randint(20, 36)
        seed = rng.randint(0, 2**31 - 1)
        planets = _generate_random_map(np.random.RandomState(seed), n_planets=n_planets)
        st = init_state_from_python(
            planets_list=planets, fleets_list=[], step=0,
            angular_velocity=float(rng.uniform(0.025, 0.045)),
            episode_seed=seed,
            max_planets=max_planets, max_fleets=DEFAULT_MAX_FLEETS,
            max_ship_speed=6.0, episode_steps=300, batch_size=1,
        )
        states.append(st)
    return stack_env_states(states)


# ═══════════════════════════════════════════════════════════════════════════
# Single-step action validation (Python, post-JAX)
# ═══════════════════════════════════════════════════════════════════════════

def validate_actions(state: EnvState, actions_np: np.ndarray, player: int):
    """Returns (invalid_count, budget_violation_count, launch_count)."""
    B, M, _ = actions_np.shape
    planet_ships_np = np.array(state.planets_ships).copy()
    planet_owner_np = np.array(state.planets_owner)
    planet_ids_np = np.array(state.planets_id)
    total_invalid = 0
    total_budget = 0
    total_launches = 0
    for b in range(B):
        remaining = planet_ships_np[b].copy()
        for m in range(M):
            sid = int(actions_np[b, m, 0])
            ships = float(actions_np[b, m, 2])
            if sid < 0 or ships <= 0:
                continue
            pid_list = list(planet_ids_np[b])
            if sid not in pid_list:
                total_invalid += 1; continue
            pidx = pid_list.index(sid)
            if planet_owner_np[b, pidx] != player:
                total_invalid += 1; continue
            if ships > remaining[pidx] + 0.01:
                total_budget += 1
            remaining[pidx] -= ships
            total_launches += 1
    return total_invalid, total_budget, total_launches


def run_fast_batch_eval(
    rule_name: str, player: int, batch_size: int, num_games: int,
    rng: np.random.RandomState, max_steps: int = 150,
):
    """Fast batch evaluation: run all games in parallel, single-step at a time.
    Returns aggregate stats dict.
    """
    M = DEFAULT_MAX_ACTIONS
    rule_fn = get_rule_opponent_fn(rule_name, num_slots=M)

    games_remaining = num_games
    total_invalid = 0
    total_budget = 0
    total_launches_sum = 0
    total_steps_sum = 0
    wins = 0; losses = 0; draws = 0
    completed = 0
    t0 = time.perf_counter()

    key = jax.random.PRNGKey(rng.randint(0, 2**31 - 1))

    while games_remaining > 0:
        chunk = min(batch_size, games_remaining)
        maps_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
        state = _make_batch_states(chunk, maps_rng, max_planets=DEFAULT_MAX_PLANETS)
        B_actual = state.step.shape[0]

        for step_i in range(max_steps):
            key, k0, k1 = jax.random.split(key, 3)

            if player == 0:
                acts_p0 = rule_fn(state, 0, k0)
                acts_p1 = random_actions(state, 1, k1, num_slots=M)
                rule_acts = acts_p0
            else:
                acts_p0 = random_actions(state, 0, k0, num_slots=M)
                acts_p1 = rule_fn(state, 1, k1)
                rule_acts = acts_p1

            # Validate rule actions
            inv, bud, lch = validate_actions(state, np.array(rule_acts), player)
            total_invalid += inv
            total_budget += bud
            total_launches_sum += lch

            state = step_batched(state, acts_p0, acts_p1)
            total_steps_sum += B_actual

            # Check if all done
            if bool(np.array(state.done).all()):
                break

        # Record results
        winner_np = np.array(state.winner)
        for b in range(B_actual):
            w = int(winner_np[b])
            if w == player: wins += 1
            elif w == (1 - player): losses += 1
            else: draws += 1
            completed += 1

        games_remaining -= chunk

    wall_time = time.perf_counter() - t0
    n = max(1, completed)
    return {
        'rule': rule_name, 'player': player,
        'episodes': completed,
        'wins': wins, 'losses': losses, 'draws': draws,
        'wr': wins / n, 'lr': losses / n, 'dr': draws / n,
        'total_invalid': total_invalid,
        'total_budget': total_budget,
        'invalid_rate': total_invalid / max(1, total_steps_sum),
        'budget_violation_rate': total_budget / max(1, total_steps_sum),
        'avg_launches': total_launches_sum / max(1, total_steps_sum),
        'sps': total_steps_sum / max(wall_time, 0.001),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Phase 54A: Rule Zoo Smoke Test')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--episodes', type=int, default=40)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    B = 4 if args.quick else args.batch_size
    EP = 4 if args.quick else args.episodes
    rng = np.random.RandomState(42)

    PYTHON_BIN = os.environ.get('PYTHON_BIN', sys.executable)
    print("=" * 90)
    print(f"Phase 54A: JAX Rule Opponent Zoo — Smoke Test")
    print(f"  python={PYTHON_BIN}")
    print(f"  jax_devices={jax.devices()}")
    print(f"  batch_size={B}, episodes={EP}")
    print("=" * 90)

    rule_names = [
        'greedy_expand_easy', 'greedy_expand_medium', 'greedy_expand_hard',
        'growth_hunter_hard',
        'pressure_rush_medium', 'pressure_rush_hard',
        'defender_medium',
        'opportunist_hard',
        'balanced_expert_medium', 'balanced_expert_hard',
    ]

    # ── Part 1: Single-step shape & legality ──
    print("\n" + "=" * 90)
    print("Part 1: Single-step batch validation (shape, legality, env integration)")
    print("=" * 90)

    test_state = _make_batch_states(B, rng, max_planets=DEFAULT_MAX_PLANETS)
    key = jax.random.PRNGKey(42)

    all_ok = True
    for rule_name in rule_names:
        fn = get_rule_opponent_fn(rule_name, num_slots=DEFAULT_MAX_ACTIONS)
        for player in [0, 1]:
            k = jax.random.fold_in(key, (hash(rule_name) & 0x7FFFFFFF) + player * 100)
            actions = fn(test_state, player, k)
            inv, bud, lch = validate_actions(test_state, np.array(actions), player)
            ok = inv == 0 and bud == 0
            if not ok: all_ok = False
            print(f"  {rule_name:<30} P{player}: shape={actions.shape}, "
                  f"launches={lch}, {'OK' if ok else f'FAIL(inv={inv},bud={bud})'}")

    # Env integration
    print("\n  JAX env step_batched integration:")
    for rule_name in rule_names:
        fn = get_rule_opponent_fn(rule_name, num_slots=DEFAULT_MAX_ACTIONS)
        k = jax.random.PRNGKey(hash(rule_name) & 0x7FFFFFFF)
        try:
            ap0 = fn(test_state, 0, k)
            ap1 = fn(test_state, 1, jax.random.fold_in(k, 1))
            _ = step_batched(test_state, ap0, ap1)
            ok_s = "OK"
        except Exception as e:
            ok_s = f"FAIL: {e}"; all_ok = False
        print(f"    {rule_name}: {ok_s}")

    # ── Part 2: Full episode rollouts ──
    print("\n" + "=" * 90)
    print("Part 2: Full episode rollouts (rule vs random_jax)")
    print("=" * 90)

    all_results = []
    for rule_name in rule_names:
        for player in [0, 1]:
            print(f"  {rule_name} P{player}...", end=' ', flush=True)
            r = run_fast_batch_eval(rule_name, player, B, EP, rng, max_steps=150)
            all_results.append(r)
            ok = r['total_invalid'] == 0 and r['total_budget'] == 0
            if not ok: all_ok = False
            print(f"{'OK' if ok else 'FAIL'} inv={r['total_invalid']} bud={r['total_budget']} "
                  f"WR={r['wr']:.3f} lch={r['avg_launches']:.2f}/step sps={r['sps']:.0f}")

    # ── Summary Table ──
    print("\n" + "=" * 90)
    print(f"{'Rule':<28} {'P':>2} {'Eps':>5} {'W':>4} {'L':>4} {'D':>4} {'WR':>7} {'Inv':>5} {'Bud':>5} {'Lch':>6} {'SPS':>8}")
    print("-" * 90)
    for r in all_results:
        ok = r['total_invalid'] == 0 and r['total_budget'] == 0
        flag = " ✓" if ok else " ✗"
        print(f"{r['rule']:<28} {r['player']:>2} {r['episodes']:>5} {r['wins']:>4} {r['losses']:>4} "
              f"{r['draws']:>4} {r['wr']:>6.3f} {r['total_invalid']:>5} {r['total_budget']:>5} "
              f"{r['avg_launches']:>6.2f} {r['sps']:>8.0f}{flag}")

    # ── Gate ──
    print("-" * 90)
    gate_passed = True
    for r in all_results:
        if r['total_invalid'] > 0:
            print(f"  FAIL: {r['rule']} P{r['player']} {r['total_invalid']} invalid actions")
            gate_passed = False
        if r['total_budget'] > 0:
            print(f"  FAIL: {r['rule']} P{r['player']} {r['total_budget']} budget violations")
            gate_passed = False
        if r['avg_launches'] < 0.2 and 'defender' not in r['rule'] and 'easy' not in r['rule']:
            print(f"  WARN: {r['rule']} P{r['player']} low avg launches {r['avg_launches']:.3f}")

    if gate_passed and all_ok:
        print("✓ GATE PASSED: 0 invalid, 0 budget violations across all rule opponents")
    else:
        print("✗ GATE FAILED")

    # ── Part 3: Rule vs Rule quick H2H ──
    print("\n" + "=" * 90)
    print("Part 3: Quick rule-vs-rule H2H (P0/P1 split)")
    print("=" * 90)

    h2h_pairs = [
        ('greedy_expand_hard', 'greedy_expand_easy'),
        ('growth_hunter_hard', 'greedy_expand_medium'),
        ('pressure_rush_medium', 'greedy_expand_medium'),
        ('defender_medium', 'pressure_rush_medium'),
        ('balanced_expert_hard', 'greedy_expand_medium'),
        ('balanced_expert_hard', 'growth_hunter_hard'),
        ('balanced_expert_hard', 'defender_medium'),
        ('opportunist_hard', 'defender_medium'),
    ]

    for rule_a, rule_b in h2h_pairs:
        fn_a = get_rule_opponent_fn(rule_a, num_slots=DEFAULT_MAX_ACTIONS)
        fn_b = get_rule_opponent_fn(rule_b, num_slots=DEFAULT_MAX_ACTIONS)

        # A as P0
        state = _make_batch_states(B, rng, max_planets=DEFAULT_MAX_PLANETS)
        key = jax.random.PRNGKey(hash(rule_a + rule_b) & 0x7FFFFFFF)
        a_p0_wins = 0; b_p1_wins = 0; draws_ab = 0
        for _ in range(max(1, EP // B)):
            for step_i in range(150):
                key, k0, k1 = jax.random.split(key, 3)
                ap0 = fn_a(state, 0, k0); ap1 = fn_b(state, 1, k1)
                state = step_batched(state, ap0, ap1)
                if bool(np.array(state.done).all()): break
            wn = np.array(state.winner)
            a_p0_wins += int((wn == 0).sum())
            b_p1_wins += int((wn == 1).sum())
            draws_ab += int(((wn != 0) & (wn != 1)).sum())
            # Reset state for next chunk
            state = _make_batch_states(B, np.random.RandomState(999), max_planets=DEFAULT_MAX_PLANETS)

        # B as P0 (A as P1)
        state = _make_batch_states(B, rng, max_planets=DEFAULT_MAX_PLANETS)
        a_p1_wins = 0; b_p0_wins = 0; draws_ba = 0
        for _ in range(max(1, EP // B)):
            for step_i in range(150):
                key, k0, k1 = jax.random.split(key, 3)
                ap0 = fn_b(state, 0, k0); ap1 = fn_a(state, 1, k1)
                state = step_batched(state, ap0, ap1)
                if bool(np.array(state.done).all()): break
            wn = np.array(state.winner)
            b_p0_wins += int((wn == 0).sum())
            a_p1_wins += int((wn == 1).sum())
            draws_ba += int(((wn != 0) & (wn != 1)).sum())
            state = _make_batch_states(B, np.random.RandomState(999), max_planets=DEFAULT_MAX_PLANETS)

        total_g = a_p0_wins + b_p1_wins + draws_ab + a_p1_wins + b_p0_wins + draws_ba
        a_p0_wr = a_p0_wins / max(1, a_p0_wins + b_p1_wins + draws_ab)
        a_p1_wr = a_p1_wins / max(1, a_p1_wins + b_p0_wins + draws_ba)

        print(f"  {rule_a:<25} vs {rule_b:<25}: "
              f"A_P0={a_p0_wr:.3f} A_P1={a_p1_wr:.3f} avg={(a_p0_wr+a_p1_wr)/2:.3f} n={total_g}")

    print("\n" + "=" * 90)
    if gate_passed and all_ok:
        print("Phase 54A: ALL GATES PASSED ✓")
    else:
        print("Phase 54A: GATES FAILED ✗")
    print("=" * 90)
    return 0 if (gate_passed and all_ok) else 1


if __name__ == '__main__':
    exit(main())
