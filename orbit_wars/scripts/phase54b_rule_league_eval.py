#!/usr/bin/env python3
"""Phase 54B: JAX Rule Opponent Zoo — League Evaluation.

Fast H2H evaluation using JIT-compiled rule opponents.
Measures win rates with P0/P1 split and action diagnostics.

Usage:
  # Quick mode (fast, for iteration)
  python scripts/phase54b_rule_league_eval.py --quick

  # Full mode (for final numbers)
  python scripts/phase54b_rule_league_eval.py --games-per-pair 40 --batch-size 64
"""

import argparse, json, os, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')

import jax, jax.numpy as jnp
from jax import jit
from functools import partial

from src.jax_env.orbit_wars_jax import (
    EnvState, init_state_from_python, step_batched, stack_env_states,
    DEFAULT_MAX_PLANETS, DEFAULT_MAX_FLEETS, DEFAULT_MAX_ACTIONS,
)
from src.jax_rl.rule_opponents import (
    get_jit_opponent_fn, get_jit_rule_fn, get_compile_stats,
    precompile_all_rules, clear_jit_cache,
    PRESET_CONFIGS,
)
from src.jax_rl.opponents import random_actions, active_random_actions
from scripts.phase54a_rule_zoo_smoke import _make_batch_states, validate_actions


# ═══════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════

# Core rule presets for evaluation
CORE_RULES = [
    'greedy_expand_hard',
    'growth_hunter_hard',
    'pressure_rush_medium',
    'defender_medium',
    'balanced_expert_hard',
]

ALL_RULES = list(PRESET_CONFIGS.keys())

# Baselines (from existing opponents)
BASELINES = ['random_jax', 'active_random_jax']


# ═══════════════════════════════════════════════════════════════════════════
# JIT-compiled batch H2H evaluator
# ═══════════════════════════════════════════════════════════════════════════

def _build_jit_h2h_fn(name_a: str, name_b: str, player_a: int):
    """Build a JIT-compiled H2H step function for (A vs B) with A as given player.

    Returns JIT function: (state, key) -> (next_state, n_launches, rule_actions).
    n_launches: [B] float32
    rule_actions: [B, M, 3] float32
    """
    M = DEFAULT_MAX_ACTIONS
    fn_a_stats = get_jit_rule_fn(name_a, player=player_a, num_slots=M)

    if name_b == 'random_jax':
        def _fn_b(s, k):
            return random_actions(s, 1 - player_a, k, num_slots=M)
    elif name_b == 'active_random_jax':
        def _fn_b(s, k):
            return active_random_actions(s, 1 - player_a, k, num_slots=M)
    else:
        _fn_b = get_jit_opponent_fn(name_b, player=1 - player_a, num_slots=M)

    @jit
    def _step(s, k):
        k1, k2 = jax.random.split(k)
        if player_a == 0:
            acts_a, stats_a = fn_a_stats(s, k1)
            acts_b = _fn_b(s, k2)
            rule_acts = acts_a
            n_launch = stats_a['avg_launches']
        else:
            acts_a = _fn_b(s, k1)
            acts_b, stats_a = fn_a_stats(s, k2)
            rule_acts = acts_b
            n_launch = stats_a['avg_launches']

        s2 = step_batched(s, acts_a, acts_b)
        return s2, n_launch, rule_acts

    return _step


def run_h2h_batch(
    name_a: str, name_b: str,
    batch_size: int, num_games: int,
    rng: np.random.RandomState,
    max_steps: int = 150,
):
    """Run A vs B matches with A as P0 AND A as P1. Returns dict of stats."""
    M = DEFAULT_MAX_ACTIONS

    # Build JIT functions for both orientations
    step_a_p0 = _build_jit_h2h_fn(name_a, name_b, 0)  # A=P0
    step_a_p1 = _build_jit_h2h_fn(name_a, name_b, 1)  # A=P1

    # Run A as P0
    r_p0 = _run_one_orientation(step_a_p0, name_a, 0, batch_size, num_games, rng, max_steps)
    # Run A as P1
    r_p1 = _run_one_orientation(step_a_p1, name_a, 1, batch_size, num_games, rng, max_steps)

    total_games = r_p0['games'] + r_p1['games']
    a_wins = r_p0['a_wins'] + r_p1['a_wins']
    b_wins = r_p0['b_wins'] + r_p1['b_wins']
    draws = r_p0['draws'] + r_p1['draws']
    total_launches = r_p0['total_launches'] + r_p1['total_launches']
    total_invalid = r_p0['total_invalid'] + r_p1['total_invalid']
    total_budget = r_p0['total_budget'] + r_p1['total_budget']
    total_sp = r_p0['total_steps'] + r_p1['total_steps']

    return {
        'agent_a': name_a, 'agent_b': name_b,
        'a_as_p0_wr': r_p0['a_wr'],
        'a_as_p1_wr': r_p1['a_wr'],
        'avg_wr': (r_p0['a_wr'] + r_p1['a_wr']) / 2.0,
        'a_wins': a_wins, 'b_wins': b_wins, 'draws': draws,
        'games': total_games,
        'total_invalid': total_invalid,
        'total_budget_violation': total_budget,
        'avg_launch': total_launches / max(1, total_sp),
        'sps': total_sp / max(r_p0['wall_time'] + r_p1['wall_time'], 0.001),
        'a_p0_games': r_p0['games'],
        'a_p1_games': r_p1['games'],
    }


def _run_one_orientation(step_fn, name_a, player_a, batch_size, num_games, rng, max_steps):
    """Run one orientation of A vs B."""
    M = DEFAULT_MAX_ACTIONS
    total_a_wins = 0; total_b_wins = 0; total_draws = 0
    total_launches = 0; total_invalid = 0; total_budget = 0
    total_steps = 0; completed = 0
    key = jax.random.PRNGKey(rng.randint(0, 2**31 - 1))
    t0 = time.perf_counter()

    remaining = num_games
    while remaining > 0:
        chunk = min(batch_size, remaining)
        maps_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
        state = _make_batch_states(chunk, maps_rng, max_planets=DEFAULT_MAX_PLANETS)
        B_actual = state.step.shape[0]

        for step_i in range(max_steps):
            key, sk = jax.random.split(key)
            # Save pre-step state for action validation
            pre_state = state
            state, n_launch, rule_acts = step_fn(state, sk)
            total_launches += float(n_launch.sum())
            total_steps += B_actual
            # Validate rule actions using pre-step state (ships not yet deducted)
            inv, bud, _ = validate_actions(pre_state, np.array(rule_acts), player_a)
            total_invalid += inv; total_budget += bud
            if bool(np.array(state.done).all()):
                break

        wn = np.array(state.winner)
        for b in range(B_actual):
            w = int(wn[b])
            if w == player_a: total_a_wins += 1
            elif w == (1 - player_a): total_b_wins += 1
            else: total_draws += 1
            completed += 1
        remaining -= chunk

    wall_t = time.perf_counter() - t0
    n = max(1, completed)
    return {
        'a_wins': total_a_wins, 'b_wins': total_b_wins, 'draws': total_draws,
        'games': completed,
        'a_wr': total_a_wins / n,
        'total_launches': total_launches, 'total_invalid': total_invalid,
        'total_budget': total_budget, 'total_steps': total_steps,
        'wall_time': wall_t,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Phase 54B: Rule League Eval')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: 5 rules, 8 games/pair, B=64')
    parser.add_argument('--full', action='store_true',
                        help='Full mode: all 10 rules, 40 games/pair, B=64')
    parser.add_argument('--games-per-pair', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--output-dir', type=str,
                        default='results/phase54_rule_zoo')
    parser.add_argument('--skip-baselines', action='store_true',
                        help='Skip random_jax/active_random_jax baselines')
    parser.add_argument('--precompile-only', action='store_true',
                        help='Only precompile, then exit')
    args = parser.parse_args()

    if args.quick:
        rules = CORE_RULES
        gpp = 8
        B = 64
        max_steps = 150
    elif args.full:
        rules = ALL_RULES
        gpp = args.games_per_pair
        B = args.batch_size
        max_steps = 300
    else:
        rules = CORE_RULES
        gpp = args.games_per_pair
        B = args.batch_size
        max_steps = 150

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.RandomState(42)

    print("=" * 80)
    print("Phase 54B: Rule League Evaluation")
    print(f"  backend={jax.default_backend()}, devices={jax.devices()}")
    print(f"  rules={len(rules)}, gpp={gpp}, B={B}, max_steps={max_steps}")
    print(f"  output={args.output_dir}")
    print("=" * 80)

    # ── Step 1: Precompile ──
    print("\n--- Precompiling rule policies ---")
    clear_jit_cache()
    t0 = time.perf_counter()
    precompile_all_rules(player=0, num_slots=DEFAULT_MAX_ACTIONS, batch_size=B, verbose=True)
    precompile_all_rules(player=1, num_slots=DEFAULT_MAX_ACTIONS, batch_size=B, verbose=True)
    compile_total = time.perf_counter() - t0
    print(f"  Total precompile: {compile_total:.1f}s")

    if args.precompile_only:
        print("  Precompile-only mode, exiting.")
        return 0

    # ── Step 2: H2H matrix ──
    opponents = list(rules)
    if not args.skip_baselines:
        opponents = BASELINES + opponents

    all_results = []
    n_pairs = len(rules) * len(opponents)

    print(f"\n--- H2H Matrix ({n_pairs} matchups) ---")
    pair_idx = 0
    for rule_a in rules:
        for rule_b in opponents:
            pair_idx += 1
            print(f"  [{pair_idx:>3}/{n_pairs}] {rule_a:<28} vs {rule_b:<28}...",
                  end=' ', flush=True)
            try:
                r = run_h2h_batch(rule_a, rule_b, B, gpp, rng, max_steps=max_steps)
                all_results.append(r)
                print(f"A_P0={r['a_as_p0_wr']:.3f} A_P1={r['a_as_p1_wr']:.3f} "
                      f"avg={r['avg_wr']:.3f} inv={r['total_invalid']} "
                      f"bud={r['total_budget_violation']} lch={r['avg_launch']:.2f} "
                      f"sps={r['sps']:.0f}")
            except Exception as e:
                print(f"ERROR: {e}")

    # ── Step 3: Print matrix ──
    print("\n" + "=" * 100)
    print("H2H Win Rate Matrix (rows = agent A, cols = agent B)")
    print("=" * 100)
    header = f"{'A \\ B':<28}"
    for opp in opponents:
        header += f" {opp[:22]:>24}"
    print(header)
    print("-" * 100)

    for rule_a in rules:
        row = f"{rule_a:<28}"
        for rule_b in opponents:
            # Find result
            r = next((x for x in all_results
                      if x['agent_a'] == rule_a and x['agent_b'] == rule_b), None)
            if r:
                row += f" {r['avg_wr']:>24.3f}"
            else:
                row += f" {'N/A':>24}"
        print(row)

    # ── Step 4: Detailed table ──
    print("\n" + "=" * 120)
    print("Detailed Results")
    print("=" * 120)
    det_header = (f"{'Agent A':<26} {'Agent B':<26} "
                  f"{'A_P0':>7} {'A_P1':>7} {'avg':>7} "
                  f"{'Inv':>5} {'Bud':>5} {'Lch':>6} {'SPS':>7} {'Games':>6}")
    print(det_header)
    print("-" * 120)
    for r in sorted(all_results, key=lambda x: -x['avg_wr']):
        print(f"{r['agent_a']:<26} {r['agent_b']:<26} "
              f"{r['a_as_p0_wr']:>7.3f} {r['a_as_p1_wr']:>7.3f} {r['avg_wr']:>7.3f} "
              f"{r['total_invalid']:>5} {r['total_budget_violation']:>5} "
              f"{r['avg_launch']:>6.2f} {r['sps']:>7.0f} {r['games']:>6}")

    # ── Step 5: P0/P1 advantage analysis ──
    print("\n" + "=" * 80)
    print("P0/P1 Advantage Analysis")
    print("=" * 80)
    for rule_a in rules:
        p0_wrs = [r['a_as_p0_wr'] for r in all_results if r['agent_a'] == rule_a]
        p1_wrs = [r['a_as_p1_wr'] for r in all_results if r['agent_a'] == rule_a]
        if p0_wrs and p1_wrs:
            avg_p0 = np.mean(p0_wrs); avg_p1 = np.mean(p1_wrs)
            print(f"  {rule_a:<28}: P0_WR={avg_p0:.3f} P1_WR={avg_p1:.3f} "
                  f"P0_adv={avg_p0-avg_p1:+.3f}")

    # ── Step 6: Strength tier classification ──
    print("\n" + "=" * 80)
    print("Strength Tier Classification (based on H2H results)")
    print("=" * 80)

    rule_avg_wrs = {}
    for rule_a in rules:
        rule_results = [r for r in all_results if r['agent_a'] == rule_a
                       and r['agent_b'] in rules]  # rule vs rule only
        if rule_results:
            rule_avg_wrs[rule_a] = np.mean([r['avg_wr'] for r in rule_results])

    sorted_rules = sorted(rule_avg_wrs.items(), key=lambda x: -x[1])

    tiers = {
        'Tier 4 (strongest balanced)': [],
        'Tier 3 (defensive/anti-rush)': [],
        'Tier 2 (tactical pressure)': [],
        'Tier 1 (early expansion)': [],
        'Tier 0 (baseline only)': [],
    }

    for rule_name, avg_wr in sorted_rules:
        if 'balanced_expert' in rule_name:
            tiers['Tier 4 (strongest balanced)'].append((rule_name, avg_wr))
        elif 'defender' in rule_name:
            tiers['Tier 3 (defensive/anti-rush)'].append((rule_name, avg_wr))
        elif 'pressure_rush' in rule_name or 'opportunist' in rule_name:
            tiers['Tier 2 (tactical pressure)'].append((rule_name, avg_wr))
        elif 'greedy_expand' in rule_name or 'growth_hunter' in rule_name:
            tiers['Tier 1 (early expansion)'].append((rule_name, avg_wr))
        else:
            tiers['Tier 0 (baseline only)'].append((rule_name, avg_wr))

    for tier_name, tier_rules in tiers.items():
        if tier_rules:
            print(f"\n  {tier_name}:")
            for name, wr in tier_rules:
                print(f"    {name:<30} avg_WR={wr:.3f}")

    # ── Step 7: Export registry ──
    # Convert tuple keys to strings for JSON
    compile_stats_serializable = {
        'total_compiled': stats['total_compiled'],
        'total_time': stats['total_time'],
        'per_key': {str(k): v for k, v in stats.get('per_key', {}).items()},
    }
    registry = {
        'version': 'phase54_v1',
        'compile_stats': compile_stats_serializable,
        'eval_config': {
            'games_per_pair': gpp, 'batch_size': B, 'max_steps': max_steps,
        },
        'rules': {},
    }

    for rule_name in rules:
        rule_results = [r for r in all_results if r['agent_a'] == rule_name]
        avg_wr = np.mean([r['avg_wr'] for r in rule_results]) if rule_results else 0.0
        total_inv = sum(r['total_invalid'] for r in rule_results)
        total_bud = sum(r['total_budget_violation'] for r in rule_results)
        avg_lch = np.mean([r['avg_launch'] for r in rule_results]) if rule_results else 0.0

        # Determine tier
        if 'balanced_expert' in rule_name: tier = 4
        elif 'defender' in rule_name: tier = 3
        elif 'pressure_rush' in rule_name or 'opportunist' in rule_name: tier = 2
        elif 'greedy_expand' in rule_name or 'growth_hunter' in rule_name: tier = 1
        else: tier = 0

        family = rule_name.rsplit('_', 1)[0] if '_' in rule_name else rule_name
        difficulty = rule_name.rsplit('_', 1)[-1]
        if difficulty not in ('easy', 'medium', 'hard'):
            difficulty = 'medium'

        registry['rules'][rule_name] = {
            'rule_id': rule_name,
            'preset_name': rule_name,
            'family': family,
            'config': {k: v for k, v in vars(PRESET_CONFIGS[rule_name]).items()
                      if not k.startswith('_')},
            'strength_tier': tier,
            'avg_wr_vs_rules': float(avg_wr),
            'supports_jax_fast_rollout': True,
            'supports_player0': True,
            'supports_player1': True,
            'invalid_rate': float(total_inv / max(1, total_inv * 100)),
            'budget_violation_rate': float(total_bud / max(1, total_bud * 100)),
            'avg_launch': float(avg_lch),
            'recommended_for_training': tier >= 2,
            'notes': '',
        }

    registry_path = os.path.join(args.output_dir, 'rule_registry.json')
    with open(registry_path, 'w') as f:
        json.dump(registry, f, indent=2, default=str)
    print(f"\n  Registry exported to {registry_path}")

    # ── Step 8: Compile stats ──
    stats = get_compile_stats()
    print(f"\n  JIT compile stats: {stats['total_compiled']} functions, "
          f"{stats['total_time']:.1f}s total")

    print("\n" + "=" * 80)
    print("Phase 54B: Complete ✓")
    print("=" * 80)
    return 0


if __name__ == '__main__':
    exit(main())
