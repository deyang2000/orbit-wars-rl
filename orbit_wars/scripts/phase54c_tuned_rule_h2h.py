#!/usr/bin/env python3
"""Phase 54C: Tuned Rule H2H Confirmation.

Validates that hardened variants are actually stronger than originals.
Compares tuned variants vs Gen1, Gen2-original, and baselines.
"""

import json, os, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')

import jax
from src.jax_rl.rule_opponents import (
    get_jit_opponent_fn, precompile_all_rules, clear_jit_cache, PRESET_CONFIGS,
)
from scripts.phase54b_rule_league_eval import run_h2h_batch

TUNED_VARIANTS = [
    'community_snipe_aggressive',
    'community_snipe_multisource',
    'balanced_expert_aggressive',
    'pressure_rush_hard_v2',
    'defense_counter_aggressive',
    'tactical_expand_fast',
    'commitment_aware_less_conservative',
]

GEN1_TOP = [
    'greedy_expand_hard', 'balanced_expert_hard',
    'pressure_rush_medium', 'opportunist_hard',
]

GEN2_ORIG = [
    'community_snipe_hard', 'community_balanced_v2_hard',
    'community_defense_counter_hard',
]

BASELINES = ['random_jax', 'active_random_jax']

# Pairings: each tuned variant vs its origin + all baselines + random gen1
PAIRINGS = []
for tv in TUNED_VARIANTS:
    # Find its origin
    if tv.startswith('community_snipe'):
        origin = 'community_snipe_hard'
    elif tv.startswith('balanced_expert'):
        origin = 'balanced_expert_hard'
    elif tv.startswith('pressure_rush'):
        origin = 'pressure_rush_medium'
    elif tv.startswith('defense_counter'):
        origin = 'community_defense_counter_hard'
    elif tv.startswith('tactical_expand'):
        origin = 'community_tactical_expand_hard'
    elif tv.startswith('commitment_aware'):
        origin = 'community_commitment_aware_hard'
    else:
        origin = 'greedy_expand_hard'

    # vs baselines
    for b in BASELINES:
        PAIRINGS.append((tv, b))
    # vs its origin
    PAIRINGS.append((tv, origin))
    # vs one random Gen1
    import random; random.seed(42)
    g1 = random.choice(GEN1_TOP)
    PAIRINGS.append((tv, g1))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--gpp', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    GPP = 4 if args.quick else args.gpp
    B = 4 if args.quick else args.batch_size
    rng = np.random.RandomState(42)

    print("=" * 90)
    print("Phase 54C: Tuned Rule H2H Confirmation")
    print(f"  tuned_variants={len(TUNED_VARIANTS)}, pairings={len(PAIRINGS)}")
    print(f"  gpp={GPP}, B={B}")
    print("=" * 90)

    # Precompile
    print("\nPrecompiling...")
    clear_jit_cache()
    t0 = time.perf_counter()
    all_names = set()
    for a, b in PAIRINGS:
        all_names.add(a); all_names.add(b)
    for n in all_names:
        if n not in BASELINES:
            get_jit_opponent_fn(n, player=0, num_slots=16)
            get_jit_opponent_fn(n, player=1, num_slots=16)
    print(f"  {len(all_names)} agents compiled in {time.perf_counter()-t0:.1f}s")

    results = []
    for i, (a, b) in enumerate(PAIRINGS):
        print(f"  [{i+1:>2}/{len(PAIRINGS)}] {a:<38} vs {b:<28}...", end=' ', flush=True)
        try:
            r = run_h2h_batch(a, b, B, GPP, rng, max_steps=150)
            results.append(r)
            print(f"A_P0={r['a_as_p0_wr']:.3f} A_P1={r['a_as_p1_wr']:.3f} "
                  f"avg={r['avg_wr']:.3f} inv={r['total_invalid']} "
                  f"bud={r['total_budget_violation']} lch={r['avg_launch']:.2f}")
        except Exception as e:
            print(f"ERROR: {e}")

    # Compare tuned vs origin
    print("\n" + "=" * 90)
    print("Tuned vs Origin Comparison")
    print("=" * 90)
    for tv in TUNED_VARIANTS:
        if tv.startswith('community_snipe'):
            origin = 'community_snipe_hard'
        elif tv.startswith('balanced_expert'):
            origin = 'balanced_expert_hard'
        elif tv.startswith('pressure_rush'):
            origin = 'pressure_rush_medium'
        elif tv.startswith('defense_counter'):
            origin = 'community_defense_counter_hard'
        elif tv.startswith('tactical_expand'):
            origin = 'community_tactical_expand_hard'
        else:
            origin = 'community_commitment_aware_hard'

        r = next((x for x in results if x['agent_a'] == tv and x['agent_b'] == origin), None)
        if r:
            improvement = r['avg_wr'] - 0.0  # origin would get 0 avg vs itself
            print(f"  {tv:<38} vs {origin:<38}: tuned_WR={r['avg_wr']:.3f} "
                  f"P0={r['a_as_p0_wr']:.3f} P1={r['a_as_p1_wr']:.3f} "
                  f"lch={r['avg_launch']:.2f} {'↑IMPROVED' if r['avg_wr'] > 0 else '~same'}")

    # Avg WR per tuned variant
    print("\n" + "=" * 90)
    print("Average WR Summary")
    print("=" * 90)
    for tv in TUNED_VARIANTS:
        tv_results = [r for r in results if r['agent_a'] == tv]
        if tv_results:
            avg_wr = np.mean([r['avg_wr'] for r in tv_results])
            avg_p0 = np.mean([r['a_as_p0_wr'] for r in tv_results])
            avg_p1 = np.mean([r['a_as_p1_wr'] for r in tv_results])
            worst = min(r['avg_wr'] for r in tv_results)
            avg_l = np.mean([r['avg_launch'] for r in tv_results])
            inv = sum(r['total_invalid'] for r in tv_results)
            bud = sum(r['total_budget_violation'] for r in tv_results)
            ok = "✓" if inv == 0 and bud == 0 else "✗"
            print(f"  {tv:<38}: avg={avg_wr:.3f} P0={avg_p0:.3f} P1={avg_p1:.3f} "
                  f"worst={worst:.3f} lch={avg_l:.2f} inv={inv} bud={bud} {ok}")

    # Export
    os.makedirs('results/phase54_rule_zoo', exist_ok=True)
    clean = []
    for r in results:
        clean.append({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                      for k, v in r.items()})
    with open('results/phase54_rule_zoo/tuned_h2h_results.json', 'w') as f:
        json.dump(clean, f, indent=2)
    print(f"\nExported to results/phase54_rule_zoo/tuned_h2h_results.json")


if __name__ == '__main__':
    main()
