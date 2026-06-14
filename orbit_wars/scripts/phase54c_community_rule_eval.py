#!/usr/bin/env python3
"""Phase 54C: Community-Inspired Gen2 Rule Agents — Quick H2H Eval.

Compares Gen2 community-inspired agents against Gen1 counterparts and baselines.
Uses JIT-compiled fast evaluation (same infrastructure as Phase 54B).
"""

import argparse, json, os, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')

import jax, jax.numpy as jnp
from src.jax_env.orbit_wars_jax import DEFAULT_MAX_ACTIONS
from src.jax_rl.rule_opponents import (
    get_jit_opponent_fn, get_jit_rule_fn, precompile_all_rules,
    get_compile_stats, clear_jit_cache, PRESET_CONFIGS,
)
from scripts.phase54a_rule_zoo_smoke import _make_batch_states, validate_actions
from scripts.phase54b_rule_league_eval import run_h2h_batch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--gpp', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()

    gpp = 4 if args.quick else args.gpp
    B = 8 if args.quick else args.batch_size
    max_steps = 150

    rng = np.random.RandomState(42)

    # P0 Gen2 agents to test
    gen2_p0 = [
        'community_tactical_expand_hard',
        'community_snipe_hard',
        'community_defense_counter_hard',
    ]

    # Gen1 comparison targets
    gen1_targets = [
        'greedy_expand_hard',
        'balanced_expert_hard',
        'pressure_rush_medium',
        'defender_medium',
        'opportunist_hard',
    ]

    baselines = ['random_jax', 'active_random_jax']

    opponents = baselines + gen1_targets

    print("=" * 90)
    print("Phase 54C: Community-Inspired Gen2 Rule Agents — Quick H2H")
    print(f"  backend={jax.default_backend()}, devices={jax.devices()}")
    print(f"  Gen2 agents: {gen2_p0}")
    print(f"  gpp={gpp}, B={B}, max_steps={max_steps}")
    print("=" * 90)

    # Precompile
    print("\n--- Precompiling ---")
    clear_jit_cache()
    t0 = time.perf_counter()
    precompile_all_rules(player=0, num_slots=16, batch_size=B, verbose=False)
    precompile_all_rules(player=1, num_slots=16, batch_size=B, verbose=False)
    print(f"  Precompile done in {time.perf_counter()-t0:.1f}s")

    # H2H matrix: Gen2 vs (baselines + Gen1)
    all_results = []
    n_pairs = len(gen2_p0) * len(opponents)

    print(f"\n--- H2H: {n_pairs} matchups ---")
    for i, rule_a in enumerate(gen2_p0):
        for rule_b in opponents:
            idx = i * len(opponents) + opponents.index(rule_b) + 1
            print(f"  [{idx:>2}/{n_pairs}] {rule_a:<38} vs {rule_b:<28}...",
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

    # Also add Gen2 vs Gen2
    print()
    for i, rule_a in enumerate(gen2_p0):
        for j, rule_b in enumerate(gen2_p0):
            if i >= j: continue
            print(f"  [{n_pairs+1:>2}/{n_pairs+3}] {rule_a:<38} vs {rule_b:<28}...",
                  end=' ', flush=True)
            try:
                r = run_h2h_batch(rule_a, rule_b, B, gpp, rng, max_steps=max_steps)
                all_results.append(r)
                print(f"A_P0={r['a_as_p0_wr']:.3f} A_P1={r['a_as_p1_wr']:.3f} "
                      f"avg={r['avg_wr']:.3f} inv={r['total_invalid']} "
                      f"bud={r['total_budget_violation']}")
            except Exception as e:
                print(f"ERROR: {e}")

    # Print matrix
    print("\n" + "=" * 110)
    print("H2H Win Rate Matrix: Gen2 (rows) vs Opponents (cols)")
    print("=" * 110)
    header = f"{'Gen2 Agent':<38}"
    for opp in opponents:
        header += f" {opp[:18]:>20}"
    print(header)
    print("-" * 110)

    for rule_a in gen2_p0:
        row = f"{rule_a:<38}"
        for rule_b in opponents:
            r = next((x for x in all_results
                      if x['agent_a'] == rule_a and x['agent_b'] == rule_b), None)
            if r:
                row += f" {r['avg_wr']:>20.3f}"
            else:
                row += f" {'N/A':>20}"
        print(row)

    # Detailed table
    print("\n" + "=" * 130)
    print("Detailed Results (sorted by avg WR)")
    print("=" * 130)
    det_hdr = f"{'Gen2 Agent A':<38} {'Opponent B':<28} {'A_P0':>7} {'A_P1':>7} {'avg':>7} {'Inv':>5} {'Bud':>5} {'Lch':>6} {'SPS':>7} {'Games':>6}"
    print(det_hdr)
    print("-" * 130)
    for r in sorted(all_results, key=lambda x: -x['avg_wr']):
        print(f"{r['agent_a']:<38} {r['agent_b']:<28} "
              f"{r['a_as_p0_wr']:>7.3f} {r['a_as_p1_wr']:>7.3f} {r['avg_wr']:>7.3f} "
              f"{r['total_invalid']:>5} {r['total_budget_violation']:>5} "
              f"{r['avg_launch']:>6.2f} {r['sps']:>7.0f} {r['games']:>6}")

    # P0/P1 analysis
    print("\n" + "=" * 90)
    print("Gen2 P0/P1 Advantage")
    print("=" * 90)
    for rule_a in gen2_p0:
        p0_wrs = [r['a_as_p0_wr'] for r in all_results if r['agent_a'] == rule_a
                 and r['agent_b'] in opponents]
        p1_wrs = [r['a_as_p1_wr'] for r in all_results if r['agent_a'] == rule_a
                 and r['agent_b'] in opponents]
        if p0_wrs and p1_wrs:
            avg_p0, avg_p1 = np.mean(p0_wrs), np.mean(p1_wrs)
            print(f"  {rule_a:<38}: P0={avg_p0:.3f} P1={avg_p1:.3f} adv={avg_p0-avg_p1:+.3f}")

    # Gen2 vs Gen1 comparison
    print("\n" + "=" * 90)
    print("Gen2 vs Gen1 Strength Comparison")
    print("=" * 90)
    gen2_vs_gen1 = {}
    for rule_a in gen2_p0:
        gen1_results = [r for r in all_results if r['agent_a'] == rule_a
                       and r['agent_b'] in gen1_targets]
        if gen1_results:
            avg_wr = np.mean([r['avg_wr'] for r in gen1_results])
            gen2_vs_gen1[rule_a] = avg_wr
            print(f"  {rule_a:<38}: avg_vs_gen1={avg_wr:.3f}")

    # Gen1 baselines for comparison
    gen1_vs_gen1 = {}
    for rule_a in gen1_targets[:3]:
        gen1_r = [r for r in all_results if r['agent_a'] == rule_a
                 and r['agent_b'] in gen1_targets]
        # Need fresh gen1 vs gen1 data; approximate from Phase54B results
        gen1_vs_gen1[rule_a] = None

    print("\n" + "=" * 90)
    stats = get_compile_stats()
    print(f"JIT stats: {stats['total_compiled']} compiled, {stats['total_time']:.1f}s")
    print("Phase 54C Quick Eval: Complete ✓")
    print("=" * 90)

    # Export results
    out = {
        'phase': '54C',
        'gen2_agents': gen2_p0,
        'gen2_vs_gen1': gen2_vs_gen1,
        'results': [{k: str(v) if isinstance(v, (np.floating, np.integer)) else v
                     for k, v in r.items()} for r in all_results],
    }
    os.makedirs('results/phase54_rule_zoo', exist_ok=True)
    with open('results/phase54_rule_zoo/gen2_quick_eval.json', 'w') as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Results exported to results/phase54_rule_zoo/gen2_quick_eval.json")


if __name__ == '__main__':
    main()
