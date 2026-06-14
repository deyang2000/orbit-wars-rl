#!/usr/bin/env python3
"""Phase 54C: Parameter Sweep for Rule Opponent Strengthening.

Grid-search key parameters for top Gen1+Gen2 rules, rank by H2H performance.

Stages:
  A: coarse grid (4 values/param, ~256 configs/rule) → top 20
  B: medium grid on top 20 → top 5
  C: H2H confirm on top 5

Output: results/phase54_rule_zoo/param_sweep_results.jsonl
"""

import argparse, copy, itertools, json, os, sys, time
import numpy as np
from dataclasses import asdict

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')

import jax
from src.jax_rl.rule_opponents import (
    RuleConfig, get_jit_opponent_fn, get_jit_rule_fn,
    precompile_all_rules, clear_jit_cache, PRESET_CONFIGS,
    _resolve_rule_name, RULE_REGISTRY,
)
from scripts.phase54b_rule_league_eval import run_h2h_batch


# ═══════════════════════════════════════════════════════════════════════════
# Sweep Config
# ═══════════════════════════════════════════════════════════════════════════

# Stage A: Coarse grid (4 values each)
STAGE_A_GRID = {
    'aggression': [0.2, 0.4, 0.6, 0.8],
    'reserve_frac': [0.08, 0.15, 0.25, 0.35],
    'send_margin': [1.0, 2.0, 3.0, 5.0],
    'max_launches': [4, 6, 8, 10],
    'snipe_bonus_weight': [0.5, 1.0, 2.0, 3.0],
    'elimination_bonus_weight': [0.0, 0.3, 0.6, 1.0],
    'counter_attack_bonus': [0.0, 0.3, 0.6, 1.0],
    'launch_safety_weight': [0.0, 0.15, 0.3, 0.5],
    'growth_weight': [0.8, 1.5, 3.0, 5.0],
    'stochastic_temperature': [0.0, 0.1, 0.2, 0.3],
}

# For "base configs" — we vary key params while keeping others at base
STAGE_A_KEY_PARAMS = [
    'aggression', 'reserve_frac', 'send_margin', 'max_launches',
    'snipe_bonus_weight',
]

# Full combo: for each base rule, sample n_combos random combinations
# We don't do full Cartesian (4^10 = 1M) — random sample instead
N_SAMPLES_PER_RULE = 60

# Opponents for quick eval
EVAL_OPPONENTS = [
    'random_jax', 'active_random_jax',
    'greedy_expand_hard', 'balanced_expert_hard',
    'pressure_rush_medium',
    'community_snipe_hard',
]


# ═══════════════════════════════════════════════════════════════════════════

def sample_configs(base_name: str, n_samples: int, rng: np.random.RandomState):
    """Generate n_samples variant configs derived from base preset."""
    base_cfg = PRESET_CONFIGS[base_name]
    base_dict = {k: v for k, v in vars(base_cfg).items()
                 if not k.startswith('_') and k in STAGE_A_GRID}

    configs = []
    for i in range(n_samples):
        new_dict = copy.deepcopy(base_dict)
        # Randomly vary 2-4 params
        n_vary = rng.randint(2, 5)
        vary_keys = rng.choice(list(STAGE_A_GRID.keys()), size=n_vary, replace=False)
        for k in vary_keys:
            choices = STAGE_A_GRID[k]
            new_dict[k] = choices[rng.randint(0, len(choices))]

        cfg = RuleConfig(**{k: v for k, v in new_dict.items()
                           if k in vars(RuleConfig()).keys()})
        config_id = f"{base_name}_sweep_{i:03d}"
        configs.append((config_id, cfg, new_dict))

    return configs


def eval_one_config(config_id: str, base_name: str, cfg: RuleConfig, params_dict: dict,
                    batch_size: int, gpp: int, rng: np.random.RandomState):
    """Evaluate one config against all opponents. Returns result dict."""
    M = 16

    # Build a custom opponent function with this config
    rule_key = _resolve_rule_name(base_name)
    base_fn = RULE_REGISTRY[rule_key]

    @jax.jit
    def _custom_fn_p0(state, key):
        return base_fn(state, 0, key, config=cfg, total_slots=M)
    @jax.jit
    def _custom_fn_p1(state, key):
        return base_fn(state, 1, key, config=cfg, total_slots=M)

    # Wrap as opponent functions
    def opponent_fn_p0(state, key):
        actions, _ = _custom_fn_p0(state, key)
        return actions
    def opponent_fn_p1(state, key):
        actions, _ = _custom_fn_p1(state, key)
        return actions

    results = []
    for opp_name in EVAL_OPPONENTS:
        if opp_name in ('random_jax', 'active_random_jax'):
            opp_fn_p1 = lambda s, k: __import__('src.jax_rl.opponents', fromlist=['random_actions']).random_actions(s, 1, k, num_slots=M) if opp_name == 'random_jax' else __import__('src.jax_rl.opponents', fromlist=['active_random_actions']).active_random_actions(s, 1, k, num_slots=M)
            opp_fn_p0 = lambda s, k: __import__('src.jax_rl.opponents', fromlist=['random_actions']).random_actions(s, 0, k, num_slots=M) if opp_name == 'random_jax' else __import__('src.jax_rl.opponents', fromlist=['active_random_actions']).active_random_actions(s, 0, k, num_slots=M)
        else:
            opp_fn_p1 = get_jit_opponent_fn(opp_name, player=1, num_slots=M)
            opp_fn_p0 = get_jit_opponent_fn(opp_name, player=0, num_slots=M)

        # Run A as P0
        r_p0 = _run_custom_h2h(opponent_fn_p0, opp_fn_p1, batch_size, gpp, rng)
        # Run A as P1
        r_p1 = _run_custom_h2h(opponent_fn_p1, opp_fn_p0, batch_size, gpp, rng)

        # A as P0: A plays P0, opponent plays P1
        aw_p0 = r_p0['a_wr']
        aw_p1 = r_p1['b_wr']  # A plays P1, so A's WR = B's loss rate
        avg_wr = (aw_p0 + aw_p1) / 2.0

        results.append({
            'opponent': opp_name,
            'a_p0_wr': aw_p0,
            'a_p1_wr': aw_p1,
            'avg_wr': avg_wr,
            'invalid': r_p0['total_invalid'] + r_p1['total_invalid'],
            'budget': r_p0['total_budget'] + r_p1['total_budget'],
            'avg_launch': (r_p0['avg_launch'] + r_p1['avg_launch']) / 2,
            'sps': (r_p0['sps'] + r_p1['sps']) / 2,
        })

    avg_all = np.mean([r['avg_wr'] for r in results])
    worst_wr = min(r['avg_wr'] for r in results)
    total_inv = sum(r['invalid'] for r in results)
    total_bud = sum(r['budget'] for r in results)
    avg_l = np.mean([r['avg_launch'] for r in results])

    return {
        'config_id': config_id,
        'base_rule': base_name,
        'params': params_dict,
        'avg_wr': float(avg_all),
        'worst_wr': float(worst_wr),
        'p0_wr': float(np.mean([r['a_p0_wr'] for r in results])),
        'p1_wr': float(np.mean([r['a_p1_wr'] for r in results])),
        'invalid': int(total_inv),
        'budget': int(total_bud),
        'avg_launch': float(avg_l),
        'per_opponent': results,
    }


def _run_custom_h2h(fn_a, fn_b, batch_size, gpp, rng, max_steps=100):
    """Simplified H2H using custom opponent functions. Returns aggregate stats."""
    from src.jax_env.orbit_wars_jax import DEFAULT_MAX_PLANETS, step_batched
    from scripts.phase54a_rule_zoo_smoke import _make_batch_states, validate_actions
    M = 16

    total_a_wins = 0; total_b_wins = 0; total_draws = 0
    total_l = 0; total_inv = 0; total_bud = 0; total_steps = 0; completed = 0
    key = jax.random.PRNGKey(rng.randint(0, 2**31 - 1))
    t0 = time.perf_counter()

    remaining = gpp
    while remaining > 0:
        chunk = min(batch_size, remaining)
        maps_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
        state = _make_batch_states(chunk, maps_rng, max_planets=DEFAULT_MAX_PLANETS)
        B_actual = state.step.shape[0]
        for step_i in range(max_steps):
            key, k0, k1 = jax.random.split(key, 3)
            acts_a = fn_a(state, k0)
            acts_b = fn_b(state, k1)
            inv, bud, lch = validate_actions(state, np.array(acts_a), 0)
            total_inv += inv; total_bud += bud; total_l += lch
            total_steps += B_actual
            state = step_batched(state, acts_a, acts_b)
            if bool(np.array(state.done).all()): break
        wn = np.array(state.winner)
        total_a_wins += int((wn == 0).sum())
        total_b_wins += int((wn == 1).sum())
        total_draws += int(((wn != 0) & (wn != 1)).sum())
        completed += B_actual
        remaining -= chunk

    wall_t = time.perf_counter() - t0
    n = max(1, completed)
    return {
        'a_wr': total_a_wins / n, 'b_wr': total_b_wins / n,
        'total_invalid': total_inv, 'total_budget': total_bud,
        'avg_launch': total_l / max(1, total_steps),
        'sps': total_steps / max(wall_t, 0.001),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['A', 'B'], default='A')
    parser.add_argument('--base-rules', nargs='+',
                       default=['community_snipe_hard', 'community_balanced_v2_hard',
                               'community_defense_counter_hard', 'community_tactical_expand_hard',
                               'balanced_expert_hard', 'pressure_rush_medium',
                               'growth_hunter_hard', 'opportunist_hard'])
    parser.add_argument('--n-samples', type=int, default=30,
                       help='Configs per base rule (default: 30)')
    parser.add_argument('--gpp', type=int, default=8,
                       help='Games per opponent pair')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=str,
                       default='results/phase54_rule_zoo/param_sweep_results.jsonl')
    parser.add_argument('--quick', action='store_true',
                       help='Very fast sweep for testing')
    args = parser.parse_args()

    if args.quick:
        base_rules = ['community_snipe_hard', 'balanced_expert_hard']
        N = 6
        GPP = 4
        B = 4
    else:
        base_rules = args.base_rules
        N = args.n_samples
        GPP = args.gpp
        B = args.batch_size

    rng = np.random.RandomState(42)
    total_configs = len(base_rules) * N

    print("=" * 90)
    print(f"Phase 54C: Parameter Sweep — Stage {args.stage}")
    print(f"  base_rules={len(base_rules)}, samples/rule={N} → {total_configs} configs")
    print(f"  gpp={GPP}, B={B}, opponents={len(EVAL_OPPONENTS)}")
    print("=" * 90)

    # Precompile baselines
    print("\nPrecompiling opponent policies...")
    clear_jit_cache()
    for opp_name in set(EVAL_OPPONENTS):
        if opp_name not in ('random_jax', 'active_random_jax'):
            get_jit_opponent_fn(opp_name, player=1, num_slots=16)
            get_jit_opponent_fn(opp_name, player=0, num_slots=16)
    print("  Done.")

    all_results = []
    config_idx = 0
    for base_name in base_rules:
        configs = sample_configs(base_name, N, rng)
        print(f"\n--- {base_name} ({len(configs)} configs) ---")

        for config_id, cfg, params_dict in configs:
            config_idx += 1
            print(f"  [{config_idx:>3}/{total_configs}] {config_id}...", end=' ', flush=True)
            try:
                r = eval_one_config(config_id, base_name, cfg, params_dict, B, GPP, rng)
                all_results.append(r)
                ok = r['invalid'] == 0 and r['budget'] == 0
                print(f"avg_WR={r['avg_wr']:.3f} worst={r['worst_wr']:.3f} "
                      f"P0={r['p0_wr']:.3f} P1={r['p1_wr']:.3f} "
                      f"lch={r['avg_launch']:.2f} {'OK' if ok else 'FAIL'}")
            except Exception as e:
                print(f"ERROR: {e}")

    # Sort and rank
    all_results.sort(key=lambda x: (-x['avg_wr'], x['worst_wr']))

    print("\n" + "=" * 90)
    print(f"Top 20 Configs (of {len(all_results)})")
    print("=" * 90)
    for i, r in enumerate(all_results[:20]):
        ok = "✓" if r['invalid'] == 0 and r['budget'] == 0 else "✗"
        print(f"  #{i+1:>2} {r['config_id']:<45} base={r['base_rule']:<35} "
              f"avg={r['avg_wr']:.3f} worst={r['worst_wr']:.3f} "
              f"P0={r['p0_wr']:.3f} P1={r['p1_wr']:.3f} lch={r['avg_launch']:.2f} {ok}")

        # Show key params
        key_params = {k: v for k, v in r['params'].items()
                      if k in ['aggression', 'reserve_frac', 'send_margin', 'max_launches',
                              'snipe_bonus_weight']}
        print(f"       params: {key_params}")

    # Export
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        for r in all_results:
            clean = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                     for k, v in r.items() if k != 'per_opponent'}
            f.write(json.dumps(clean) + '\n')
    print(f"\nExported {len(all_results)} results to {args.output}")

    # Best per base rule
    print("\n=== Best Per Base Rule ===")
    for base_name in base_rules:
        base_results = [r for r in all_results if r['base_rule'] == base_name and r['invalid'] == 0 and r['budget'] == 0]
        if base_results:
            best = base_results[0]
            print(f"  {base_name}: {best['config_id']} avg={best['avg_wr']:.3f} "
                  f"params={ {k:v for k,v in best['params'].items() if k in STAGE_A_KEY_PARAMS} }")


if __name__ == '__main__':
    main()
