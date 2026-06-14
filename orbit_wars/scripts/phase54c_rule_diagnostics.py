#!/usr/bin/env python3
"""Phase 54C: Rule Action Diagnostics — measure what each rule actually does.

Runs batch rollouts and collects per-step, per-action metrics to diagnose why
some rules are weak.

Output: results/phase54_rule_zoo/rule_diagnostics.jsonl
"""

import argparse, json, os, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')

import jax, jax.numpy as jnp
from src.jax_env.orbit_wars_jax import (
    EnvState, step_batched, DEFAULT_MAX_PLANETS, DEFAULT_MAX_FLEETS,
    DEFAULT_MAX_ACTIONS,
)
from src.jax_rl.rule_opponents import (
    get_jit_opponent_fn, precompile_all_rules, clear_jit_cache,
    PRESET_CONFIGS, _owned_mask, _neutral_mask, _enemy_mask, _pairwise_distance,
)
from src.jax_rl.opponents import random_actions
from scripts.phase54a_rule_zoo_smoke import _make_batch_states, validate_actions


def _compute_action_diagnostics(state: EnvState, actions_np: np.ndarray, player: int):
    """Compute per-batch-element diagnostics from one step's actions.

    Returns dict of per-batch arrays.
    """
    B, M, _ = actions_np.shape
    planet_ships = np.array(state.planets_ships)
    planet_owner = np.array(state.planets_owner)
    planet_prod = np.array(state.planets_production)
    planet_ids = np.array(state.planets_id)
    planet_x = np.array(state.planets_x)
    planet_y = np.array(state.planets_y)
    owned_mask = (planet_owner == player) & np.array(state.planets_active)
    neutral_mask = (planet_owner == -1) & np.array(state.planets_active)
    enemy_mask = (planet_owner != -1) & (planet_owner != player) & np.array(state.planets_active)

    # Per-batch metrics
    n_launch = np.zeros(B, dtype=int)
    n_neutral_target = np.zeros(B, dtype=int)
    n_enemy_target = np.zeros(B, dtype=int)
    n_self_target = np.zeros(B, dtype=int)
    n_multi_source = np.zeros(B, dtype=int)
    total_sent = np.zeros(B, dtype=float)
    n_cap_sufficient = np.zeros(B, dtype=int)
    n_overkill = np.zeros(B, dtype=int)
    n_failed_cap = np.zeros(B, dtype=int)
    target_growth_sum = np.zeros(B, dtype=float)
    target_dist_sum = np.zeros(B, dtype=float)
    n_threatened_response = np.zeros(B, dtype=int)
    n_counterattack = np.zeros(B, dtype=int)

    reserve_remaining = []
    source_depleted = np.zeros(B, dtype=float)

    for b in range(B):
        remaining = planet_ships[b].copy()
        initial_ships = remaining[owned_mask[b]].sum()
        targets_this_step = {}
        launch_count = 0

        for m in range(M):
            sid = int(actions_np[b, m, 0])
            angle = float(actions_np[b, m, 1])
            ships = float(actions_np[b, m, 2])
            if sid < 0 or ships <= 0:
                continue
            launch_count += 1
            pid_list = list(planet_ids[b])
            if sid not in pid_list:
                continue
            src_idx = pid_list.index(sid)

            # Find target by matching angle
            best_tgt = None
            best_angle_diff = float('inf')
            for t in range(planet_ids.shape[1]):
                if t == src_idx or not state.planets_active[b, t]:
                    continue
                dx = planet_x[b, t] - planet_x[b, src_idx]
                dy = planet_y[b, t] - planet_y[b, src_idx]
                tgt_angle = np.arctan2(dy, dx)
                diff = abs(angle - tgt_angle)
                diff = min(diff, 2*np.pi - diff)
                if diff < best_angle_diff:
                    best_angle_diff = diff
                    best_tgt = t

            if best_tgt is None:
                continue

            tgt_owner = planet_owner[b, best_tgt]
            tgt_ships = planet_ships[b, best_tgt]
            tgt_prod = planet_prod[b, best_tgt]
            src_initial = planet_ships[b, src_idx]

            # Count target type
            if tgt_owner == -1:
                n_neutral_target[b] += 1
            elif tgt_owner == player:
                n_self_target[b] += 1
            else:
                n_enemy_target[b] += 1

            # Multi-source detection
            tgt_key = best_tgt
            targets_this_step[tgt_key] = targets_this_step.get(tgt_key, 0) + 1

            total_sent[b] += ships
            target_growth_sum[b] += tgt_prod
            dist = np.sqrt((planet_x[b, src_idx]-planet_x[b, best_tgt])**2 +
                          (planet_y[b, src_idx]-planet_y[b, best_tgt])**2)
            target_dist_sum[b] += dist

            # Capture analysis
            min_needed = tgt_ships + 1 if tgt_owner == -1 else tgt_ships + 2
            if ships >= min_needed:
                n_cap_sufficient[b] += 1
            if ships >= min_needed * 2.5:
                n_overkill[b] += 1
            if ships < min_needed:
                n_failed_cap[b] += 1

            # Counter-attack: targeting enemy that just launched (low ships vs prod)
            if tgt_owner not in (-1, player):
                if tgt_ships < tgt_prod * 6:
                    n_counterattack[b] += 1

            # Threatened response: launching to own planet (reinforce)
            if tgt_owner == player:
                # Check if target had incoming enemy fleets
                enemy_fleets_near = 0
                for f in range(state.fleets_active.shape[1]):
                    if state.fleets_active[b, f] and state.fleets_owner[b, f] not in (-1, player):
                        fdist = np.sqrt((state.fleets_x[b, f] - planet_x[b, best_tgt])**2 +
                                       (state.fleets_y[b, f] - planet_y[b, best_tgt])**2)
                        if fdist < 30:
                            enemy_fleets_near += 1
                if enemy_fleets_near > 0:
                    n_threatened_response[b] += 1

            remaining[src_idx] -= ships

        n_launch[b] = launch_count
        # Multi-source: count targets with >1 source
        n_multi_source[b] = sum(1 for v in targets_this_step.values() if v >= 2)

        # Reserve
        final_owned = remaining[owned_mask[b]].sum()
        if initial_ships > 0:
            reserve_remaining.append(final_owned / initial_ships)
        else:
            reserve_remaining.append(1.0)

        # Source depletion: fraction of owned sources with < 1 ship remaining
        n_owned = owned_mask[b].sum()
        if n_owned > 0:
            source_depleted[b] = (remaining[owned_mask[b]] < 1.0).sum() / n_owned

    return {
        'n_launch': n_launch,
        'n_neutral_target': n_neutral_target,
        'n_enemy_target': n_enemy_target,
        'n_self_target': n_self_target,
        'n_multi_source': n_multi_source,
        'total_sent': total_sent,
        'n_cap_sufficient': n_cap_sufficient,
        'n_overkill': n_overkill,
        'n_failed_cap': n_failed_cap,
        'target_growth_mean': target_growth_sum / np.maximum(n_launch, 1),
        'target_dist_mean': target_dist_sum / np.maximum(n_launch, 1),
        'reserve_mean': np.array(reserve_remaining),
        'source_depletion': source_depleted,
        'n_counterattack': n_counterattack,
        'n_threatened_response': n_threatened_response,
    }


def run_diagnostics(rule_name: str, player: int, batch_size: int, num_episodes: int,
                    rng: np.random.RandomState, max_steps: int = 150):
    """Run full episodes and collect detailed diagnostics."""
    M = DEFAULT_MAX_ACTIONS
    rule_fn = get_jit_opponent_fn(rule_name, player=player, num_slots=M)

    all_metrics = []
    total_steps = 0
    total_invalid = 0
    total_budget = 0

    remaining = num_episodes
    key = jax.random.PRNGKey(rng.randint(0, 2**31 - 1))

    while remaining > 0:
        chunk = min(batch_size, remaining)
        maps_rng = np.random.RandomState(rng.randint(0, 2**31 - 1))
        state = _make_batch_states(chunk, maps_rng, max_planets=DEFAULT_MAX_PLANETS)
        B_actual = state.step.shape[0]

        for step_i in range(max_steps):
            key, k0, k1 = jax.random.split(key, 3)
            if player == 0:
                rule_acts = rule_fn(state, k0)
                opp_acts = random_actions(state, 1, k1, num_slots=M)
            else:
                opp_acts = random_actions(state, 0, k0, num_slots=M)
                rule_acts = rule_fn(state, k1)

            # Validate
            inv, bud, _ = validate_actions(state, np.array(rule_acts), player)
            total_invalid += inv
            total_budget += bud

            # Collect diagnostics
            diag = _compute_action_diagnostics(state, np.array(rule_acts), player)
            all_metrics.append(diag)
            total_steps += B_actual

            state = step_batched(state, opp_acts if player == 0 else rule_acts,
                                rule_acts if player == 0 else opp_acts)
            if bool(np.array(state.done).all()):
                break

        remaining -= chunk

    # Aggregate
    n_steps = max(1, len(all_metrics))
    B_total = total_steps

    agg = {}
    for key in all_metrics[0]:
        if key == 'reserve_mean':
            vals = np.concatenate([m[key] for m in all_metrics])
            agg[key] = float(np.mean(vals))
        else:
            vals = np.concatenate([m[key] for m in all_metrics])
            agg[key] = float(vals.sum() / max(1, B_total))

    agg['invalid_rate'] = total_invalid / max(1, B_total)
    agg['budget_violation_rate'] = total_budget / max(1, B_total)
    agg['total_steps'] = total_steps
    agg['rule'] = rule_name
    agg['player'] = player

    # Derived rates
    total_launches = agg['n_launch'] * B_total
    agg['noop_rate'] = 1.0 - min(1.0, agg['n_launch'] / max(1, 1))
    agg['neutral_rate'] = agg['n_neutral_target'] / max(1, agg['n_launch'])
    agg['enemy_rate'] = agg['n_enemy_target'] / max(1, agg['n_launch'])
    agg['self_rate'] = agg['n_self_target'] / max(1, agg['n_launch'])
    agg['multi_source_rate'] = agg['n_multi_source'] / max(1, agg['n_launch'] / 2)
    agg['capture_sufficient_rate'] = agg['n_cap_sufficient'] / max(1, agg['n_launch'])
    agg['overkill_rate'] = agg['n_overkill'] / max(1, agg['n_launch'])
    agg['failed_capture_rate'] = agg['n_failed_cap'] / max(1, agg['n_launch'])
    agg['counterattack_rate'] = agg['n_counterattack'] / max(1, agg['n_enemy_target'])
    agg['threatened_response_rate'] = agg['n_threatened_response'] / max(1, agg['n_self_target'])

    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    B = 4 if args.quick else args.batch_size
    EP = 4 if args.quick else args.episodes
    rng = np.random.RandomState(42)

    # All Gen1 + Gen2 rules to diagnose
    test_rules = [
        # Gen1
        'greedy_expand_hard', 'growth_hunter_hard',
        'pressure_rush_medium', 'pressure_rush_hard',
        'defender_medium', 'opportunist_hard',
        'balanced_expert_medium', 'balanced_expert_hard',
        # Gen2
        'community_tactical_expand_hard', 'community_snipe_hard',
        'community_defense_counter_hard', 'community_commitment_aware_hard',
        'community_balanced_v2_hard', 'community_pressure_v2_hard',
    ]

    print("=" * 100)
    print("Phase 54C: Rule Action Diagnostics")
    print(f"  B={B}, EP={EP}, rules={len(test_rules)}")
    print("=" * 100)

    # Precompile
    print("\nPrecompiling...")
    clear_jit_cache()
    precompile_all_rules(player=0, num_slots=16, batch_size=B, verbose=False)
    precompile_all_rules(player=1, num_slots=16, batch_size=B, verbose=False)
    print("  Done.")

    results = []
    for rule_name in test_rules:
        for player in [0, 1]:
            print(f"  {rule_name:<38} P{player}...", end=' ', flush=True)
            r = run_diagnostics(rule_name, player, B, EP, rng)
            results.append(r)
            print(f"launch={r['n_launch']:.2f} noop={r['noop_rate']:.2f} "
                  f"neu={r['neutral_rate']:.2f} enemy={r['enemy_rate']:.2f} "
                  f"multi={r['multi_source_rate']:.2f} cap_ok={r['capture_sufficient_rate']:.2f} "
                  f"overkill={r['overkill_rate']:.2f} fail={r['failed_capture_rate']:.2f} "
                  f"reserve={r['reserve_mean']:.2f} inv={r['invalid_rate']:.4f}")

    # Print table
    print("\n" + "=" * 140)
    fields = ['rule', 'player', 'n_launch', 'noop_rate', 'neutral_rate', 'enemy_rate',
              'self_rate', 'multi_source_rate', 'capture_sufficient_rate', 'overkill_rate',
              'failed_capture_rate', 'reserve_mean', 'counterattack_rate',
              'threatened_response_rate', 'target_growth_mean', 'target_dist_mean',
              'invalid_rate']
    header = (f"{'Rule':<38} {'P':>2} {'Lch':>5} {'Noop':>6} {'Neu':>6} {'Eny':>6} "
              f"{'Slf':>6} {'Multi':>6} {'CapOK':>6} {'OverK':>6} {'Fail':>6} "
              f"{'Resv':>6} {'CAtk':>6} {'ThRt':>6} {'TGro':>6} {'TDis':>6} {'Inv':>6}")
    print(header)
    print("-" * 140)

    # Sort by rule then player
    results.sort(key=lambda x: (x['rule'], x['player']))
    for r in results:
        print(f"{r['rule']:<38} {r['player']:>2} {r['n_launch']:>5.2f} {r['noop_rate']:>6.2f} "
              f"{r['neutral_rate']:>6.2f} {r['enemy_rate']:>6.2f} {r['self_rate']:>6.2f} "
              f"{r['multi_source_rate']:>6.2f} {r['capture_sufficient_rate']:>6.2f} "
              f"{r['overkill_rate']:>6.2f} {r['failed_capture_rate']:>6.2f} "
              f"{r['reserve_mean']:>6.2f} {r['counterattack_rate']:>6.2f} "
              f"{r['threatened_response_rate']:>6.2f} {r['target_growth_mean']:>6.2f} "
              f"{r['target_dist_mean']:>6.2f} {r['invalid_rate']:>6.4f}")

    # Export
    os.makedirs('results/phase54_rule_zoo', exist_ok=True)
    with open('results/phase54_rule_zoo/rule_diagnostics.jsonl', 'w') as f:
        for r in results:
            f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                                for k, v in r.items()}) + '\n')
    print(f"\nExported to results/phase54_rule_zoo/rule_diagnostics.jsonl")

    # Quick analysis
    print("\n=== Quick Analysis ===")
    for rule_name in test_rules:
        rule_rs = [r for r in results if r['rule'] == rule_name]
        if len(rule_rs) >= 2:
            avg_l = np.mean([r['n_launch'] for r in rule_rs])
            avg_e = np.mean([r['enemy_rate'] for r in rule_rs])
            avg_c = np.mean([r['capture_sufficient_rate'] for r in rule_rs])
            avg_f = np.mean([r['failed_capture_rate'] for r in rule_rs])
            avg_r = np.mean([r['reserve_mean'] for r in rule_rs])
            issues = []
            if avg_l < 0.5: issues.append("LOW_LAUNCH")
            if avg_e < 0.05: issues.append("AVOIDS_ENEMY")
            if avg_c < 0.6: issues.append("LOW_CAPTURE_OK")
            if avg_f > 0.3: issues.append("HIGH_FAIL")
            if avg_r > 0.5: issues.append("OVER_RESERVE")
            status = "⚠ " + ",".join(issues) if issues else "✓ OK"
            print(f"  {rule_name:<38}: avg_launch={avg_l:.2f} enemy={avg_e:.2f} "
                  f"cap_ok={avg_c:.2f} fail={avg_f:.2f} reserve={avg_r:.2f} → {status}")


if __name__ == '__main__':
    main()
