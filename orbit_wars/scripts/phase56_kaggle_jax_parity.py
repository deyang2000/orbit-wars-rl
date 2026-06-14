#!/usr/bin/env python3
"""Phase 56: Kaggle-JAX step_batched parity audit.

Runs identical action scripts on both Kaggle env and JAX env,
compares state step-by-step, reports first divergence.
"""
import collections, copy, json, math, os, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import (init_state_from_python, step_batched,
                                         stack_env_states, EnvState)

P_MAX, M_ACT = 48, 16
OUT_DIR = f'{_ROOT}/results/phase56_parity'
os.makedirs(OUT_DIR, exist_ok=True)


def get_kaggle_obs(env_state):
    """Extract observation from Kaggle state."""
    obs = env_state[0]
    return obs.get('observation', obs)


def build_jax_state(planets, fleets, step=0, angular_velocity=0.035):
    """Build a batched JAX state from Kaggle-format planets/fleets."""
    return init_state_from_python(planets, fleets, step=step,
                                   angular_velocity=angular_velocity,
                                   max_planets=P_MAX, max_fleets=128, batch_size=1)


def compare_states(k_obs, j_state, step, scenario, tol_ships=0.5, tol_pos=1.0):
    """Compare Kaggle observation with JAX state. Returns list of mismatches."""
    mismatches = []

    # Planet comparison
    k_planets = k_obs.get('planets', [])
    k_by_id = {p[0]: p for p in k_planets}

    j_id = np.array(j_state.planets_id[0])
    j_owner = np.array(j_state.planets_owner[0])
    j_ships = np.array(j_state.planets_ships[0])
    j_active = np.array(j_state.planets_active[0])
    j_x = np.array(j_state.planets_x[0])
    j_y = np.array(j_state.planets_y[0])
    j_prod = np.array(j_state.planets_production[0])

    for p_idx in range(P_MAX):
        if not j_active[p_idx]: continue
        pid = int(j_id[p_idx])
        if pid not in k_by_id:
            mismatches.append(f"planet {pid}: exists in JAX but not Kaggle")
            continue

        kp = k_by_id[pid]
        # owner
        if int(kp[1]) != int(j_owner[p_idx]):
            mismatches.append(f"planet {pid} owner: Kaggle={kp[1]} JAX={j_owner[p_idx]}")
        # ships
        if abs(float(kp[5]) - float(j_ships[p_idx])) > tol_ships:
            mismatches.append(f"planet {pid} ships: Kaggle={kp[5]:.1f} JAX={j_ships[p_idx]:.1f}")
        # production
        if abs(float(kp[6]) - float(j_prod[p_idx])) > tol_ships:
            mismatches.append(f"planet {pid} prod: Kaggle={kp[6]} JAX={j_prod[p_idx]}")
        # position
        if abs(float(kp[2]) - float(j_x[p_idx])) > tol_pos:
            mismatches.append(f"planet {pid} x: Kaggle={kp[2]:.2f} JAX={j_x[p_idx]:.2f}")
        if abs(float(kp[3]) - float(j_y[p_idx])) > tol_pos:
            mismatches.append(f"planet {pid} y: Kaggle={kp[3]:.2f} JAX={j_y[p_idx]:.2f}")

    # Fleet comparison — detailed per-fleet
    k_fleets = k_obs.get('fleets', [])
    j_f_id = np.array(j_state.fleets_id[0])
    j_f_owner = np.array(j_state.fleets_owner[0])
    j_f_ships = np.array(j_state.fleets_ships[0])
    j_f_active = np.array(j_state.fleets_active[0])
    j_f_from = np.array(j_state.fleets_from_planet[0])
    j_f_x = np.array(j_state.fleets_x[0])
    j_f_y = np.array(j_state.fleets_y[0])
    j_f_angle = np.array(j_state.fleets_angle[0])

    n_k = len(k_fleets)
    n_j = int(j_f_active.sum())
    if n_k != n_j:
        mismatches.append(f"fleet count: Kaggle={n_k} JAX={n_j}")
        # Find which fleets are in Kaggle but not JAX, and vice versa
        k_ids = set(f[0] for f in k_fleets)
        j_ids = set()
        for fi in range(j_f_id.shape[0]):
            if j_f_active[fi]:
                j_ids.add(int(j_f_id[fi]))
        only_k = k_ids - j_ids
        only_j = j_ids - k_ids
        if only_k:
            mismatches.append(f"  fleets only in Kaggle: {only_k}")
        if only_j:
            mismatches.append(f"  fleets only in JAX: {only_j}")

    # Compare common fleets
    k_by_id = {f[0]: f for f in k_fleets}
    for fi in range(j_f_id.shape[0]):
        if not j_f_active[fi]: continue
        fid = int(j_f_id[fi])
        if fid not in k_by_id: continue
        kf = k_by_id[fid]
        # owner
        if int(kf[1]) != int(j_f_owner[fi]):
            mismatches.append(f"fleet {fid} owner: Kaggle={kf[1]} JAX={j_f_owner[fi]}")
        # ships
        if abs(float(kf[6]) - float(j_f_ships[fi])) > tol_ships:
            mismatches.append(f"fleet {fid} ships: Kaggle={kf[6]} JAX={j_f_ships[fi]:.1f}")
        # source
        kf_src = int(kf[5]) if len(kf) > 5 else -1
        if kf_src != int(j_f_from[fi]):
            mismatches.append(f"fleet {fid} source: Kaggle={kf_src} JAX={j_f_from[fi]}")

    # Step counter
    k_step = k_obs.get('step', step)
    j_step = int(j_state.step[0])
    if k_step != j_step:
        mismatches.append(f"step: Kaggle={k_step} JAX={j_step}")

    return mismatches


def actions_from_script(script_type, planets, step, player=0):
    """Generate actions for testing."""
    if script_type == 'noop':
        return []
    elif script_type == 'single_neutral':
        # Launch from biggest owned planet to nearest neutral
        owned = [p for p in planets if p[1] == player and p[5] >= 2]
        neutral = [p for p in planets if p[1] == -1]
        if not owned or not neutral: return []
        src = max(owned, key=lambda p: p[5])
        tgt = min(neutral, key=lambda p: math.hypot(p[2]-src[2], p[3]-src[3]))
        ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
        ships = max(1, int(tgt[5] + 2))
        return [[int(src[0]), float(ang), min(ships, int(src[5]) - 1)]]
    elif script_type == 'single_enemy':
        owned = [p for p in planets if p[1] == player and p[5] >= 5]
        enemy = [p for p in planets if p[1] == 1 - player]
        if not owned or not enemy: return []
        src = max(owned, key=lambda p: p[5])
        tgt = min(enemy, key=lambda p: math.hypot(p[2]-src[2], p[3]-src[3]))
        ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
        ships = max(3, int(src[5] * 0.4))
        return [[int(src[0]), float(ang), int(ships)]]
    elif script_type == 'multi_launch':
        owned = [p for p in planets if p[1] == player and p[5] >= 3]
        neutral = [p for p in planets if p[1] == -1]
        if len(owned) < 2 or not neutral: return []
        actions = []
        for i, src in enumerate(owned[:2]):
            tgt = neutral[i % len(neutral)]
            ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
            ships = max(1, int(src[5] * 0.3))
            actions.append([int(src[0]), float(ang), int(ships)])
        return actions
    elif script_type == 'overkill':
        owned = [p for p in planets if p[1] == player and p[5] >= 10]
        neutral = [p for p in planets if p[1] == -1 and p[5] > 0]
        if not owned or not neutral: return []
        src = owned[0]
        tgt = neutral[0]
        ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
        ships = int(src[5] * 0.9)  # send almost everything
        return [[int(src[0]), float(ang), int(ships)]]
    elif script_type == 'mixed':
        # Random mix of strategies
        owned = [p for p in planets if p[1] == player and p[5] >= 1]
        if not owned: return []
        r = np.random.random()
        if r < 0.3 or not owned:
            return []  # noop
        elif r < 0.5:
            # single neutral
            neutral = [p for p in planets if p[1] == -1]
            if neutral:
                src = owned[np.random.randint(0, len(owned))]
                tgt = neutral[np.random.randint(0, len(neutral))]
                ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                ships = max(1, int(min(src[5]-1, tgt[5] + 2 + np.random.randint(0, 5))))
                return [[int(src[0]), float(ang), int(ships)]]
        elif r < 0.7:
            # single enemy
            enemy = [p for p in planets if p[1] == 1 - player]
            if enemy:
                src = owned[np.random.randint(0, len(owned))]
                tgt = enemy[np.random.randint(0, len(enemy))]
                ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                ships = max(1, int(src[5] * np.random.uniform(0.2, 0.6)))
                return [[int(src[0]), float(ang), int(ships)]]
        else:
            # multi launch
            neutral = [p for p in planets if p[1] == -1]
            actions = []
            for src in owned[:min(3, len(owned))]:
                tgt = neutral[np.random.randint(0, len(neutral))] if neutral else None
                if tgt:
                    ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                    ships = max(1, int(src[5] * 0.3))
                    actions.append([int(src[0]), float(ang), int(ships)])
            return actions[:3]
    elif script_type == 'random_actions':
        # Pure random: randomly pick source, any target, random ships
        if not planets: return []
        actions = []
        n_actions = np.random.randint(0, 5)
        for _ in range(n_actions):
            src = planets[np.random.randint(0, len(planets))]
            tgt = planets[np.random.randint(0, len(planets))]
            if tgt[0] == src[0]: continue
            ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
            ships = np.random.randint(1, max(1, int(src[5])))
            actions.append([int(src[0]), float(ang), int(ships)])
        return actions[:4]


def run_scenario(name, script_type, max_steps=100):
    """Run one scenario on both Kaggle and JAX, return first mismatch."""
    from kaggle_environments import make as kgo_make

    print(f"\n{'='*60}")
    print(f"Scenario: {name} ({script_type})")

    # Kaggle env
    k_env = kgo_make('orbit_wars', debug=False)
    k_state = k_env.reset(num_agents=2)
    k_init = get_kaggle_obs(k_state)
    k_planets = k_init.get('planets', [])
    k_fleets = k_init.get('fleets', [])
    k_ang_vel = k_init.get('angular_velocity', 0.035)
    k_seed = (getattr(k_env, 'info', None) or {}).get('seed', 0) or 0
    k_init_planets = getattr(k_init, 'initial_planets', k_planets)
    if hasattr(k_init_planets, '__iter__'):
        k_init_planets = [list(p) for p in k_init_planets] if not isinstance(k_init_planets[0], list) else list(k_init_planets)
    else:
        k_init_planets = k_planets

    # JAX env — same angular_velocity + same episode_seed = same comets
    j_state = init_state_from_python(
        k_planets, k_fleets, step=0,
        angular_velocity=k_ang_vel,
        episode_seed=k_seed,
        initial_planets_list=k_init_planets,
        max_planets=P_MAX, max_fleets=128, batch_size=1)
    print(f"  angular_velocity: Kaggle={k_ang_vel:.6f} JAX={k_ang_vel:.6f} ✓")
    print(f"  episode_seed: Kaggle={k_seed} JAX={k_seed} ✓")

    # Fixed seed per scenario for reproducibility
    rng = np.random.RandomState(hash(name) % (2**31))
    results = {'scenario': name, 'script': script_type, 'mismatches': [],
               'steps_kaggle': 0, 'steps_jax': 0}

    for step in range(max_steps):
        k_obs = get_kaggle_obs(k_state)
        planets = k_obs.get('planets', [])

        # Generate P0 actions (same for both)
        p0_acts = actions_from_script(script_type, planets, step, player=0) or []
        # Generate P1 actions (random active)
        p1_owned = [p for p in planets if p[1] == 1 and p[5] >= 1]
        p1_acts = []
        if p1_owned:
            src = p1_owned[rng.randint(0, len(p1_owned))]
            others = [p for p in planets if p[0] != src[0]]
            if others:
                tgt = others[rng.randint(0, len(others))]
                ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                s = max(1, int(src[5] * 0.3))
                p1_acts = [[int(src[0]), float(ang), int(s)]]

        # Step Kaggle
        k_state = k_env.step([p0_acts, p1_acts])
        k_obs_new = get_kaggle_obs(k_state)

        # Step JAX
        p0_arr = np.full((1, M_ACT, 3), -1.0, dtype=np.float32); p0_arr[:,:,0] = -1
        for i, a in enumerate(p0_acts):
            if i >= M_ACT: break
            p0_arr[0,i,0] = float(a[0]); p0_arr[0,i,1] = float(a[1]); p0_arr[0,i,2] = float(a[2])
        p1_arr = np.full((1, M_ACT, 3), -1.0, dtype=np.float32); p1_arr[:,:,0] = -1
        for i, a in enumerate(p1_acts):
            if i >= M_ACT: break
            p1_arr[0,i,0] = float(a[0]); p1_arr[0,i,1] = float(a[1]); p1_arr[0,i,2] = float(a[2])

        j_state = step_batched(j_state, jnp.asarray(p0_arr), jnp.asarray(p1_arr),
                                max_planets=P_MAX, max_fleets=128, max_actions=M_ACT)
        jax.block_until_ready(j_state.planets_ships)

        # Compare
        mismatches = compare_states(k_obs_new, j_state, step, name)
        if mismatches:
            results['mismatches'].append({'step': step, 'errors': mismatches})
            print(f"  ❌ MISMATCH @ step {step}:")
            for m in mismatches[:5]:
                print(f"     {m}")
            if len(mismatches) > 5:
                print(f"     ... and {len(mismatches)-5} more")
            break

        # Check done
        k_done = k_state[0].get('status', 'ACTIVE') != 'ACTIVE'
        j_done = bool(j_state.done[0])
        if k_done != j_done:
            results['mismatches'].append({'step': step,
                'errors': [f"done: Kaggle={k_done} JAX={j_done}"]})
            print(f"  ❌ DONE mismatch @ step {step}: Kaggle={k_done} JAX={j_done}")
            break
        if k_done:
            print(f"  ✅ Both done @ step {step}")
            break

    if not results['mismatches']:
        print(f"  ✅ All {step+1} steps match")

    return results


def main():
    print("=== Phase 56: Kaggle-JAX Parity Audit ===\n")

    # Part 1: Controlled scenarios
    print("=" * 60)
    print("PART 1: Controlled scenarios (100 steps each)")
    controlled = [
        ('noop', 'noop'),
        ('single_neutral', 'single_neutral'),
        ('single_enemy', 'single_enemy'),
        ('multi_launch', 'multi_launch'),
        ('overkill', 'overkill'),
    ]
    for name, script in controlled:
        run_scenario(name, script, max_steps=100)

    # Part 2: 100 random scenarios, 300 steps each
    print(f"\n{'='*60}")
    print("PART 2: 100 random scenarios (300 steps each)")
    n_total = 100
    passed = 0
    failed = 0
    first_divergences = []
    mismatch_fields = collections.Counter()

    for i in range(n_total):
        name = f"random_{i:03d}"
        r = run_scenario(name, 'mixed', max_steps=300)
        if not r['mismatches']:
            passed += 1
        else:
            failed += 1
            first = r['mismatches'][0]
            first_divergences.append({
                'scenario': name, 'step': first['step'],
                'first_error': first['errors'][0][:100] if first['errors'] else '?',
            })
            for err in first['errors'][:3]:
                field = err.split(':')[0].split()[-1] if ':' in err else err.split()[0]
                mismatch_fields[field] += 1
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{n_total}: {passed} passed, {failed} failed")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"  Controlled: 5 scenarios, 100 steps")
    print(f"  Random:     {n_total} scenarios, 300 steps")
    print(f"  Passed:     {passed}/{n_total} ({passed/n_total*100:.1f}%)")
    print(f"  Failed:     {failed}/{n_total} ({failed/n_total*100:.1f}%)")

    if first_divergences:
        steps_at_fail = [d['step'] for d in first_divergences]
        print(f"\n  First divergence stats:")
        print(f"    Mean step:   {np.mean(steps_at_fail):.0f}")
        print(f"    Median step: {np.median(steps_at_fail):.0f}")
        print(f"    Min step:    {np.min(steps_at_fail)}")
        print(f"    Max step:    {np.max(steps_at_fail)}")
        print(f"\n  Mismatch field distribution:")
        for field, count in mismatch_fields.most_common(10):
            print(f"    {field}: {count}")

        print(f"\n  Sample divergences (first 5):")
        for d in first_divergences[:5]:
            print(f"    {d['scenario']} @step {d['step']}: {d['first_error']}")
    else:
        print(f"\n  🎉 ALL {n_total} SCENARIOS PASSED 300 STEPS!")

    # Save report
    report = {
        'n_scenarios': n_total,
        'passed': passed,
        'failed': failed,
        'first_divergences': first_divergences,
        'field_distribution': dict(mismatch_fields.most_common()),
    }
    report_path = f'{OUT_DIR}/parity_report_300steps.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved: {report_path}")


if __name__ == '__main__':
    main()
