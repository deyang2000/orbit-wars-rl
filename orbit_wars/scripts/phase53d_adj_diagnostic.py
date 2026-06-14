#!/usr/bin/env python3
"""Phase 53D2: Hotfix adj=0 diagnostic — compare BC/sp_v6/D1 decode behavior.

Fixes B_ENV states, runs each policy through them, records hotfix metrics.
"""
import collections, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import (EnvState, init_state_from_python,
                                         step_batched, stack_env_states)
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

P_MAX, M, M_ACT = 48, 10, 16
B_ENV = 32  # diagnostic batch size
MAX_SEND_FRAC = 1.0

CKPTS = {
    'BC_baseline': f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl',
    'sp_v6@54K': f'{_ROOT}/runs/phase53c_sp_v6/checkpoints/ckpt_0054369.pkl',
    'sp_v6@511K': f'{_ROOT}/runs/phase53c_sp_v6/checkpoints/ckpt_final.pkl',
    'D1_final': f'{_ROOT}/runs/phase53d_league_d1_from50k/checkpoints/ckpt_final.pkl',
}


def _ms(Bv, Pv, px, py, pships, powner, pactive, pids=None):
    if pids is None: pids = jnp.full((Bv, Pv), -1, jnp.int32)
    return EnvState(
        planets_id=pids, planets_owner=powner, planets_x=px, planets_y=py,
        planets_radius=jnp.ones((Bv, Pv), jnp.float32)*5, planets_ships=pships,
        planets_production=jnp.ones((Bv, Pv), jnp.float32)*3, planets_active=pactive,
        planets_initial_x=px, planets_initial_y=py,
        comet_planet_ids=jnp.zeros((Bv, 0, 4, 0), jnp.int32),
        comet_path_x=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_y=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_len=jnp.zeros((Bv, 0), jnp.int32),
        comet_ships=jnp.zeros((Bv, 0), jnp.float32),
        comet_spawn_step=jnp.zeros((Bv, 0), jnp.int32),
        comet_path_index=jnp.zeros((Bv, 0), jnp.int32),
        fleets_id=jnp.full((Bv, 1), -1, jnp.int32), fleets_owner=jnp.full((Bv, 1), -1, jnp.int32),
        fleets_x=jnp.zeros((Bv, 1), jnp.float32), fleets_y=jnp.zeros((Bv, 1), jnp.float32),
        fleets_angle=jnp.zeros((Bv, 1), jnp.float32), fleets_ships=jnp.zeros((Bv, 1), jnp.float32),
        fleets_from_planet=jnp.zeros((Bv, 1), jnp.int32), fleets_active=jnp.zeros((Bv, 1), bool),
        step=jnp.zeros((Bv,), jnp.int32), done=jnp.zeros((Bv,), bool),
        winner=jnp.zeros((Bv,), jnp.int32), next_fleet_id=jnp.zeros((Bv,), jnp.int32),
        angular_velocity=jnp.full((Bv,), 0.035, jnp.float32),
        max_ship_speed=jnp.full((Bv,), 10.0, jnp.float32),
        episode_steps=jnp.full((Bv,), 300, jnp.int32))


def hotfix_diagnostic(actions_jax, info, ps, pown, planets_lists, player=0, max_send_frac=1.0):
    """Extended hotfix decode with detailed diagnostics."""
    stops = np.array(info['stops']); acts = np.array(actions_jax)
    adj = []
    stats = {
        'n_adj': 0, 'n_skip': 0, 'n_total': 0,
        'neutral_targets': 0, 'capture_sufficient': 0, 'insufficient_ships': 0,
        'raw_sends': [], 'adjusted_sends': [], 'min_send_triggers': 0,
    }
    for bi in range(acts.shape[0]):
        bgt = ps[bi].copy()
        for i in range(bgt.shape[0]):
            if pown[bi, i] != player: bgt[i] = 0
        al = []
        for pos in range(M):
            if bool(stops[bi, pos]): break
            sid = int(acts[bi, pos, 0]); ang = float(acts[bi, pos, 1])
            shp = float(acts[bi, pos, 2])
            if sid < 0 or shp < 1: break
            stats['n_total'] += 1; pl = planets_lists[bi]
            sp = next((p for p in pl if int(p[0]) == sid), None)
            if sp is None: break
            si = next(i for i, p in enumerate(pl) if int(p[0]) == sid)
            stats['raw_sends'].append(shp)

            bt = None; bd = float('inf')
            for p in pl:
                if int(p[0]) == sid: continue
                ta = math.atan2(p[3]-sp[3], p[2]-sp[2])
                ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                if ad < bd: bd = ad; bt = p

            if bt is not None and bt[1] == -1:  # neutral target
                stats['neutral_targets'] += 1
                ms = bt[5] + 1
                if ms > 1:  # neutral has ships → need to overpower
                    stats['min_send_triggers'] += 1
                if bgt[si] < ms:
                    stats['n_skip'] += 1; stats['insufficient_ships'] += 1
                    continue
                if shp >= ms:
                    stats['capture_sufficient'] += 1
                old = shp; shp = max(shp, ms)
                shp = min(shp, math.floor(bgt[si] * max_send_frac))
                if shp != old:
                    stats['n_adj'] += 1
            bgt[si] = max(0, bgt[si] - shp)
            stats['adjusted_sends'].append(shp)
            al.append([sid, ang, shp])
        adj.append(al)
    return adj, stats


def load_params(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data['params'] if isinstance(data, dict) and 'params' in data else data


def main():
    from kaggle_environments import make as kgo_make

    print("=== Phase 53D2: Hotfix adj=0 Diagnostic ===\n")

    # Collect fixed batch of states
    print("Collecting fixed state batch...")
    np.random.seed(42)
    envs = [kgo_make('orbit_wars', debug=False) for _ in range(B_ENV)]
    py_states = [e.reset(num_agents=2) for e in envs]

    # Run a few random steps to get interesting mid-game states
    for step in range(5):
        for i, e in enumerate(envs):
            if py_states[i][0].get('status', 'ACTIVE') != 'ACTIVE':
                continue
            obs = py_states[i][0]; od = obs.get('observation', obs)
            planets = od.get('planets', [])
            # Random moves for both sides
            p0_acts = []; p1_acts = []
            for player, acts in [(0, p0_acts), (1, p1_acts)]:
                cand = [p for p in planets if p[1] == player and p[5] >= 1]
                if cand:
                    src = cand[np.random.randint(0, len(cand))]
                    others = [p for p in planets if p[0] != src[0]]
                    if others:
                        tgt = others[np.random.randint(0, len(others))]
                        ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                        s = max(1, int(src[5] * np.random.uniform(0.1, 0.5)))
                        acts.append([int(src[0]), float(ang), int(s)])
            py_states[i] = envs[i].step([p0_acts, p1_acts])
            if py_states[i][0].get('status', 'ACTIVE') != 'ACTIVE':
                py_states[i] = envs[i].reset(num_agents=2)

    # Build fixed JAX states
    jax_states = []
    for s in py_states:
        obs = s[0]; od = obs.get('observation', obs)
        planets = od.get('planets', []); fleets = od.get('fleets', [])
        js = init_state_from_python(planets, fleets, step=0, max_planets=P_MAX,
                                     max_fleets=128, batch_size=1)
        jax_states.append(js)
    state = stack_env_states(jax_states)
    plists = []
    for b in range(B_ENV):
        pid = np.array(state.planets_id); pown = np.array(state.planets_owner)
        px_arr = np.array(state.planets_x); py_arr = np.array(state.planets_y)
        ps_arr = np.array(state.planets_ships); pp_arr = np.array(state.planets_production)
        prad = np.array(state.planets_radius); pact = np.array(state.planets_active)
        planets = []
        for p_idx in range(P_MAX):
            if not pact[b, p_idx]: continue
            planets.append([int(pid[b, p_idx]), int(pown[b, p_idx]),
                           float(px_arr[b, p_idx]), float(py_arr[b, p_idx]),
                           float(prad[b, p_idx]), int(ps_arr[b, p_idx]),
                           int(pp_arr[b, p_idx])])
        plists.append(planets)

    ps_np = np.array(state.planets_ships); po_np = np.array(state.planets_owner)

    # Compute features once
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    pf = extract_planet_features(state)
    gf = extract_global_features(state, player=0)
    pe_arr, ge_arr = _encode(ep, pf, gf)
    jax.block_until_ready((pe_arr[0, 0, 0], ge_arr[0, 0]))

    print(f"  B={B_ENV} states, planet_counts={[len(pl) for pl in plists[:5]]}...\n")

    # Test each checkpoint
    key = jax.random.PRNGKey(42)
    results = {}

    for ckpt_name, ckpt_path in CKPTS.items():
        if not os.path.exists(ckpt_path):
            print(f"⚠️  {ckpt_name}: NOT FOUND ({ckpt_path})")
            continue

        print(f"--- {ckpt_name} ---")
        params = load_params(ckpt_path)

        @jax.jit
        def _rf(_params, _s, _pe, _ge, _k):
            return sample_actions(_params, _s, 0, _k, planet_emb=_pe,
                                  global_emb=_ge, hotfix_aware=True)

        act_raw, tlp, _, info = _rf(params, state, pe_arr, ge_arr, key)
        jax.block_until_ready((act_raw[0, 0, 0], tlp[0]))

        adj, stats = hotfix_diagnostic(act_raw, info, ps_np, po_np, plists,
                                        player=0, max_send_frac=MAX_SEND_FRAC)

        # Compute aggregate metrics
        raw_sends = np.array(stats['raw_sends'])
        adj_sends = np.array(stats['adjusted_sends'])
        n_total = max(1, stats['n_total'])
        n_neutral = max(1, stats['neutral_targets'])

        r = {
            'n_total': stats['n_total'],
            'n_adj': stats['n_adj'],
            'adj_rate': stats['n_adj'] / n_total * 100,
            'n_skip': stats['n_skip'],
            'skip_rate': stats['n_skip'] / n_total * 100,
            'neutral_targets': stats['neutral_targets'],
            'neutral_rate': stats['neutral_targets'] / n_total * 100,
            'capture_sufficient': stats['capture_sufficient'],
            'capture_suff_rate': stats['capture_sufficient'] / n_neutral * 100,
            'insufficient_ships': stats['insufficient_ships'],
            'min_send_triggers': stats['min_send_triggers'],
            'raw_send_mean': float(np.mean(raw_sends)) if len(raw_sends) else 0,
            'raw_send_std': float(np.std(raw_sends)) if len(raw_sends) else 0,
            'adj_send_mean': float(np.mean(adj_sends)) if len(adj_sends) else 0,
            'adj_send_std': float(np.std(adj_sends)) if len(adj_sends) else 0,
            'launches_per_env': [len(a) for a in adj],
            'avg_launches': np.mean([len(a) for a in adj]),
        }

        results[ckpt_name] = r

        print(f"  launches:   {r['n_total']:6d} total, {r['avg_launches']:.1f}/env")
        print(f"  adj:        {r['n_adj']:6d} ({r['adj_rate']:.1f}%)")
        print(f"  skip:       {r['n_skip']:6d} ({r['skip_rate']:.1f}%)")
        print(f"  neutral:    {r['neutral_targets']:6d} ({r['neutral_rate']:.1f}%)")
        print(f"  cap_suff:   {r['capture_sufficient']:6d} ({r['capture_suff_rate']:.1f}% of neutral)")
        print(f"  insuff:     {r['insufficient_ships']:6d}")
        print(f"  min_trig:   {r['min_send_triggers']:6d} (neutral has ships → need overpower)")
        print(f"  raw_send:   {r['raw_send_mean']:.1f} ± {r['raw_send_std']:.1f}")
        print(f"  adj_send:   {r['adj_send_mean']:.1f} ± {r['adj_send_std']:.1f}")
        print()

    # Comparison table
    if len(results) >= 2:
        print("=== Comparison ===")
        header = f"{'Metric':<25s}"
        for name in results:
            header += f" {name:>18s}"
        print(header)
        print("-" * len(header))

        metrics = ['n_total', 'n_adj', 'adj_rate', 'neutral_targets', 'neutral_rate',
                   'capture_sufficient', 'capture_suff_rate', 'min_send_triggers',
                   'raw_send_mean', 'adj_send_mean', 'avg_launches']
        for m in metrics:
            row = f"{m:<25s}"
            for name in results:
                val = results[name].get(m, '-')
                if isinstance(val, float):
                    row += f" {val:18.2f}"
                else:
                    row += f" {str(val):>18s}"
            print(row)

    # Conclusion
    print("\n=== Conclusion ===")
    bc = results.get('BC_baseline', {})
    sp_early = results.get('sp_v6@54K', {})
    sp_final = results.get('sp_v6@511K', {})
    d1 = results.get('D1_final', {})

    if bc:
        print(f"BC baseline adj_rate: {bc.get('adj_rate', 0):.1f}% (reference)")
    if sp_early:
        print(f"sp_v6@54K adj_rate:  {sp_early.get('adj_rate', 0):.1f}%")
    if sp_final:
        print(f"sp_v6@511K adj_rate: {sp_final.get('adj_rate', 0):.1f}%")
    if d1:
        print(f"D1 final adj_rate:   {d1.get('adj_rate', 0):.1f}%")

    # Root cause hypothesis
    if bc and sp_early:
        bc_adj = bc.get('adj_rate', 0)
        sp_adj = sp_early.get('adj_rate', 0)
        bc_neutral = bc.get('neutral_rate', 0)
        sp_neutral = sp_early.get('neutral_rate', 0)

        if bc_adj > 5 and sp_adj < 1:
            print("\n🔥 adj DROPPED: BC has adj but sp_v6/D1 does not.")
            if sp_early.get('capture_suff_rate', 0) > 80:
                print("   But capture_sufficient is high → policy internalized hotfix behavior.")
                print("   Conclusion: adj=0 is EXPECTED for strong policies.")
            else:
                print("   capture_sufficient is LOW → hotfix/decoder path may be BROKEN.")
                print("   Conclusion: investigate hotfix_decode_for_player logic.")

        if bc_neutral > 10 and sp_neutral < 2:
            print("\n🔥 NEUTRAL TARGETS DROPPED: policy stopped targeting neutrals.")
            print("   Possible: policy overfits to self-play and ignores neutrals.")


if __name__ == '__main__':
    main()
