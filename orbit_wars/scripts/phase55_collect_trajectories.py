#!/usr/bin/env python3
"""Phase 55: Collect real Kaggle game trajectories for gap analysis.

Records per-step metrics for our policy vs community agents.
Output: JSONL with one line per game, including per-step stats.
"""
import importlib, json, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode
from src.jax_env.orbit_wars_jax import EnvState

P_MAX, M, M_ACT = 48, 10, 16
OUT_DIR = f'{_ROOT}/data/phase55_trajectories'
os.makedirs(OUT_DIR, exist_ok=True)

OPPONENTS = {
    'heuristic': 'agents.zoo.heuristic_agent',
    'robust': 'agents.zoo.robust_agent',
    'lb1224': 'agents.zoo.lb1224_agent',
}


def _ms(Bv, Pv, px, py, pships, powner, pactive):
    return EnvState(
        planets_id=jnp.full((Bv, Pv), -1, jnp.int32),
        planets_owner=jnp.array(powner), planets_x=jnp.array(px), planets_y=jnp.array(py),
        planets_radius=jnp.ones((Bv, Pv), jnp.float32)*5, planets_ships=jnp.array(pships),
        planets_production=jnp.ones((Bv, Pv), jnp.float32)*3, planets_active=jnp.array(pactive),
        planets_initial_x=jnp.array(px), planets_initial_y=jnp.array(py),
        comet_planet_ids=jnp.zeros((Bv,0,4,0), jnp.int32),
        comet_path_x=jnp.zeros((Bv,0,4,0), jnp.float32),
        comet_path_y=jnp.zeros((Bv,0,4,0), jnp.float32),
        comet_path_len=jnp.zeros((Bv,0), jnp.int32),
        comet_ships=jnp.zeros((Bv,0), jnp.float32),
        comet_spawn_step=jnp.zeros((Bv,0), jnp.int32),
        comet_path_index=jnp.zeros((Bv,0), jnp.int32),
        fleets_id=jnp.full((Bv,1), -1, jnp.int32), fleets_owner=jnp.full((Bv,1), -1, jnp.int32),
        fleets_x=jnp.zeros((Bv,1), jnp.float32), fleets_y=jnp.zeros((Bv,1), jnp.float32),
        fleets_angle=jnp.zeros((Bv,1), jnp.float32), fleets_ships=jnp.zeros((Bv,1), jnp.float32),
        fleets_from_planet=jnp.zeros((Bv,1), jnp.int32), fleets_active=jnp.zeros((Bv,1), bool),
        step=jnp.zeros((Bv,), jnp.int32), done=jnp.zeros((Bv,), bool),
        winner=jnp.zeros((Bv,), jnp.int32), next_fleet_id=jnp.zeros((Bv,), jnp.int32),
        angular_velocity=jnp.full((Bv,), 0.035, jnp.float32),
        max_ship_speed=jnp.full((Bv,), 10.0, jnp.float32),
        episode_steps=jnp.full((Bv,), 300, jnp.int32))


def load_opponent(name):
    path = OPPONENTS.get(name)
    if not path: return None
    mod = importlib.import_module(path)
    return getattr(mod, 'agent', None)


def extract_step_metrics(planets, fleets, player):
    """Extract per-step behavioral metrics."""
    my_planets = [p for p in planets if p[1] == player]
    enemy_planets = [p for p in planets if p[1] == 1 - player]
    neutral_planets = [p for p in planets if p[1] == -1]
    my_fleets = [f for f in fleets if f[1] == player]
    enemy_fleets = [f for f in fleets if f[1] == 1 - player]

    return {
        'step': 0,  # filled by caller
        'n_my_planets': len(my_planets),
        'n_enemy_planets': len(enemy_planets),
        'n_neutral_planets': len(neutral_planets),
        'my_total_ships': sum(p[5] for p in my_planets),
        'enemy_total_ships': sum(p[5] for p in enemy_planets),
        'neutral_total_ships': sum(p[5] for p in neutral_planets),
        'my_production': sum(p[6] for p in my_planets),
        'enemy_production': sum(p[6] for p in enemy_planets),
        'n_my_fleets': len(my_fleets),
        'n_enemy_fleets': len(enemy_fleets),
        'my_fleet_ships': sum(f[6] if len(f) > 6 else 0 for f in my_fleets),
        'enemy_fleet_ships': sum(f[6] if len(f) > 6 else 0 for f in enemy_fleets),
    }


def analyze_actions(our_actions, opp_actions, planets, player):
    """Analyze action characteristics."""
    my_planets = {p[0]: p for p in planets if p[1] == player}
    enemy_planets = {p[0]: p for p in planets if p[1] == 1 - player}
    neutral_planets = {p[0]: p for p in planets if p[1] == -1}

    n_launches = len(our_actions) if our_actions else 0
    n_opp_launches = len(opp_actions) if opp_actions else 0

    # Classify our targets
    enemy_targets = 0; neutral_targets = 0; self_targets = 0; unknown_targets = 0
    sources_used = set()
    total_send = 0; total_budget = 0

    for act in (our_actions or []):
        if isinstance(act, dict):
            src = act.get('origin', act.get('ship_count', 0))
            ships = act.get('ship_count', act.get('ships', 0))
            dst = act.get('destination', 0)
        else:
            src, ang_or_dst, ships = int(act[0]), float(act[1]), int(act[2]) if len(act) > 2 else 0
            # Find target by closest angle
            sp = my_planets.get(src)
            if sp:
                best_dst, best_dist = None, float('inf')
                for pid, p in {**enemy_planets, **neutral_planets}.items():
                    ta = math.atan2(p[3]-sp[3], p[2]-sp[2])
                    ad = abs(ta - ang_or_dst); ad = min(ad, 2*math.pi-ad)
                    if ad < best_dist: best_dist = ad; best_dst = pid
                dst = best_dst
            else:
                dst = None

        sources_used.add(src)
        total_send += ships
        if src in my_planets: total_budget += my_planets[src][5]

        if dst in enemy_planets: enemy_targets += 1
        elif dst in neutral_planets: neutral_targets += 1
        elif dst in my_planets: self_targets += 1
        else: unknown_targets += 1

    total_actions = n_launches + n_opp_launches
    return {
        'n_launches': n_launches,
        'n_opp_launches': n_opp_launches,
        'enemy_target_rate': enemy_targets / max(1, n_launches),
        'neutral_target_rate': neutral_targets / max(1, n_launches),
        'multi_source_rate': len(sources_used) / max(1, n_launches) if n_launches > 0 else 0,
        'avg_send_frac': total_send / max(1, total_budget) if total_budget > 0 else 0,
        'total_send': total_send,
        'n_sources': len(sources_used),
    }


def main():
    from kaggle_environments import make as kgo_make

    # Load our best checkpoint
    ckpt_paths = [
        f'{_ROOT}/runs/phase53e_adaptive_e1/checkpoints/best_active_random.pkl',
        f'{_ROOT}/runs/phase54b_rb_e1/checkpoints/best_rule_avg.pkl',
        f'{_ROOT}/runs/phase54b_rb_e1/checkpoints/best_worst_wr.pkl',
    ]
    ckpt_path = ckpt_paths[0]
    for cp in ckpt_paths:
        if os.path.exists(cp): ckpt_path = cp; break

    print(f"Loading checkpoint: {ckpt_path}")
    with open(ckpt_path, 'rb') as f:
        data = pickle.load(f)
    params = data['params'] if isinstance(data, dict) else data
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    # Pre-compile JAX forward
    print("Pre-compiling JAX forward...")
    dummy_s = _ms(1, P_MAX, np.zeros((1,P_MAX),np.float32), np.zeros((1,P_MAX),np.float32),
                  np.zeros((1,P_MAX),np.float32), np.full((1,P_MAX),-1,np.int32),
                  np.zeros((1,P_MAX),bool))
    dummy_pf = extract_planet_features(dummy_s); dummy_gf = extract_global_features(dummy_s, 0)
    dummy_pe, dummy_ge = _encode(ep, dummy_pf, dummy_gf)

    @jax.jit
    def _rf(_p,_s,_pe,_ge,_k):
        return sample_actions(_p,_s,0,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
    _ = _rf(params, dummy_s, dummy_pe, dummy_ge, jax.random.PRNGKey(0))
    jax.block_until_ready(_)
    print("  compiled OK")

    def our_agent(obs):
        od = obs.get('observation', obs); planets = od.get('planets', [])
        if not planets: return []
        n = len(planets)
        pa = np.full((1,P_MAX),-1,np.int32); po = np.full((1,P_MAX),-1,np.int32)
        px = np.zeros((1,P_MAX),np.float32); py = np.zeros((1,P_MAX),np.float32)
        ps = np.zeros((1,P_MAX),np.float32); pa_arr = np.zeros((1,P_MAX),bool)
        for j, p in enumerate(planets):
            pa[0,j]=int(p[0]); po[0,j]=int(p[1]); px[0,j]=float(p[2]); py[0,j]=float(p[3])
            ps[0,j]=float(p[5]) if len(p)>5 else 0; pa_arr[0,j]=True
        st = _ms(1, P_MAX, px, py, ps, po, pa_arr)
        pf = extract_planet_features(st); gf = extract_global_features(st, 0)
        pe_arr, ge_arr = _encode(ep, pf, gf)
        jax.block_until_ready((pe_arr[0,0,0], ge_arr[0,0]))
        act_raw, _, _, info = _rf(params, st, pe_arr, ge_arr, jax.random.PRNGKey(abs(hash(time.time()))%(2**31)))
        jax.block_until_ready(act_raw[0,0,0])
        stops = np.array(info['stops']); acts = np.array(act_raw)
        result = []
        for pos in range(M):
            if bool(stops[0,pos]): break
            sid = int(acts[0,pos,0]); ang = float(acts[0,pos,1]); shp = float(acts[0,pos,2])
            if sid < 0 or shp < 1: break
            result.append([sid, ang, int(shp)])
        return result

    GAMES_PER = 100

    for opp_name in ['heuristic', 'robust', 'lb1224']:
        print(f"\n{'='*60}")
        print(f"Collecting {GAMES_PER} games vs {opp_name}...")
        opp_fn = load_opponent(opp_name)
        if opp_fn is None:
            print(f"  ❌ Could not load {opp_name}")
            continue

        out_path = f'{OUT_DIR}/trajectories_{opp_name}.jsonl'
        games = []
        t0 = time.perf_counter()

        for g in range(GAMES_PER):
            try:
                env = kgo_make('orbit_wars', debug=False)
                state = env.reset(num_agents=2)

                game_data = {
                    'game_id': g, 'opponent': opp_name,
                    'steps': [], 'actions': [], 'outcome': '?',
                }
                step_count = 0
                first_neutral_cap = None
                first_enemy_attack = None

                while True:
                    obs = state[0]
                    if obs.get('status', 'ACTIVE') != 'ACTIVE': break

                    od = obs.get('observation', obs)
                    planets = od.get('planets', [])
                    fleets = od.get('fleets', [])
                    step = od.get('step', step_count)

                    # Our actions
                    our = our_agent(obs)

                    # Opponent actions
                    opp_obs = state[1]
                    if hasattr(opp_obs, 'observation'): opp_obs = opp_obs.observation
                    elif isinstance(opp_obs, dict): opp_obs = opp_obs.get('observation', opp_obs)
                    opp = opp_fn(opp_obs, None) or []

                    # Step metrics
                    sm = extract_step_metrics(planets, fleets, player=0)
                    sm['step'] = step_count
                    game_data['steps'].append(sm)

                    # Action analysis
                    am = analyze_actions(our, opp, planets, player=0)
                    am['step'] = step_count
                    game_data['actions'].append(am)

                    # Track first events
                    if first_neutral_cap is None and am['n_launches'] > 0:
                        if am['neutral_target_rate'] > 0:
                            first_neutral_cap = step_count
                    if first_enemy_attack is None:
                        opp_od = opp_obs.get('observation', opp_obs) if isinstance(opp_obs, dict) else opp_obs
                        opp_planets = opp_od.get('planets', []) if isinstance(opp_od, dict) else []
                        if opp and len(opp) > 0:
                            first_enemy_attack = step_count

                    state = env.step([our, opp])
                    step_count += 1

                    if state[0].get('status', 'ACTIVE') != 'ACTIVE':
                        r = state[0].get('reward', 0)
                        game_data['outcome'] = 'W' if r == 1 else ('L' if r == -1 else 'D')
                        break

                game_data['total_steps'] = step_count
                game_data['first_neutral_cap'] = first_neutral_cap
                game_data['first_enemy_attack'] = first_enemy_attack

                # Summary stats
                steps = game_data['steps']
                actions = game_data['actions']
                if steps:
                    game_data['summary'] = {
                        'final_my_planets': steps[-1]['n_my_planets'],
                        'final_enemy_planets': steps[-1]['n_enemy_planets'],
                        'final_my_ships': steps[-1]['my_total_ships'],
                        'final_enemy_ships': steps[-1]['enemy_total_ships'],
                        'max_my_planets': max(s['n_my_planets'] for s in steps),
                        'max_enemy_planets': max(s['n_enemy_planets'] for s in steps),
                        'total_launches': sum(a['n_launches'] for a in actions),
                        'total_opp_launches': sum(a['n_opp_launches'] for a in actions),
                        'avg_enemy_target_rate': np.mean([a['enemy_target_rate'] for a in actions if a['n_launches'] > 0]) if any(a['n_launches'] > 0 for a in actions) else 0,
                        'avg_neutral_target_rate': np.mean([a['neutral_target_rate'] for a in actions if a['n_launches'] > 0]) if any(a['n_launches'] > 0 for a in actions) else 0,
                        'avg_multi_source': np.mean([a['multi_source_rate'] for a in actions if a['n_launches'] > 0]) if any(a['n_launches'] > 0 for a in actions) else 0,
                        'avg_launches_per_step': np.mean([a['n_launches'] for a in actions]),
                        'opp_avg_launches_per_step': np.mean([a['n_opp_launches'] for a in actions]),
                    }

                games.append(game_data)

                if (g + 1) % 25 == 0:
                    wins = sum(1 for gg in games if gg['outcome'] == 'W')
                    print(f"  {g+1}/{GAMES_PER}: W={wins} L={g+1-wins} WR={wins/(g+1)*100:.1f}%")

            except Exception as e:
                print(f"  ⚠️  Game {g} error: {e}")
                continue

        dt = time.perf_counter() - t0
        wins = sum(1 for gg in games if gg['outcome'] == 'W')
        losses = sum(1 for gg in games if gg['outcome'] == 'L')

        # Save
        with open(out_path, 'w') as f:
            for gg in games:
                f.write(json.dumps(gg) + '\n')

        print(f"  Done: {len(games)} games, W={wins} L={losses} WR={wins/max(1,len(games))*100:.1f}% in {dt:.0f}s")
        print(f"  Saved: {out_path}")

    print(f"\n=== All trajectories saved to {OUT_DIR} ===")


if __name__ == '__main__':
    main()
