#!/usr/bin/env python3
"""Preflight check: verify all opponents work before full eval.

Runs 2 games vs each opponent. If opponent returns empty actions or
all games error out, flags it. Only proceed to 64-game eval if all pass.
"""
import importlib, math, os, pickle, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode
from src.jax_env.orbit_wars_jax import EnvState

OPPONENTS = {
    'active_random': None,
    'heuristic': 'agents.zoo.heuristic_agent',
    'robust': 'agents.zoo.robust_agent',
    'lb1224': 'agents.zoo.lb1224_agent',
    'structured': 'agents.zoo.structured_public_agent',
    'v5_adaptive': 'agents.zoo.v5_adaptive_agent',
    'marco_dg_v3': 'agents.zoo.marco_dg_v3_agent',
}


def active_random_agent(obs, config=None):
    od = obs.get('observation', obs); planets = od.get('planets', [])
    cand = [p for p in planets if p[1] == 1 and p[5] >= 1]
    if not cand: return []
    src = cand[np.random.randint(0, len(cand))]
    others = [p for p in planets if p[0] != src[0]]
    if not others: return []
    tgt = others[np.random.randint(0, len(others))]
    ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
    return [[int(src[0]), float(ang), max(1, int(src[5] * 0.3))]]


def load_agent(name):
    if name == 'active_random':
        return active_random_agent
    path = OPPONENTS.get(name)
    if path is None:
        return None
    mod = importlib.import_module(path)
    if hasattr(mod, 'agent'):
        return mod.agent
    return None


def main():
    from kaggle_environments import make as kgo_make
    import jax, jax.numpy as jnp

    ckpt =f'{_ROOT}/runs/phase53e_adaptive_e1/checkpoints/best_active_random.pkl'
    with open(ckpt, 'rb') as f:
        data = pickle.load(f)
    params = data['params'] if isinstance(data, dict) else data
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    P_MAX, M, M_ACT = 48, 10, 16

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

    def our_agent(obs):
        od = obs.get('observation', obs); planets = od.get('planets', [])
        if not planets: return []
        n = len(planets)
        pa = np.full((1, P_MAX), -1, np.int32); po = np.full((1, P_MAX), -1, np.int32)
        px = np.zeros((1, P_MAX), np.float32); py = np.zeros((1, P_MAX), np.float32)
        ps = np.zeros((1, P_MAX), np.float32); pa_arr = np.zeros((1, P_MAX), bool)
        for j, p in enumerate(planets):
            pa[0,j]=int(p[0]); po[0,j]=int(p[1]); px[0,j]=float(p[2]); py[0,j]=float(p[3])
            ps[0,j]=float(p[5]) if len(p)>5 else 0; pa_arr[0,j]=True
        st = _ms(1, P_MAX, px, py, ps, po, pa_arr)
        pf = extract_planet_features(st); gf = extract_global_features(st, 0)
        pe_arr, ge_arr = _encode(ep, pf, gf)
        jax.block_until_ready((pe_arr[0,0,0], ge_arr[0,0]))
        act_raw, _, _, info = sample_actions(params, st, 0, jax.random.PRNGKey(42),
                                              planet_emb=pe_arr, global_emb=ge_arr, hotfix_aware=True)
        jax.block_until_ready(act_raw[0,0,0])
        stops = np.array(info['stops']); acts = np.array(act_raw)
        result = []
        for pos in range(M):
            if bool(stops[0,pos]): break
            sid = int(acts[0,pos,0]); ang = float(acts[0,pos,1]); shp = float(acts[0,pos,2])
            if sid < 0 or shp < 1: break
            result.append([sid, ang, int(shp)])
        return result

    print("=== Phase53E Kaggle Preflight ===")
    all_ok = True

    for opp_name in ['active_random'] + [n for n in OPPONENTS if n != 'active_random']:
        print(f"\n--- {opp_name} ---")
        opp_fn = load_agent(opp_name)
        if opp_fn is None:
            print(f"  ❌ FAIL: agent not found")
            all_ok = False; continue

        wins = draws = losses = errors = 0
        has_actions = False

        for g in range(2):
            try:
                env = kgo_make('orbit_wars', debug=False)
                state = env.reset(num_agents=2)
                done = False; step = 0
                while not done and step < 300:
                    obs = state[0]
                    if obs.get('status', 'ACTIVE') != 'ACTIVE': break
                    our = our_agent(obs)
                    if opp_fn == active_random_agent:
                        opp_obs = state[1]
                        if hasattr(opp_obs, 'observation'): opp_obs = opp_obs.observation
                        elif isinstance(opp_obs, dict): opp_obs = opp_obs.get('observation', opp_obs)
                        opp_act = active_random_agent({'observation': opp_obs})
                    else:
                        opp_obs = state[1]
                        if hasattr(opp_obs, 'observation'): opp_obs = opp_obs.observation
                        elif isinstance(opp_obs, dict): opp_obs = opp_obs.get('observation', opp_obs)
                        opp_act = opp_fn(opp_obs, None)
                    if opp_act and len(opp_act) > 0:
                        has_actions = True
                    state = env.step([our, opp_act])
                    if state[0].get('status', 'ACTIVE') != 'ACTIVE':
                        done = True
                        r = state[0].get('reward', 0)
                        if r == 1: wins += 1
                        elif r == -1: losses += 1
                        else: draws += 1
                    step += 1
            except Exception as e:
                errors += 1
                print(f"  ⚠️  Game {g} error: {e}")

        total = 2 - errors
        wr = wins / total * 100 if total > 0 else 0
        if not has_actions:
            print(f"  ❌ FAIL: opponent never produced actions (empty list every step)")
            all_ok = False
        elif errors >= 2:
            print(f"  ❌ FAIL: all games errored")
            all_ok = False
        elif wr == 100 and total > 0:
            print(f"  ⚠️  WARNING: 100% WR in 2 games (may be real or may be broken opponent)")
        elif wr == 0 and total > 0:
            print(f"  ⚠️  WARNING: 0% WR in 2 games (policy may be broken)")
        else:
            print(f"  ✅ PASS: W={wins} L={losses} D={draws} errors={errors} has_actions={has_actions}")

    print(f"\n{'='*50}")
    print(f"{'✅ ALL PASS — ready for full eval' if all_ok else '❌ FIX ISSUES before full eval'}")


if __name__ == '__main__':
    main()
