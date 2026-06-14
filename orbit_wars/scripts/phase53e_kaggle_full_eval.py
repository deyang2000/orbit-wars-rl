#!/usr/bin/env python3
"""Phase 53E: Full Kaggle evaluation — PPO agent vs community roster.

Usage:
  CUDA_VISIBLE_DEVICES="" python scripts/phase53e_kaggle_full_eval.py --ckpt PATH --games 64
"""
import argparse, importlib, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode
from src.jax_env.orbit_wars_jax import EnvState

P_MAX, M, M_ACT = 48, 10, 16

# ── Best checkpoint from E1 ──
BEST_CKPT = f'{_ROOT}/runs/phase53e_adaptive_e1/checkpoints/best_active_random.pkl'

# ── Opponent roster ──
OPPONENTS = {
    'random': None,  # built-in Kaggle 'random' agent
    'active_random': 'agents.bc_agent',  # dummy — we'll use custom logic
    'heuristic': 'agents.zoo.heuristic_agent',
    'robust': 'agents.zoo.robust_agent',
    'lb1224': 'agents.zoo.lb1224_agent',
    'structured': 'agents.zoo.structured_public_agent',
    'v5_adaptive': 'agents.zoo.v5_adaptive_agent',
    'marco_dg_v3': 'agents.zoo.marco_dg_v3_agent',
    'launch_safety': 'agents.zoo.launch_safety_agent',
    'omega': 'agents.zoo.omega_agent',
    'domination': 'agents.zoo.domination_agent',
}

# Custom active_random agent
def active_random_agent(obs, config=None):
    od = obs.get('observation', obs); planets = od.get('planets', [])
    cand = [p for p in planets if p[1] == 1 and p[5] >= 1]
    if not cand: return {}
    src = cand[np.random.randint(0, len(cand))]
    others = [p for p in planets if p[0] != src[0]]
    if not others: return {}
    tgt = others[np.random.randint(0, len(others))]
    ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
    s = max(1, int(src[5] * np.random.uniform(0.1, 0.5)))
    return [[int(src[0]), float(ang), int(s)]]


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


def hotfix_decode(actions_jax, info, ps, pown, planets_lists, player=0, max_send_frac=1.0):
    stops = np.array(info['stops']); acts = np.array(actions_jax)
    adj = []; m = {'n_adj': 0, 'n_skip': 0, 'n_total': 0}
    for bi in range(acts.shape[0]):
        bgt = ps[bi].copy()
        for i in range(bgt.shape[0]):
            if pown[bi, i] != player: bgt[i] = 0
        al = []
        for pos in range(M):
            if bool(stops[bi, pos]): break
            sid = int(acts[bi, pos, 0]); ang = float(acts[bi, pos, 1]); shp = float(acts[bi, pos, 2])
            if sid < 0 or shp < 1: break
            m['n_total'] += 1; pl = planets_lists[bi]
            sp = next((p for p in pl if int(p[0]) == sid), None)
            if sp is None: break
            si = next(i for i, p in enumerate(pl) if int(p[0]) == sid)
            bt = None; bd = float('inf')
            for p in pl:
                if int(p[0]) == sid: continue
                ta = math.atan2(p[3]-sp[3], p[2]-sp[2])
                ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                if ad < bd: bd = ad; bt = p
            if bt is not None and bt[1] == -1:
                ms = bt[5] + 1
                if bgt[si] < ms: m['n_skip'] += 1; continue
                old = shp; shp = max(shp, ms)
                shp = min(shp, math.floor(bgt[si] * max_send_frac))
                if shp != old: m['n_adj'] += 1
            bgt[si] = max(0, bgt[si] - shp)
            al.append([sid, ang, shp])
        adj.append(al)
    return adj, m


class PPOPolicyAgent:
    def __init__(self, ckpt_path, player=0):
        with open(ckpt_path, 'rb') as f:
            data = pickle.load(f)
        self.params = data['params'] if 'params' in data else data
        self.ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
        self.player = player
        self._rf = None
        self._compiled = False

    def _ensure_compiled(self):
        if self._compiled: return
        @jax.jit
        def _rf(_params, _s, _pe, _ge, _k):
            return sample_actions(_params, _s, self.player, _k,
                                  planet_emb=_pe, global_emb=_ge, hotfix_aware=True)
        dummy_s = _ms(1, P_MAX, np.zeros((1,P_MAX),np.float32), np.zeros((1,P_MAX),np.float32),
                      np.zeros((1,P_MAX),np.float32), np.full((1,P_MAX),-1,np.int32),
                      np.zeros((1,P_MAX),bool))
        dummy_pf = extract_planet_features(dummy_s)
        dummy_gf = extract_global_features(dummy_s, self.player)
        dummy_pe, dummy_ge = _encode(self.ep, dummy_pf, dummy_gf)
        _ = _rf(self.params, dummy_s, dummy_pe, dummy_ge, jax.random.PRNGKey(0))
        jax.block_until_ready(_)
        self._rf = _rf; self._compiled = True

    def __call__(self, obs, config=None):
        od = obs.get('observation', obs); planets = od.get('planets', [])
        if len(planets) == 0: return {}
        self._ensure_compiled()
        pa = np.full((1, P_MAX), -1, np.int32); po = np.full((1, P_MAX), -1, np.int32)
        px = np.zeros((1, P_MAX), np.float32); py = np.zeros((1, P_MAX), np.float32)
        ps_arr = np.zeros((1, P_MAX), np.float32); pactv = np.zeros((1, P_MAX), bool)
        plist = [planets]
        for j, p in enumerate(planets):
            pa[0, j] = int(p[0]); po[0, j] = int(p[1])
            px[0, j] = float(p[2]); py[0, j] = float(p[3])
            ps_arr[0, j] = float(p[5]) if len(p) > 5 else 0; pactv[0, j] = True
        st = _ms(1, P_MAX, px, py, ps_arr, po, pactv, pids=jnp.array(pa))
        pf = extract_planet_features(st); gf = extract_global_features(st, self.player)
        pe_arr, ge_arr = _encode(self.ep, pf, gf)
        jax.block_until_ready((pe_arr[0,0,0], ge_arr[0,0]))
        key = jax.random.PRNGKey(abs(hash(time.time())) % (2**31))
        act_raw, _, _, info = self._rf(self.params, st, pe_arr, ge_arr, key)
        jax.block_until_ready(act_raw[0, 0, 0])
        adj, _ = hotfix_decode(act_raw, info, ps_arr, po, plist, player=self.player)
        return [[int(a[0]), float(a[1]), int(a[2])] for a in adj[0]]


def load_opponent_agent(name):
    """Load a community agent from agents.zoo or agents directory."""
    if name == 'active_random':
        return active_random_agent
    path = OPPONENTS.get(name)
    if path is None:
        return None  # 'random' → use built-in
    try:
        mod = importlib.import_module(path)
        if hasattr(mod, 'agent'):
            return mod.agent
        # Try common patterns
        for attr in ['agent', 'agent_fn', 'get_agent', 'make_agent']:
            if hasattr(mod, attr):
                return getattr(mod, attr)
        # Last resort: try calling the module
        return mod
    except Exception as e:
        print(f"  ⚠️  Failed to load {name}: {e}")
        return None


def run_match(our_agent, opp_agent, n_games, player=0):
    """Run N games in Kaggle env, return W/D/L."""
    from kaggle_environments import make as kgo_make
    wins = draws = losses = errors = 0
    for g in range(n_games):
        try:
            env = kgo_make('orbit_wars', debug=False)
            state = env.reset(num_agents=2)
            done = False
            while not done:
                obs = state[0]
                if obs.get('status', 'ACTIVE') != 'ACTIVE': break
                our_actions = our_agent(obs)
                if opp_agent is None:
                    opp_actions = 'random'
                elif opp_agent == active_random_agent:
                    opp_actions = active_random_agent(
                        {'observation': obs.get('observation', obs).copy()})
                else:
                    try:
                        opp_obs = state[1]
                        if hasattr(opp_obs, 'observation'):
                            opp_obs = opp_obs.observation
                        elif isinstance(opp_obs, dict) and 'observation' in opp_obs:
                            opp_obs = opp_obs['observation']
                        opp_actions = opp_agent(opp_obs, None)
                    except:
                        opp_actions = []
                if player == 0:
                    state = env.step([our_actions, opp_actions])
                else:
                    state = env.step([opp_actions, our_actions])
                if state[0].get('status', 'ACTIVE') != 'ACTIVE':
                    done = True
                    r0 = state[0].get('reward', 0)
                    r = r0 if player == 0 else -r0
                    if r == 1: wins += 1
                    elif r == -1: losses += 1
                    else: draws += 1
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  ⚠️  Game {g} error: {e}")
        if (g + 1) % 32 == 0:
            wr = wins / (g + 1 - errors) * 100 if (g + 1 - errors) > 0 else 0
            print(f"    {g+1}/{n_games}: W={wins} L={losses} D={draws} WR={wr:.1f}%")
    total = n_games - errors
    wr = wins / total * 100 if total > 0 else 0
    return {'wins': wins, 'losses': losses, 'draws': draws, 'errors': errors,
            'wr': wr, 'total': total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default=BEST_CKPT)
    p.add_argument('--games', type=int, default=64)
    p.add_argument('--player', type=int, default=0)
    p.add_argument('--opponents', nargs='*', default=None,
                   help='Specific opponents to test (default: all)')
    args = p.parse_args()

    print(f"=== Phase 53E Kaggle Full Eval ===")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Games per opponent: {args.games}")
    print(f"Player side: {args.player}")

    our_agent = PPOPolicyAgent(args.ckpt, player=args.player)

    opp_list = args.opponents if args.opponents else list(OPPONENTS.keys())
    results = {}

    for opp_name in opp_list:
        print(f"\n--- vs {opp_name} ---")
        t0 = time.perf_counter()
        opp_fn = load_opponent_agent(opp_name) if opp_name != 'random' else None
        if opp_name != 'random' and opp_fn is None and OPPONENTS.get(opp_name) is not None:
            print(f"  ⚠️  Could not load agent, skipping")
            continue
        r = run_match(our_agent, opp_fn, args.games, player=args.player)
        dt = time.perf_counter() - t0
        results[opp_name] = r
        tpg = dt / max(1, r['total'])
        r['time_per_game'] = tpg
        print(f"  Final: WR={r['wr']:.1f}% W={r['wins']} L={r['losses']} "
              f"D={r['draws']} errors={r['errors']} time={dt:.0f}s ({tpg:.1f}s/game)")

    print(f"\n{'='*70}")
    print(f"{'Opponent':<20s} {'WR':>7s} {'W':>4s} {'L':>4s} {'D':>4s} {'Games':>6s}")
    print(f"{'-'*70}")
    for opp_name in opp_list:
        if opp_name not in results: continue
        r = results[opp_name]
        print(f"{opp_name:<20s} {r['wr']:>6.1f}% {r['wins']:>4d} {r['losses']:>4d} "
              f"{r['draws']:>4d} {r['total']:>6d}")

    # Save results
    out_path = f'{_ROOT}/results/phase53e_kaggle_eval.json'
    with open(out_path, 'w') as f:
        import json
        json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
