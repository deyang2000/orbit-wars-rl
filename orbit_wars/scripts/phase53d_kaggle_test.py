#!/usr/bin/env python3
"""Kaggle agent wrapper for PPO-trained PairPolicy + hotfix decoder.

Usage in Kaggle env:
  from agents.ppo_pairpolicy_agent import agent as ppo_agent
  env.run([ppo_agent, 'random'])

Or standalone test:
  python scripts/phase53d_kaggle_test.py --ckpt PATH --opponent random --games 64
"""
import argparse, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode
from src.jax_env.orbit_wars_jax import EnvState

# ── Minimal state builder (matches training) ──
P_MAX = 48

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


def hotfix_decode_for_player(actions_jax, info, ps, pown, planets_lists, player=0, max_send_frac=1.0):
    stops = np.array(info['stops']); acts = np.array(actions_jax)
    adj = []
    for bi in range(acts.shape[0]):
        bgt = ps[bi].copy()
        for i in range(bgt.shape[0]):
            if pown[bi, i] != player: bgt[i] = 0
        al = []
        for pos in range(acts.shape[1]):
            if bool(stops[bi, pos]): break
            sid = int(acts[bi, pos, 0]); ang = float(acts[bi, pos, 1])
            shp = float(acts[bi, pos, 2])
            if sid < 0 or shp < 1: break
            pl = planets_lists[bi]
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
                if bgt[si] < ms: continue
                old = shp; shp = max(shp, ms)
                shp = min(shp, math.floor(bgt[si] * max_send_frac))
            bgt[si] = max(0, bgt[si] - shp)
            al.append([sid, ang, shp])
        adj.append(al)
    return adj


# ── Kaggle agent wrapper ──
class PPOPairPolicyAgent:
    """Thin wrapper: Kaggle observation → JAX forward → actions dict."""

    def __init__(self, ckpt_path, player=0, max_send_frac=1.0):
        with open(ckpt_path, 'rb') as f:
            data = pickle.load(f)
        self.params = data if 'params' not in data else data['params']
        self.ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
        self.player = player
        self.max_send_frac = max_send_frac
        self._rf = None
        self._compiled = False

    def _ensure_compiled(self):
        if self._compiled: return
        @jax.jit
        def _rf(_params, _s, _pe, _ge, _k):
            return sample_actions(_params, _s, self.player, _k,
                                  planet_emb=_pe, global_emb=_ge, hotfix_aware=True)
        # Dummy compile
        dummy_s = _ms(1, P_MAX,
                      np.zeros((1, P_MAX), np.float32), np.zeros((1, P_MAX), np.float32),
                      np.zeros((1, P_MAX), np.float32), np.full((1, P_MAX), -1, np.int32),
                      np.zeros((1, P_MAX), bool))
        dummy_pf = extract_planet_features(dummy_s)
        dummy_gf = extract_global_features(dummy_s, self.player)
        dummy_pe, dummy_ge = _encode(self.ep, dummy_pf, dummy_gf)
        _ = _rf(self.params, dummy_s, dummy_pe, dummy_ge, jax.random.PRNGKey(0))
        jax.block_until_ready(_)
        self._rf = _rf
        self._compiled = True

    def __call__(self, obs, config=None):
        """Kaggle agent interface: obs → actions dict."""
        od = obs.get('observation', obs)
        planets = od.get('planets', [])
        P = len(planets)
        if P == 0:
            return {}

        self._ensure_compiled()

        # Build padded state [1, P_MAX]
        pa = np.full((1, P_MAX), -1, np.int32); po = np.full((1, P_MAX), -1, np.int32)
        px = np.zeros((1, P_MAX), np.float32); py = np.zeros((1, P_MAX), np.float32)
        ps_arr = np.zeros((1, P_MAX), np.float32); pp = np.zeros((1, P_MAX), np.float32)
        pactv = np.zeros((1, P_MAX), bool)
        plist = []
        for j, p in enumerate(planets):
            pa[0, j] = int(p[0]); po[0, j] = int(p[1])
            px[0, j] = float(p[2]); py[0, j] = float(p[3])
            ps_arr[0, j] = float(p[5]) if len(p) > 5 else 0
            pp[0, j] = float(p[6]) if len(p) > 6 else 3
            pactv[0, j] = True
        plist.append(planets)

        st = _ms(1, P_MAX, px, py, ps_arr, po, pactv, pids=jnp.array(pa))
        pf = extract_planet_features(st)
        gf = extract_global_features(st, self.player)
        pe_arr, ge_arr = _encode(self.ep, pf, gf)
        jax.block_until_ready((pe_arr[0, 0, 0], ge_arr[0, 0]))

        key = jax.random.PRNGKey(hash((int(time.time() * 1e6),)) % (2**31))
        act_raw, _, _, info = self._rf(self.params, st, pe_arr, ge_arr, key)
        jax.block_until_ready(act_raw[0, 0, 0])

        adj = hotfix_decode_for_player(act_raw, info, ps_arr, po, plist,
                                        player=self.player, max_send_frac=self.max_send_frac)

        # Kaggle env action format: [[from_id, angle, ships], ...]
        return [[int(a[0]), float(a[1]), int(a[2])] for a in adj[0]]


# Agent entry point (for Kaggle env)
def make_agent(ckpt_path=None, player=0):
    """Factory for Kaggle agent."""
    if ckpt_path is None:
        ckpt_path = f'{_ROOT}/checkpoints/phase53a_smoke_50k_l2/ckpt_final.pkl'
    agent = PPOPairPolicyAgent(ckpt_path, player=player)
    return agent


# ── Standalone test ──
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default=f'{_ROOT}/checkpoints/phase53a_smoke_50k_l2/ckpt_final.pkl')
    p.add_argument('--opponent', default='random', choices=['random', 'active_random'])
    p.add_argument('--games', type=int, default=64)
    p.add_argument('--player', type=int, default=0, help='0 or 1 (which side we play)')
    args = p.parse_args()

    from kaggle_environments import make as kgo_make

    print(f"Loading checkpoint: {args.ckpt}")
    agent = PPOPairPolicyAgent(args.ckpt, player=args.player)

    wins = draws = losses = 0
    total_time = 0

    for g in range(args.games):
        env = kgo_make('orbit_wars', debug=False)
        state = env.reset(num_agents=2)

        t0 = time.perf_counter()
        done = False
        while not done:
            obs = state[0]
            if state[0].get('status', 'ACTIVE') != 'ACTIVE':
                break

            our_actions = agent(obs)
            opp_actions = _gen_opponent(obs, args.opponent, opponent_player=1 - args.player)

            if args.player == 0:
                state = env.step([our_actions, opp_actions])
            else:
                state = env.step([opp_actions, our_actions])

            if state[0].get('status', 'ACTIVE') != 'ACTIVE':
                done = True
                r0 = state[0].get('reward', 0)
                if args.player == 0:
                    if r0 == 1: wins += 1
                    elif r0 == -1: losses += 1
                    else: draws += 1
                else:
                    if r0 == -1: wins += 1  # we are player 1, opponent is player 0
                    elif r0 == 1: losses += 1
                    else: draws += 1
        dt = time.perf_counter() - t0
        total_time += dt
        if (g + 1) % 16 == 0:
            wr = wins / (g + 1) * 100
            print(f"  Game {g+1}/{args.games}: W={wins} D={draws} L={losses} WR={wr:.1f}% "
                  f"avg_time={total_time/(g+1):.1f}s")

    wr = wins / args.games * 100
    print(f"\n=== Final: W={wins} D={draws} L={losses} WR={wr:.1f}% "
          f"avg_time={total_time/args.games:.1f}s ===")


def _gen_opponent(obs, opp_type, opponent_player):
    """Generate opponent actions in Kaggle format."""
    od = obs.get('observation', obs)
    planets = od.get('planets', [])
    if opp_type == 'active_random':
        opp = [p for p in planets if p[1] == opponent_player and p[5] >= 1]
    else:
        opp = [p for p in planets if p[5] >= 1]  # any planet with ships
    if not opp: return []
    src = opp[np.random.randint(0, len(opp))]
    others = [p for p in planets if p[0] != src[0]]
    if not others: return []
    tgt = others[np.random.randint(0, len(others))]
    ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
    s = max(1, int(src[5] * np.random.uniform(0.1, 0.5)))
    return [[int(src[0]), float(ang), int(s)]]  # Kaggle format: [from_id, angle, ships]


if __name__ == '__main__':
    main()
