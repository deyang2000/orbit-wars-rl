#!/usr/bin/env python3
"""Phase 52L P2: Capture-aware send hotfix.

Rule: for neutral targets, send at least target_ships+1 (capped by source_budget * max_send_frac).
Sweep max_send_frac = 0.5, 0.7, 1.0.
"""
import collections, math, os, pickle, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
import jax, jax.numpy as jnp
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CHECKPOINT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
N_GAMES = 128; STOP_BIAS = 0.0; M_CAP = 10
MAX_SEND_FRACS = [float(sys.argv[1])] if len(sys.argv) > 1 else [0.5, 0.7, 1.0]


def make_agent(params, ep, max_send_frac):
    jit_cache = {}

    def agent_fn(obs, cfg):
        player = int(obs.get('player', 0))
        obs_data = obs.get('observation', obs)
        planets_list = obs_data.get('planets', [])
        P = len(planets_list)
        if P == 0:
            return {}

        # Parse planets [id, owner, x, y, radius, ships, production]
        pid_a = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
        px_a = np.zeros((1, P), np.float32); py_a = np.zeros((1, P), np.float32)
        ps = np.zeros((1, P), np.float32); pp_a = np.zeros((1, P), np.float32)
        pr = np.zeros((1, P), np.float32); pact = np.ones((1, P), bool)
        pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
        planet_lookup = {}  # id -> [id, owner, x, y, radius, ships, production]
        for i, p in enumerate(planets_list):
            pid_a[0,i]=int(p[0]); pown[0,i]=int(p[1])
            px_a[0,i]=float(p[2]); py_a[0,i]=float(p[3])
            pr[0,i]=float(p[4]) if len(p)>4 else 5.0
            ps[0,i]=float(p[5]) if len(p)>5 else 0.0
            pp_a[0,i]=float(p[6]) if len(p)>6 else 3.0
            pact[0,i]=True; pix[0,i]=px_a[0,i]; piy[0,i]=py_a[0,i]
            planet_lookup[int(p[0])] = p

        st = EnvState(planets_id=pid_a,planets_owner=pown,planets_x=px_a,planets_y=py_a,
            planets_radius=pr,planets_ships=ps,planets_production=pp_a,planets_active=pact,
            planets_initial_x=pix,planets_initial_y=piy,
            comet_planet_ids=np.full((1,0,4,0),-1,np.int32),
            comet_path_x=np.zeros((1,0,4,0),np.float32),comet_path_y=np.zeros((1,0,4,0),np.float32),
            comet_path_len=np.zeros((1,0),np.int32),comet_ships=np.zeros((1,0),np.float32),
            comet_spawn_step=np.zeros((1,0),np.int32),comet_path_index=np.zeros((1,0),np.int32),
            fleets_id=np.full((1,1),-1,np.int32),fleets_owner=np.full((1,1),-1,np.int32),
            fleets_x=np.zeros((1,1),np.float32),fleets_y=np.zeros((1,1),np.float32),
            fleets_angle=np.zeros((1,1),np.float32),fleets_ships=np.zeros((1,1),np.float32),
            fleets_from_planet=np.zeros((1,1),np.int32),fleets_active=np.zeros((1,1),bool),
            step=np.array([obs_data.get('step',0)],np.int32),done=np.zeros((1,),bool),
            winner=np.zeros((1,),np.int32),next_fleet_id=np.zeros((1,),np.int32),
            angular_velocity=np.array([0.035],np.float32),max_ship_speed=np.array([10.0],np.float32),
            episode_steps=np.array([300],np.int32))

        pf = extract_planet_features(st); gf = extract_global_features(st, player)
        pe, ge = _encode(ep, pf, gf)
        key = jax.random.PRNGKey(hash((obs_data.get('step',0), player, P, int(time.perf_counter()*1000)%1000000)) % (2**31))

        if P not in jit_cache:
            @jax.jit
            def _f(_st, _pe, _ge, _key):
                return sample_actions(params, _st, player, _key, planet_emb=_pe, global_emb=_ge)
            _ = _f(st, pe, ge, key); jax.block_until_ready(_)
            jit_cache[P] = _f

        actions_raw, _, _, info = jit_cache[P](st, pe, ge, key)
        stops_np = np.array(info['stops']); actions_np = np.array(actions_raw)

        # Track budget for hotfix
        budget = ps.copy()[0]  # current ships per planet (all players' planets)
        for i in range(P):
            if pown[0,i] != 0:
                budget[i] = 0  # only track our planets

        action_list = []
        for pos in range(12):
            if bool(stops_np[0, pos]): continue
            sid = int(actions_np[0, pos, 0])
            if sid < 0: continue
            ang = float(actions_np[0, pos, 1])
            shp = float(actions_np[0, pos, 2])
            if shp < 1: continue

            # Find target planet by angle
            src_planet = planet_lookup.get(sid)
            if src_planet is None: continue
            best_tgt = None; best_dist = float('inf')
            for p in planets_list:
                if int(p[0]) == sid: continue
                ta = math.atan2(p[3]-src_planet[3], p[2]-src_planet[2])
                ad = abs(ta - ang); ad = min(ad, 2*math.pi - ad)
                if ad < best_dist: best_dist = ad; best_tgt = p

            # ── Capture-aware hotfix: only for neutral targets ──
            if best_tgt is not None and best_tgt[1] == -1:
                neutral_ships = best_tgt[5]
                src_idx = next(i for i, p in enumerate(planets_list) if int(p[0]) == sid)
                src_budget = budget[src_idx]
                min_send = neutral_ships + 1

                if src_budget < min_send:
                    # Can't capture — skip this launch to not waste ships
                    continue

                # Clamp: at least min_send, at most max_send_frac of budget
                shp = max(shp, min_send)
                shp = min(shp, math.floor(src_budget * max_send_frac))
                if shp < 1:
                    continue

            # Update budget tracking
            src_idx = next(i for i, p in enumerate(planets_list) if int(p[0]) == sid)
            budget[src_idx] = max(0, budget[src_idx] - shp)

            action_list.append([sid, ang, shp])

        return {'actions': action_list}
    return agent_fn


def run_match(env, agent_fn, opp_name):
    """Run a single match. Returns (winner, steps, metrics_dict)."""
    state = env.reset(num_agents=2)
    metrics = {
        'sends': [], 'capture_attempts': [], 'capture_successes': 0,
        'insufficient': 0, 'total_launches': 0,
        'planets_owned': [], 'total_ships': [],
    }

    for step in range(400):
        obs = state[0]; obs['player'] = 0
        obs_data = obs.get('observation', obs)
        planets = obs_data['planets']

        # Record state
        owned = sum(1 for p in planets if p[1] == 0)
        my_ships = sum(p[5] for p in planets if p[1] == 0)
        if step in (0, 10, 20, 40, 80):
            metrics['planets_owned'].append((step, owned))
            metrics['total_ships'].append((step, my_ships))

        # Our action
        result = agent_fn(obs, None)
        our_acts = result.get('actions', [])
        metrics['total_launches'] += len(our_acts)

        for act in our_acts:
            sid, ang, ships_sent = act
            metrics['sends'].append(ships_sent)
            # Find target and check capture
            src_p = next((p for p in planets if p[0]==sid), None)
            if src_p:
                best_tgt = None; best_dist = float('inf')
                for p in planets:
                    if p[0] == sid: continue
                    ta = math.atan2(p[3]-src_p[3], p[2]-src_p[2])
                    ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                    if ad < best_dist: best_dist = ad; best_tgt = p
                if best_tgt and best_tgt[1] == -1:
                    metrics['capture_attempts'].append((ships_sent, best_tgt[5]))
                    if ships_sent <= best_tgt[5]:
                        metrics['insufficient'] += 1

        # Opponent action
        if opp_name == 'random':
            opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]
            rand_acts = []
            if opp_pl:
                src = opp_pl[np.random.randint(0,len(opp_pl))]
                others = [p for p in planets if p[0]!=src[0]]
                if others:
                    tgt = others[np.random.randint(0,len(others))]
                    ang2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                    ships2 = max(1, int(src[5]*np.random.uniform(0.1,0.5)))
                    rand_acts = [[int(src[0]), float(ang2), float(ships2)]]
        elif opp_name == 'active_random':
            opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]
            rand_acts = []
            for src in opp_pl[:max(1, int(len(opp_pl)*0.5))]:
                others = [p for p in planets if p[0]!=src[0]]
                if others:
                    tgt = others[np.random.randint(0,len(others))]
                    ang2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                    ships2 = max(1, int(src[5]*np.random.uniform(0.1,0.5)))
                    rand_acts.append([int(src[0]), float(ang2), float(ships2)])
        else:
            rand_acts = []

        state = env.step([our_acts, rand_acts])

        # Check capture success from previous step's neutral attempts
        obs_after = state[0].get('observation', state[0])
        planets_after = obs_after['planets']
        for ships_sent, tgt_ships_before in metrics['capture_attempts'][-len(our_acts):]:
            # Can't easily match, skip for now (will compute at end)
            pass

        if state[0].get('status','ACTIVE') != 'ACTIVE':
            break

    # Determine winner
    final = state[0]
    r0 = final.get('reward', 0)
    r1 = state[1].get('reward', 0) if len(state)>1 else 0
    if r0 > r1: winner = 0
    elif r1 > r0: winner = 1
    else: winner = -1

    # Compute capture success from end state
    metrics['final_owned'] = sum(1 for p in state[0].get('observation',{}).get('planets',[]) if p[1]==0)

    return winner, step, metrics


def main():
    print(f"=== Phase 52L P2: Capture-Aware Hotfix ===")
    print(f"M_cap={M_CAP}, stop_bias={STOP_BIAS}, games={N_GAMES}")

    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    from kaggle_environments import make as kgo_make

    for max_send_frac in MAX_SEND_FRACS:
        print(f"\n{'='*70}")
        print(f"max_send_frac={max_send_frac}")
        print(f"{'='*70}")

        agent = make_agent(params, ep, max_send_frac)

        for opp_name in ['random', 'active_random']:
            print(f"\n  vs {opp_name} ({N_GAMES} games)...")
            t0 = time.perf_counter()
            wins = 0; losses = 0; draws = 0; crashes = 0
            all_sends = []; all_cap_attempts = []; all_insufficient = 0
            all_launches = 0; all_planets = collections.defaultdict(list)
            all_ships = collections.defaultdict(list); final_owned_list = []

            for game_idx in range(N_GAMES):
                env = kgo_make('orbit_wars', debug=False)
                try:
                    winner, steps, m = run_match(env, agent, opp_name)
                except Exception:
                    crashes += 1; continue

                if winner == 0: wins += 1
                elif winner == 1: losses += 1
                else: draws += 1

                all_sends.extend(m['sends'])
                all_insufficient += m['insufficient']
                all_launches += m['total_launches']
                for step, val in m['planets_owned']:
                    all_planets[step].append(val)
                for step, val in m['total_ships']:
                    all_ships[step].append(val)
                final_owned_list.append(m['final_owned'])
                all_cap_attempts.extend(m['capture_attempts'])

                if game_idx % 32 == 0:
                    print(f"    game {game_idx}...", flush=True)

            dt = time.perf_counter()-t0
            total = wins+losses+draws
            wr = wins/max(1,total)*100
            print(f"    W={wins} L={losses} D={draws} WR={wr:.1f}% crash={crashes} ({dt:.0f}s)")

            # Metrics
            print(f"    --- Action Metrics ---")
            print(f"    total_launches={all_launches} mean_lc={all_launches/max(1,N_GAMES):.1f}/game")
            if all_sends:
                sends = np.array(all_sends)
                pct_1_5 = (sends <= 5).mean()*100
                print(f"    send_ships: mean={sends.mean():.1f} median={np.median(sends):.0f} 1-5ship_rate={pct_1_5:.0f}%")
            if all_cap_attempts:
                cap_ok = sum(1 for s, t in all_cap_attempts if s > t)
                cap_total = len(all_cap_attempts)
                print(f"    capture: sufficient_ships={cap_ok}/{cap_total} ({cap_ok/max(1,cap_total)*100:.1f}%)")
                print(f"    insufficient_rate={all_insufficient/max(1,cap_total)*100:.1f}%")

            print(f"    --- Planet/Step ---")
            for step in [0, 10, 20, 40, 80]:
                if step in all_planets:
                    print(f"    step{step:3d}: owned={np.mean(all_planets[step]):.1f} ships={np.mean(all_ships[step]):.0f}")
            print(f"    final_owned: mean={np.mean(final_owned_list):.1f} max={max(final_owned_list)}")


if __name__ == '__main__':
    main()
