#!/usr/bin/env python3
"""Phase 52L P2: Batched capture-aware hotfix.

Runs B=32 games in lockstep, batches JAX calls by P-group.
Massively faster than per-game sequential.
Usage: python scripts/phase52l_p2_batch.py [max_send_frac]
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
B_BATCH = 32; N_GAMES = 128; STOP_BIAS = 0.0; M_CAP = 10
MAX_SEND_FRACS = [float(sys.argv[1])] if len(sys.argv) > 1 else [0.5, 0.7, 1.0]


def make_batched_agent(params, ep, max_send_frac):
    """Returns a function that processes multiple observations at once.
    Signature: batch_act(obs_list) -> [action_list, ...]
    where obs_list is a list of per-game observations.
    """
    # JIT functions are cached per P-value
    jit_cache = {}

    def batch_act(obs_list):
        """obs_list: list of dict observations from different games."""
        # Group by P
        groups = collections.defaultdict(list)
        for idx, obs in enumerate(obs_list):
            obs_data = obs.get('observation', obs)
            planets = obs_data.get('planets', [])
            P = len(planets)
            if P > 0:
                groups[P].append((idx, obs_data, planets))

        all_actions = [None] * len(obs_list)

        for P, group in groups.items():
            n = len(group)
            if n == 0: continue
            # Pad to multiple of B_BATCH or just use n
            batch_size = n  # Use exactly n for now (small P-groups won't exceed 32)

            # Build batched state [n, P, ...]
            pid_a = np.full((batch_size, P), -1, np.int32)
            pown = np.full((batch_size, P), -1, np.int32)
            px_a = np.zeros((batch_size, P), np.float32)
            py_a = np.zeros((batch_size, P), np.float32)
            ps = np.zeros((batch_size, P), np.float32)
            pp_a = np.zeros((batch_size, P), np.float32)
            pr = np.zeros((batch_size, P), np.float32)
            pact = np.ones((batch_size, P), bool)
            pix_a = np.zeros((batch_size, P), np.float32)
            piy_a = np.zeros((batch_size, P), np.float32)
            planet_lookups = []  # per-sample planet lookup

            for bi, (orig_idx, obs_data, planets) in enumerate(group):
                lookup = {}
                for i, p in enumerate(planets):
                    pid_a[bi,i]=int(p[0]); pown[bi,i]=int(p[1])
                    px_a[bi,i]=float(p[2]); py_a[bi,i]=float(p[3])
                    pr[bi,i]=float(p[4]) if len(p)>4 else 5.0
                    ps[bi,i]=float(p[5]) if len(p)>5 else 0.0
                    pp_a[bi,i]=float(p[6]) if len(p)>6 else 3.0
                    pact[bi,i]=True
                    pix_a[bi,i]=px_a[bi,i]; piy_a[bi,i]=py_a[bi,i]
                    lookup[int(p[0])] = (i, p)
                planet_lookups.append(lookup)

            st = EnvState(planets_id=pid_a,planets_owner=pown,planets_x=px_a,planets_y=py_a,
                planets_radius=pr,planets_ships=ps,planets_production=pp_a,planets_active=pact,
                planets_initial_x=pix_a,planets_initial_y=piy_a,
                comet_planet_ids=np.full((batch_size,0,4,0),-1,np.int32),
                comet_path_x=np.zeros((batch_size,0,4,0),np.float32),
                comet_path_y=np.zeros((batch_size,0,4,0),np.float32),
                comet_path_len=np.zeros((batch_size,0),np.int32),
                comet_ships=np.zeros((batch_size,0),np.float32),
                comet_spawn_step=np.zeros((batch_size,0),np.int32),
                comet_path_index=np.zeros((batch_size,0),np.int32),
                fleets_id=np.full((batch_size,1),-1,np.int32),
                fleets_owner=np.full((batch_size,1),-1,np.int32),
                fleets_x=np.zeros((batch_size,1),np.float32),
                fleets_y=np.zeros((batch_size,1),np.float32),
                fleets_angle=np.zeros((batch_size,1),np.float32),
                fleets_ships=np.zeros((batch_size,1),np.float32),
                fleets_from_planet=np.zeros((batch_size,1),np.int32),
                fleets_active=np.zeros((batch_size,1),bool),
                step=np.zeros((batch_size,),np.int32),done=np.zeros((batch_size,),bool),
                winner=np.zeros((batch_size,),np.int32),next_fleet_id=np.zeros((batch_size,),np.int32),
                angular_velocity=np.full((batch_size,), 0.035, np.float32),
                max_ship_speed=np.full((batch_size,), 10.0, np.float32),
                episode_steps=np.full((batch_size,), 300, np.int32))

            pf = extract_planet_features(st); gf = extract_global_features(st, 0)
            pe, ge = _encode(ep, pf, gf)
            key = jax.random.PRNGKey(hash((P, batch_size, int(time.perf_counter()*1000))) % (2**31))

            if P not in jit_cache:
                @jax.jit
                def _f(_st, _pe, _ge, _key):
                    return sample_actions(params, _st, 0, _key, planet_emb=_pe, global_emb=_ge)
                _ = _f(st, pe, ge, key); jax.block_until_ready(_)
                jit_cache[P] = _f

            actions_raw, _, _, info = jit_cache[P](st, pe, ge, key)
            stops_np = np.array(info['stops'])
            actions_np = np.array(actions_raw)

            # Per-sample action extraction + hotfix
            for bi, (orig_idx, obs_data, planets) in enumerate(group):
                # Budget tracking
                budget = ps[bi].copy()
                for i in range(P):
                    if pown[bi,i] != 0:
                        budget[i] = 0

                action_list = []
                lookup = planet_lookups[bi]
                for pos in range(12):
                    if bool(stops_np[bi, pos]): continue
                    sid = int(actions_np[bi, pos, 0])
                    if sid < 0: continue
                    ang = float(actions_np[bi, pos, 1])
                    shp = float(actions_np[bi, pos, 2])
                    if shp < 1: continue

                    # Find target
                    src_info = lookup.get(sid)
                    if src_info is None: continue
                    src_i, src_p = src_info
                    best_tgt = None; best_dist = float('inf')
                    for tid, tgt_p in lookup.values():
                        if tid == sid: continue
                        ta = math.atan2(tgt_p[3]-src_p[3], tgt_p[2]-src_p[2])
                        ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                        if ad < best_dist: best_dist = ad; best_tgt = (tid, tgt_p)

                    # Capture-aware hotfix for neutral targets
                    if best_tgt is not None and best_tgt[1][1] == -1:
                        neutral_ships = best_tgt[1][5]
                        src_budget = budget[src_i]
                        min_send = neutral_ships + 1
                        if src_budget < min_send:
                            continue  # skip, can't capture
                        shp = max(shp, min_send)
                        shp = min(shp, math.floor(src_budget * max_send_frac))
                        if shp < 1: continue

                    budget[src_i] = max(0, budget[src_i] - shp)
                    action_list.append([sid, ang, shp])

                all_actions[orig_idx] = action_list

        return all_actions

    return batch_act


def main():
    print(f"=== Phase 52L P2: Batched Hotfix (B={B_BATCH}) ===")
    print(f"M_cap={M_CAP}, stop_bias={STOP_BIAS}, games={N_GAMES}")

    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    from kaggle_environments import make as kgo_make

    for max_send_frac in MAX_SEND_FRACS:
        print(f"\n{'='*60}")
        print(f"max_send_frac={max_send_frac}")
        print(f"{'='*60}")

        batch_agent = make_batched_agent(params, ep, max_send_frac)

        for opp_name in ['random', 'active_random']:
            print(f"\n  vs {opp_name} ({N_GAMES} games, {B_BATCH}-game lockstep)...")
            t0 = time.perf_counter()

            # Create all envs upfront
            envs = [kgo_make('orbit_wars', debug=False) for _ in range(N_GAMES)]
            states = [e.reset(num_agents=2) for e in envs]
            winners = [None] * N_GAMES
            game_done = [False] * N_GAMES

            # Metrics
            total_launches = 0; all_sends = []
            cap_sufficient = 0; cap_total = 0; cap_insufficient = 0
            planets_owned_hist = collections.defaultdict(list)
            ships_hist = collections.defaultdict(list)

            # Process in batches of B_BATCH
            for batch_start in range(0, N_GAMES, B_BATCH):
                batch_end = min(batch_start + B_BATCH, N_GAMES)
                active_games = [i for i in range(batch_start, batch_end) if not game_done[i]]

                # Run lockstep until all games in batch are done
                step_count = 0
                while active_games:
                    step_count += 1
                    # Collect observations from active games
                    obs_list = []
                    for gi in active_games:
                        obs = states[gi][0].copy()
                        obs['player'] = 0
                        obs_list.append(obs)

                    # Batched inference
                    all_acts = batch_agent(obs_list)

                    # Build opponent actions & step
                    new_active = []
                    for ai, gi in enumerate(active_games):
                        obs_data = obs_list[ai].get('observation', obs_list[ai])
                        planets = obs_data['planets']

                        # Record metrics
                        if step_count == 1:
                            owned = sum(1 for p in planets if p[1] == 0)
                            my_ships = sum(p[5] for p in planets if p[1] == 0)
                            planets_owned_hist[0].append(owned)  # Approximate step tracking
                            ships_hist[0].append(my_ships)

                        our_acts = all_acts[ai] or []
                        total_launches += len(our_acts)
                        for act in our_acts:
                            sid, ang, ships_sent = act
                            all_sends.append(ships_sent)
                            src_p = next((p for p in planets if p[0]==sid), None)
                            if src_p:
                                best_tgt = None; best_dist = float('inf')
                                for p in planets:
                                    if p[0]==sid: continue
                                    ta = math.atan2(p[3]-src_p[3], p[2]-src_p[2])
                                    ad = abs(ta-ang); ad=min(ad, 2*math.pi-ad)
                                    if ad<best_dist: best_dist=ad; best_tgt=p
                                if best_tgt and best_tgt[1]==-1:
                                    cap_total += 1
                                    if ships_sent <= best_tgt[5]:
                                        cap_insufficient += 1

                        # Opponent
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
                        else:
                            opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]
                            rand_acts = []
                            for src in opp_pl[:max(1,int(len(opp_pl)*0.5))]:
                                others = [p for p in planets if p[0]!=src[0]]
                                if others:
                                    tgt = others[np.random.randint(0,len(others))]
                                    ang2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                                    ships2 = max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                                    rand_acts.append([int(src[0]),float(ang2),float(ships2)])

                        states[gi] = envs[gi].step([our_acts, rand_acts])

                        if states[gi][0].get('status','ACTIVE') != 'ACTIVE':
                            game_done[gi] = True
                            r0 = states[gi][0].get('reward',0)
                            r1 = states[gi][1].get('reward',0) if len(states[gi])>1 else 0
                            winners[gi] = 0 if r0>r1 else (1 if r1>r0 else -1)
                        else:
                            new_active.append(gi)

                    active_games = new_active

                    if step_count % 100 == 0:
                        done_count = sum(game_done[batch_start:batch_end])
                        print(f"    batch {batch_start//B_BATCH+1}: step={step_count} done={done_count}/{batch_end-batch_start}", flush=True)

            # Tally
            wins = sum(1 for w in winners if w == 0)
            losses = sum(1 for w in winners if w == 1)
            draws = sum(1 for w in winners if w == -1)
            dt = time.perf_counter()-t0
            wr = wins/max(1,N_GAMES)*100

            print(f"    W={wins} L={losses} D={draws} WR={wr:.1f}% ({dt:.0f}s)")
            if all_sends:
                sends = np.array(all_sends)
                print(f"    send_ships: mean={sends.mean():.1f} med={np.median(sends):.0f} 1-5ship={(sends<=5).mean()*100:.0f}%")
            if cap_total > 0:
                print(f"    capture: sufficient={cap_total-cap_insufficient}/{cap_total} ({(cap_total-cap_insufficient)/cap_total*100:.1f}%) insufficient={cap_insufficient/cap_total*100:.1f}%")


if __name__ == '__main__':
    main()
