#!/usr/bin/env python3
"""Phase 52M P1: Collect early-game traces for BC fine-tuning.

Sources:
  1. Hotfix PairPolicy self-play vs random/active_random (capture-aware)
  2. Expert agents if available (heuristic, robust, lb1224, champion)

Filter: step <= 80, owned_planets <= 5, source_ships <= 50.
Output: JSONL with same format as training traces.
"""
import collections, json, math, os, pickle, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
import jax, jax.numpy as jnp
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CHECKPOINT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
OUT_DIR = f'{_ROOT}/data/traces/early_game'
os.makedirs(OUT_DIR, exist_ok=True)

# Config
B_BATCH = 32; N_GAMES = 256; TARGET_SAMPLES = 50000
STOP_BIAS = 0.0; M_CAP = 10; MAX_SEND_FRAC = 1.0
MAX_STEP = 80; MAX_OWNED = 5; MAX_SRC_SHIPS = 50


def make_batched_agent(params, ep):
    jit_cache = {}

    def batch_act(obs_list):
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
            pid_a = np.full((n, P), -1, np.int32); pown = np.full((n, P), -1, np.int32)
            px_a = np.zeros((n, P), np.float32); py_a = np.zeros((n, P), np.float32)
            ps = np.zeros((n, P), np.float32); pp_a = np.zeros((n, P), np.float32)
            pr = np.zeros((n, P), np.float32); pact = np.ones((n, P), bool)
            pix_a = np.zeros((n, P), np.float32); piy_a = np.zeros((n, P), np.float32)
            planet_lookups = []

            for bi, (orig_idx, obs_data, planets) in enumerate(group):
                lookup = {}
                for i, p in enumerate(planets):
                    pid_a[bi,i]=int(p[0]); pown[bi,i]=int(p[1])
                    px_a[bi,i]=float(p[2]); py_a[bi,i]=float(p[3])
                    pr[bi,i]=float(p[4]) if len(p)>4 else 5.0
                    ps[bi,i]=float(p[5]) if len(p)>5 else 0.0
                    pp_a[bi,i]=float(p[6]) if len(p)>6 else 3.0
                    pact[bi,i]=True; pix_a[bi,i]=px_a[bi,i]; piy_a[bi,i]=py_a[bi,i]
                    lookup[int(p[0])] = (i, p)
                planet_lookups.append(lookup)

            st = EnvState(planets_id=pid_a,planets_owner=pown,planets_x=px_a,planets_y=py_a,
                planets_radius=pr,planets_ships=ps,planets_production=pp_a,planets_active=pact,
                planets_initial_x=pix_a,planets_initial_y=piy_a,
                comet_planet_ids=np.full((n,0,4,0),-1,np.int32),
                comet_path_x=np.zeros((n,0,4,0),np.float32),
                comet_path_y=np.zeros((n,0,4,0),np.float32),
                comet_path_len=np.zeros((n,0),np.int32),
                comet_ships=np.zeros((n,0),np.float32),
                comet_spawn_step=np.zeros((n,0),np.int32),
                comet_path_index=np.zeros((n,0),np.int32),
                fleets_id=np.full((n,1),-1,np.int32),fleets_owner=np.full((n,1),-1,np.int32),
                fleets_x=np.zeros((n,1),np.float32),fleets_y=np.zeros((n,1),np.float32),
                fleets_angle=np.zeros((n,1),np.float32),fleets_ships=np.zeros((n,1),np.float32),
                fleets_from_planet=np.zeros((n,1),np.int32),fleets_active=np.zeros((n,1),bool),
                step=np.zeros((n,),np.int32),done=np.zeros((n,),bool),
                winner=np.zeros((n,),np.int32),next_fleet_id=np.zeros((n,),np.int32),
                angular_velocity=np.full((n,),0.035,np.float32),
                max_ship_speed=np.full((n,),10.0,np.float32),
                episode_steps=np.full((n,),300,np.int32))

            pf = extract_planet_features(st); gf = extract_global_features(st, 0)
            pe, ge = _encode(ep, pf, gf)
            key = jax.random.PRNGKey(hash((P, n, int(time.perf_counter()*1000))) % (2**31))

            if P not in jit_cache:
                @jax.jit
                def _f(_st, _pe, _ge, _key):
                    return sample_actions(params, _st, 0, _key, planet_emb=_pe, global_emb=_ge)
                _ = _f(st, pe, ge, key); jax.block_until_ready(_)
                jit_cache[P] = _f

            actions_raw, _, _, info = jit_cache[P](st, pe, ge, key)
            stops_np = np.array(info['stops']); actions_np = np.array(actions_raw)

            for bi, (orig_idx, obs_data, planets) in enumerate(group):
                budget = ps[bi].copy()
                for i in range(P):
                    if pown[bi,i] != 0: budget[i] = 0
                action_list = []
                lookup = planet_lookups[bi]
                for pos in range(12):
                    if bool(stops_np[bi, pos]): continue
                    sid = int(actions_np[bi, pos, 0])
                    if sid < 0: continue
                    ang = float(actions_np[bi, pos, 1])
                    shp = float(actions_np[bi, pos, 2])
                    if shp < 1: continue
                    src_info = lookup.get(sid)
                    if src_info is None: continue
                    src_i, src_p = src_info
                    best_tgt = None; best_dist = float('inf')
                    for tid, tgt_p in lookup.values():
                        if tid == sid: continue
                        ta = math.atan2(tgt_p[3]-src_p[3], tgt_p[2]-src_p[2])
                        ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                        if ad < best_dist: best_dist = ad; best_tgt = (tid, tgt_p)
                    # Capture-aware hotfix
                    if best_tgt is not None and best_tgt[1][1] == -1:
                        neutral_ships = best_tgt[1][5]
                        src_budget_val = budget[src_i]
                        min_send = neutral_ships + 1
                        if src_budget_val < min_send: continue
                        shp = max(shp, min_send)
                        shp = min(shp, math.floor(src_budget_val * MAX_SEND_FRAC))
                        if shp < 1: continue
                    budget[src_i] = max(0, budget[src_i] - shp)
                    action_list.append([sid, ang, shp])
                all_actions[orig_idx] = action_list

        return all_actions
    return batch_act


def build_trace_sample(obs, actions, step):
    """Convert observation + actions to trace JSONL format."""
    obs_data = obs.get('observation', obs)
    planets = obs_data.get('planets', [])
    # Format: [id, owner, x, y, radius, ships, production]
    planets_out = [[int(p[0]), int(p[1]), float(p[2]), float(p[3]),
                    float(p[4]) if len(p)>4 else 5.0,
                    float(p[5]) if len(p)>5 else 0.0,
                    float(p[6]) if len(p)>6 else 3.0]
                   for p in planets]
    # Expert moves from actions
    expert_moves = [[int(a[0]), float(a[1]), float(a[2])] for a in actions]
    return {'planets': planets_out, 'expert_moves': expert_moves, 'step': step}


def should_keep(obs, step):
    """Filter: keep only early-game states."""
    if step > MAX_STEP: return False
    obs_data = obs.get('observation', obs)
    planets = obs_data.get('planets', [])
    owned = sum(1 for p in planets if p[1] == 0)
    if owned > MAX_OWNED: return False
    # Check source ships
    for p in planets:
        if p[1] == 0 and p[5] > MAX_SRC_SHIPS:
            return False
    return True


def main():
    print(f"=== Phase 52M P1: Early-Game Trace Collection ===")
    print(f"Target: {TARGET_SAMPLES} samples")
    print(f"Filter: step<={MAX_STEP}, owned<={MAX_OWNED}, src_ships<={MAX_SRC_SHIPS}")

    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    batch_agent = make_batched_agent(params, ep)

    from kaggle_environments import make as kgo_make
    all_samples = []
    games_played = 0

    for opp_name in ['random', 'active_random']:
        out_file = f'{OUT_DIR}/hotfix_vs_{opp_name}.jsonl'
        samples_before = len(all_samples)
        print(f"\nCollecting vs {opp_name} -> {out_file}")

        with open(out_file, 'w') as f_out:
            # Process in batches
            for batch_start in range(0, N_GAMES, B_BATCH):
                if len(all_samples) >= TARGET_SAMPLES: break
                batch_end = min(batch_start + B_BATCH, N_GAMES)
                n_batch = batch_end - batch_start

                envs = [kgo_make('orbit_wars', debug=False) for _ in range(n_batch)]
                states = [e.reset(num_agents=2) for e in envs]
                game_done = [False] * n_batch
                games_played += n_batch

                for step in range(400):
                    active = [i for i in range(n_batch) if not game_done[i]]
                    if not active: break

                    # Collect observations
                    obs_list = []
                    for i in active:
                        obs = states[i][0].copy(); obs['player'] = 0
                        obs_list.append(obs)

                    # Batched inference
                    all_acts = batch_agent(obs_list)

                    for ai, gi in enumerate(active):
                        obs = obs_list[ai]
                        obs_data = obs.get('observation', obs)
                        planets = obs_data['planets']
                        our_acts = all_acts[ai] or []

                        # Record trace if early-game filter matches
                        if should_keep(obs, step) and our_acts:
                            sample = build_trace_sample(obs, our_acts, step)
                            f_out.write(json.dumps(sample) + '\n')
                            all_samples.append(sample)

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
                                    s2 = max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                                    rand_acts = [[int(src[0]), float(ang2), float(s2)]]
                        else:
                            opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]
                            rand_acts = []
                            for src in opp_pl[:max(1,int(len(opp_pl)*0.5))]:
                                others = [p for p in planets if p[0]!=src[0]]
                                if others:
                                    tgt = others[np.random.randint(0,len(others))]
                                    ang2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                                    s2 = max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                                    rand_acts.append([int(src[0]), float(ang2), float(s2)])

                        states[gi] = envs[gi].step([our_acts, rand_acts])
                        if states[gi][0].get('status','ACTIVE') != 'ACTIVE':
                            game_done[gi] = True

                print(f"  batch {batch_start//B_BATCH+1}: {len(all_samples)} samples", flush=True)

        print(f"  vs {opp_name}: collected {len(all_samples)-samples_before} samples")

    print(f"\nTotal: {len(all_samples)} early-game samples from {games_played} games")
    print(f"Saved to {OUT_DIR}/")


if __name__ == '__main__':
    main()
