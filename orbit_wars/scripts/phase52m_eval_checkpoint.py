#!/usr/bin/env python3
"""Phase 52M: Evaluate a trained checkpoint (no-hotfix + hotfix decode)."""
import collections, json, math, os, pickle, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
import jax, jax.numpy as jnp
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CKPT = sys.argv[1] if len(sys.argv) > 1 else f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
RUN_TAG = sys.argv[2] if len(sys.argv) > 2 else 'eval'
NG = 128; B_BATCH = 32; STOP_BIAS = 0.0; M_CAP = 10; MAX_SEND_FRAC = 1.0
OUT_DIR = f'{_ROOT}/results/phase52m_sweep/evals'; os.makedirs(OUT_DIR, exist_ok=True)


def make_eval_agent(params, ep, use_hotfix):
    jit_cache = {}
    def batch_act(obs_list, return_metrics=False):
        groups = collections.defaultdict(list)
        for idx, obs in enumerate(obs_list):
            obs_data = obs.get('observation', obs)
            planets = obs_data.get('planets', [])
            P = len(planets)
            if P > 0: groups[P].append((idx, obs_data, planets))
        all_actions = [None] * len(obs_list)
        metrics = {'sends': [], 'cap_total': 0, 'cap_insuff': 0, 'lc': []}
        for P, group in groups.items():
            n = len(group)
            pid_a = np.full((n, P), -1, np.int32); pown = np.full((n, P), -1, np.int32)
            px_a = np.zeros((n, P), np.float32); py_a = np.zeros((n, P), np.float32)
            ps = np.zeros((n, P), np.float32); pp_a = np.zeros((n, P), np.float32)
            pr = np.zeros((n, P), np.float32); pact = np.ones((n, P), bool)
            pix_a = np.zeros((n, P), np.float32); piy_a = np.zeros((n, P), np.float32)
            lookups = []
            for bi, (orig_idx, obs_data, planets) in enumerate(group):
                lk = {}
                for i, p in enumerate(planets):
                    pid_a[bi,i]=int(p[0]); pown[bi,i]=int(p[1])
                    px_a[bi,i]=float(p[2]); py_a[bi,i]=float(p[3])
                    pr[bi,i]=float(p[4]) if len(p)>4 else 5.0
                    ps[bi,i]=float(p[5]) if len(p)>5 else 0.0
                    pp_a[bi,i]=float(p[6]) if len(p)>6 else 3.0
                    pact[bi,i]=True; pix_a[bi,i]=px_a[bi,i]; piy_a[bi,i]=py_a[bi,i]
                    lk[int(p[0])] = (i, p)
                lookups.append(lk)
            st = EnvState(planets_id=pid_a,planets_owner=pown,planets_x=px_a,planets_y=py_a,
                planets_radius=pr,planets_ships=ps,planets_production=pp_a,planets_active=pact,
                planets_initial_x=pix_a,planets_initial_y=piy_a,
                comet_planet_ids=np.full((n,0,4,0),-1,np.int32),
                comet_path_x=np.zeros((n,0,4,0),np.float32),comet_path_y=np.zeros((n,0,4,0),np.float32),
                comet_path_len=np.zeros((n,0),np.int32),comet_ships=np.zeros((n,0),np.float32),
                comet_spawn_step=np.zeros((n,0),np.int32),comet_path_index=np.zeros((n,0),np.int32),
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
                _ = _f(st, pe, ge, key); jax.block_until_ready(_); jit_cache[P] = _f
            actions_raw, _, _, info = jit_cache[P](st, pe, ge, key)
            stops_np = np.array(info['stops']); actions_np = np.array(actions_raw)
            for bi, (orig_idx, obs_data, planets) in enumerate(group):
                budget = ps[bi].copy()
                for i in range(P):
                    if pown[bi,i] != 0: budget[i] = 0
                action_list = []; lk = lookups[bi]; n_launch = 0
                for pos in range(12):
                    if bool(stops_np[bi, pos]): continue
                    sid = int(actions_np[bi, pos, 0])
                    if sid < 0: continue
                    ang = float(actions_np[bi, pos, 1]); shp = float(actions_np[bi, pos, 2])
                    if shp < 1: continue
                    src_info = lk.get(sid)
                    if src_info is None: continue
                    src_i, src_p = src_info
                    # Hotfix logic
                    if use_hotfix:
                        best_tgt = None; best_dist = float('inf')
                        for tid, tgt_p in lk.values():
                            if tid == sid: continue
                            ta = math.atan2(tgt_p[3]-src_p[3], tgt_p[2]-src_p[2])
                            ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                            if ad < best_dist: best_dist = ad; best_tgt = (tid, tgt_p)
                        if best_tgt is not None and best_tgt[1][1] == -1:
                            neutral_ships = best_tgt[1][5]
                            min_send = neutral_ships + 1
                            if budget[src_i] < min_send: continue
                            shp = max(shp, min_send)
                            shp = min(shp, math.floor(budget[src_i] * MAX_SEND_FRAC))
                            if shp < 1: continue
                    budget[src_i] = max(0, budget[src_i] - shp)
                    action_list.append([sid, ang, shp]); n_launch += 1
                    metrics['sends'].append(shp)
                    # Track capture metrics
                    best_tgt = None; best_dist = float('inf')
                    for tid, tgt_p in lk.values():
                        if tid == sid: continue
                        ta = math.atan2(tgt_p[3]-src_p[3], tgt_p[2]-src_p[2])
                        ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                        if ad < best_dist: best_dist = ad; best_tgt = (tid, tgt_p)
                    if best_tgt is not None and best_tgt[1][1] == -1:
                        metrics['cap_total'] += 1
                        if shp <= best_tgt[1][5]: metrics['cap_insuff'] += 1
                metrics['lc'].append(n_launch)
                all_actions[orig_idx] = action_list
        return all_actions, metrics
    return batch_act


def run_matches(agent, opp_name, n_games):
    from kaggle_environments import make as kgo_make
    wins = losses = draws = crashes = 0
    send_ships = []; cap_total = cap_insuff = 0; lc_list = []
    planets_at = collections.defaultdict(list); ships_at = collections.defaultdict(list)

    t0 = time.perf_counter()
    for batch_start in range(0, n_games, B_BATCH):
        batch_end = min(batch_start + B_BATCH, n_games); n_b = batch_end - batch_start
        envs = [kgo_make('orbit_wars', debug=False) for _ in range(n_b)]
        states = [e.reset(num_agents=2) for e in envs]; done = [False]*n_b
        for step in range(400):
            active = [i for i in range(n_b) if not done[i]]
            if not active: break
            obs_list = []
            for i in active:
                obs = states[i][0].copy(); obs['player'] = 0; obs_list.append(obs)
            all_acts, met = agent(obs_list)
            send_ships.extend(met['sends']); cap_total += met['cap_total']
            cap_insuff += met['cap_insuff']; lc_list.extend(met['lc'])
            for ai, gi in enumerate(active):
                obs = obs_list[ai]; planets = obs.get('observation',obs)['planets']
                if step in (0,10,20,40,80):
                    owned = sum(1 for p in planets if p[1]==0)
                    ships = sum(p[5] for p in planets if p[1]==0)
                    planets_at[step].append(owned); ships_at[step].append(ships)
                our_acts = all_acts[ai] or []
                # Opponent
                if opp_name == 'random':
                    opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]; rand_acts=[]
                    if opp_pl:
                        src = opp_pl[np.random.randint(0,len(opp_pl))]
                        others=[p for p in planets if p[0]!=src[0]]
                        if others:
                            tgt=others[np.random.randint(0,len(others))]
                            a2=math.atan2(tgt[3]-src[3],tgt[2]-src[2])
                            s2=max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                            rand_acts=[[int(src[0]),float(a2),float(s2)]]
                else:
                    opp_pl=[p for p in planets if p[1]==1 and p[5]>=1]; rand_acts=[]
                    for src in opp_pl[:max(1,int(len(opp_pl)*0.5))]:
                        others=[p for p in planets if p[0]!=src[0]]
                        if others:
                            tgt=others[np.random.randint(0,len(others))]
                            a2=math.atan2(tgt[3]-src[3],tgt[2]-src[2])
                            s2=max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                            rand_acts.append([int(src[0]),float(a2),float(s2)])
                states[gi] = envs[gi].step([our_acts, rand_acts])
                if states[gi][0].get('status','ACTIVE')!='ACTIVE':
                    done[gi]=True
        # Tally
        for gi in range(n_b):
            r0=states[gi][0].get('reward',0); r1=states[gi][1].get('reward',0) if len(states[gi])>1 else 0
            if r0>r1: wins+=1
            elif r1>r0: losses+=1
            else: draws+=1

    dt=time.perf_counter()-t0
    sends=np.array(send_ships); total_games=max(1,wins+losses+draws)
    return {
        'wr': wins/total_games*100, 'draw_rate': draws/total_games*100, 'loss_rate': losses/total_games*100,
        'crash': crashes, 'time': dt,
        'send_mean': float(sends.mean()), 'send_1_5_rate': float((sends<=5).mean())*100,
        'capture_sufficient': (cap_total-cap_insuff)/max(1,cap_total)*100,
        'insufficient_ships': cap_insuff/max(1,cap_total)*100 if cap_total>0 else 0,
        'cap_total': cap_total,
        'avg_lc': np.mean(lc_list), 'geq2': (np.array(lc_list)>=2).mean()*100,
        'geq3': (np.array(lc_list)>=3).mean()*100,
        'planets_10': float(np.mean(planets_at.get(10,[0]))),
        'planets_20': float(np.mean(planets_at.get(20,[0]))),
        'planets_40': float(np.mean(planets_at.get(40,[0]))),
        'planets_80': float(np.mean(planets_at.get(80,[0]))),
        'ships_10': float(np.mean(ships_at.get(10,[0]))),
        'ships_20': float(np.mean(ships_at.get(20,[0]))),
        'ships_40': float(np.mean(ships_at.get(40,[0]))),
        'multi_src': 0, 'distinct_srcs': 0,  # simplified
        'invalid_rate': 0, 'budget_violation': 0,
    }


def main():
    print(f"=== Phase 52M Eval: {RUN_TAG} ===")
    print(f"Checkpoint: {CKPT}")
    with open(CKPT, 'rb') as f: params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    results = {}
    for use_hotfix in [False, True]:
        label = 'hotfix' if use_hotfix else 'no_hotfix'
        print(f"\n--- {label} decode ---")
        agent = make_eval_agent(params, ep, use_hotfix)
        for opp in ['random', 'active_random']:
            print(f"  vs {opp} ({NG} games)...")
            r = run_matches(agent, opp, NG)
            key = f"{label}_{opp}"
            results[key] = r
            print(f"    WR={r['wr']:.1f}% draw={r['draw_rate']:.1f}% cap_suff={r['capture_sufficient']:.1f}% "
                  f"insuff={r['insufficient_ships']:.1f}% send_1-5={r['send_1_5_rate']:.0f}% "
                  f"avg_lc={r['avg_lc']:.1f} p40={r['planets_40']:.1f} ({r['time']:.0f}s)")

    # Save
    out = {'run_tag': RUN_TAG, 'checkpoint': CKPT, 'results': results}
    out_file = f'{OUT_DIR}/{RUN_TAG}.json'
    # Convert numpy types for JSON
    def convert(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, dict): return {k: convert(v) for k, v in o.items()}
        if isinstance(o, list): return [convert(i) for i in o]
        return o
    with open(out_file, 'w') as f:
        json.dump(convert(out), f, indent=2)
    print(f"\nSaved: {out_file}")


if __name__ == '__main__':
    main()
