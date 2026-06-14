#!/usr/bin/env python3
"""Phase 52L P0: Early-game action effectiveness diagnostic.

Runs 128 games vs random, collects per-step data for steps 0-50.
Reports why PairPolicy fails to win: capture rate, ship sizes, target selection.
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
N_GAMES = 128
MAX_STEPS = 200  # Stop tracking after this many steps
STOP_BIAS = 0.0; M_CAP = 12; TRACK_STEPS = 50

# ── Agent ──

def make_agent(params, ep):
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
        for i, p in enumerate(planets_list):
            pid_a[0,i]=int(p[0]); pown[0,i]=int(p[1])
            px_a[0,i]=float(p[2]); py_a[0,i]=float(p[3])
            pr[0,i]=float(p[4]) if len(p)>4 else 5.0
            ps[0,i]=float(p[5]) if len(p)>5 else 0.0
            pp_a[0,i]=float(p[6]) if len(p)>6 else 3.0
            pact[0,i]=True; pix[0,i]=px_a[0,i]; piy[0,i]=py_a[0,i]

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

        action_list = []
        for pos in range(12):
            if bool(stops_np[0, pos]): continue
            sid = int(actions_np[0, pos, 0])
            if sid < 0: continue
            ang = float(actions_np[0, pos, 1])
            shp = float(actions_np[0, pos, 2])
            if shp < 1: continue
            action_list.append([sid, ang, shp])

        return {'actions': action_list, '_state': (ps, pown, pid_a, planets_list)}

    return agent_fn


# ── Metrics collector ──

def main():
    print(f"=== Phase 52L P0: Early-Game Diagnostic ===")
    print(f"Games: {N_GAMES}, track first {TRACK_STEPS} steps")

    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    agent = make_agent(params, ep)

    try:
        from kaggle_environments import make as kgo_make
    except ImportError:
        print("kaggle_environments not available")
        return

    # Accumulators
    send_ships_all = []      # list of (step, ship_count)
    src_ships_all = []       # list of (step, src_ships)
    tgt_owner_all = []       # list of (step, target_owner)
    tgt_ships_all = []       # list of (step, target_neutral_ships)
    capture_events = []      # list of (step, sent, target_had, success)
    planets_owned_hist = collections.defaultdict(list)  # step -> [owned_count]
    total_ships_hist = collections.defaultdict(list)    # step -> [total_ships]
    lc_hist = collections.defaultdict(list)             # step -> [launch_count]
    one_ship_launches = collections.defaultdict(int)    # step -> count
    total_launches_at_step = collections.defaultdict(int)

    print(f"\nRunning {N_GAMES} games...")
    t0 = time.perf_counter()

    for game_idx in range(N_GAMES):
        env = kgo_make('orbit_wars', debug=False)

        # Run step by step to collect data
        state = env.reset(num_agents=2)
        for step in range(MAX_STEPS):
            obs = state[0]; obs['player'] = 0
            obs_data = obs.get('observation', obs)
            planets = obs_data['planets']

            # Track planet ownership BEFORE action
            owned_before = sum(1 for p in planets if p[1] == 0)
            my_ships_before = sum(p[5] for p in planets if p[1] == 0)

            if step < TRACK_STEPS:
                planets_owned_hist[step].append(owned_before)
                total_ships_hist[step].append(my_ships_before)

            # Get our action
            result = agent(obs, None)
            our_actions = result.get('actions', [])

            # Get random opponent action
            opp_planets = [p for p in planets if p[1] == 1 and p[5] >= 1]
            rand_actions = []
            if opp_planets:
                src = opp_planets[np.random.randint(0, len(opp_planets))]
                others = [p for p in planets if p[0] != src[0]]
                if others:
                    tgt = others[np.random.randint(0, len(others))]
                    ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                    ships = max(1, int(src[5]*np.random.uniform(0.1, 0.5)))
                    rand_actions = [[int(src[0]), float(ang), float(ships)]]

            # Step
            state = env.step([our_actions, rand_actions])

            # Analyze our actions
            if step < TRACK_STEPS:
                n_launches = len(our_actions)
                lc_hist[step].append(n_launches)
                total_launches_at_step[step] += n_launches

                for act in our_actions:
                    sid, ang, ships_sent = act
                    # Find source planet
                    src_planet = next((p for p in planets if p[0] == sid), None)
                    if src_planet is None: continue
                    src_ships = src_planet[5]
                    send_ships_all.append((step, ships_sent))
                    src_ships_all.append((step, src_ships))

                    # Find target by angle
                    best_tgt = None; best_dist = float('inf')
                    for p in planets:
                        if p[0] == sid: continue
                        ta = math.atan2(p[3]-src_planet[3], p[2]-src_planet[2])
                        ad = abs(ta - ang); ad = min(ad, 2*math.pi - ad)
                        if ad < best_dist: best_dist = ad; best_tgt = p
                    if best_tgt:
                        tgt_owner_all.append((step, best_tgt[1]))
                        if best_tgt[1] == -1:  # neutral target
                            tgt_ships_all.append((step, best_tgt[5]))
                            # Did we capture? Check next state
                            obs_after = state[0].get('observation', state[0])
                            planets_after = obs_after['planets']
                            tgt_after = next((p for p in planets_after if p[0] == best_tgt[0]), None)
                            captured = tgt_after is not None and tgt_after[1] == 0
                            capture_events.append((step, ships_sent, best_tgt[5], captured))

                    if ships_sent < 1.5:
                        one_ship_launches[step] += 1

            # Check game end
            if state[0].get('status', 'DONE') != 'ACTIVE':
                break

        if game_idx % 16 == 0:
            print(f"  game {game_idx}/{N_GAMES}...", flush=True)

    dt = time.perf_counter() - t0
    print(f"Done in {dt:.0f}s ({N_GAMES/dt:.1f} games/s)")

    # ── Report ──
    print(f"\n{'='*70}")
    print(f"RESULTS (steps 0-{TRACK_STEPS-1})")
    print(f"{'='*70}")

    # Planets owned over time
    print(f"\n--- Planet Ownership ---")
    for step in [0, 10, 20, 30, 40, 50]:
        if step in planets_owned_hist:
            vals = planets_owned_hist[step]
            print(f"  step {step:3d}: mean_owned={np.mean(vals):.2f} median={np.median(vals):.0f} "
                  f"min={min(vals)} max={max(vals)}")

    # Total ships over time
    print(f"\n--- Total Ships ---")
    for step in [0, 10, 20, 30, 40, 50]:
        if step in total_ships_hist:
            vals = total_ships_hist[step]
            print(f"  step {step:3d}: mean={np.mean(vals):.1f} median={np.median(vals):.0f}")

    # Send ships distribution
    print(f"\n--- Send Ships Distribution ---")
    all_sends = [s for _, s in send_ships_all]
    bins = [1, 2, 3, 5, 8, 13, 21, 34, 55, 100, 200]
    hist, _ = np.histogram(all_sends, bins=bins)
    total_sends = len(all_sends)
    print(f"  Total launches analyzed: {total_sends}")
    for i in range(len(bins)-1):
        pct = hist[i]/max(1,total_sends)*100
        bar = '█' * int(pct/2)
        print(f"  [{bins[i]:4d}-{bins[i+1]:4d}): {hist[i]:5d} ({pct:5.1f}%) {bar}")

    # One-ship launch rate by step
    print(f"\n--- 1-Ship Launch Rate ---")
    for step in [0, 5, 10, 20, 30, 40]:
        total = total_launches_at_step.get(step, 0)
        ones = one_ship_launches.get(step, 0)
        rate = ones/max(1,total)*100
        print(f"  step {step:3d}: {ones}/{total} one-ship launches ({rate:.1f}%)")

    # Target owner distribution
    print(f"\n--- Target Owner Distribution ---")
    owners = collections.Counter(o for _, o in tgt_owner_all)
    total_tgts = len(tgt_owner_all)
    for owner in sorted(owners.keys()):
        label = {0: 'self', 1: 'enemy', -1: 'neutral'}.get(owner, str(owner))
        print(f"  {label:8s}: {owners[owner]:5d} ({owners[owner]/max(1,total_tgts)*100:.1f}%)")

    # Capture success rate
    print(f"\n--- Neutral Capture Success ---")
    if capture_events:
        captures = [e for e in capture_events if e[3]]  # e = (step, sent, had, captured)
        total = len(capture_events)
        success = len(captures)
        print(f"  Overall: {success}/{total} ({success/max(1,total)*100:.1f}%)")

        # By ships sent
        for label, lo, hi in [('1-2 ships', 0, 2), ('3-5 ships', 3, 5),
                               ('6-10 ships', 6, 10), ('11-20 ships', 11, 20),
                               ('21+ ships', 21, 9999)]:
            subset = [e for e in capture_events if lo <= e[1] <= hi]
            if subset:
                sub_ok = sum(1 for e in subset if e[3])
                print(f"  sent {label:12s}: {sub_ok}/{len(subset)} captures ({sub_ok/max(1,len(subset))*100:.1f}%)")

        # Insufficient ships analysis
        insufficient = [e for e in capture_events if e[1] <= e[2] and not e[3]]
        sufficient = [e for e in capture_events if e[1] > e[2]]
        if sufficient:
            suff_ok = sum(1 for e in sufficient if e[3])
            print(f"  Sufficient ships (sent>target): {suff_ok}/{len(sufficient)} "
                  f"({suff_ok/max(1,len(sufficient))*100:.1f}%)")
        print(f"  Insufficient ships (sent<=target): {len(insufficient)} total "
              f"(would never capture)")

    # Launch count over time
    print(f"\n--- Launch Count ---")
    for step in [0, 10, 20, 30, 40, 50]:
        if step in lc_hist:
            vals = lc_hist[step]
            print(f"  step {step:3d}: mean_lc={np.mean(vals):.2f} median={np.median(vals):.0f}")

    # Win rate summary
    print(f"\n{'='*70}")
    print("Diagnostic complete. Key questions answered:")
    if all_sends:
        pct_one_ship = sum(1 for s in all_sends if s < 1.5) / len(all_sends) * 100
        print(f"  One-ship launches: {pct_one_ship:.0f}% of all launches")
    if capture_events:
        cap_rate = sum(1 for e in capture_events if e[3]) / len(capture_events) * 100
        insufficient = sum(1 for e in capture_events if e[1] <= e[2])
        print(f"  Capture success: {cap_rate:.1f}% ({insufficient}/{len(capture_events)} had insufficient ships)")
    if 50 in planets_owned_hist:
        mean_owned_50 = np.mean(planets_owned_hist[50])
        print(f"  Mean planets owned at step 50: {mean_owned_50:.1f}")


if __name__ == '__main__':
    main()
