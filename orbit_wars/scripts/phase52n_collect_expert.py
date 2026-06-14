#!/usr/bin/env python3
"""Phase 52N: Collect expert early-game traces.

Sources: champion_jax_agent, lb1224, champion_jax_learned, champion_jax_ppo.
Opponents: random, active_random.
Filter: step<=80, owned<=5, src_ships<=80.
"""
import collections, json, math, os, pickle, sys, time
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f'{_ROOT}/src')
sys.path.insert(0, f'{_ROOT}/agents')

from kaggle_environments import make as kgo_make

OUT_DIR = f'{_ROOT}/data/traces/expert_early'
os.makedirs(OUT_DIR, exist_ok=True)

# Config
B_BATCH = 32; N_GAMES = 500; MAX_STEP = 80; MAX_OWNED = 5; MAX_SRC_SHIPS = 80
SAVE_EVERY = 2000
OPPONENTS = ['random', 'active_random']

# Expert sources
EXPERT_SOURCES = {
    'champion': 'agents.champion_jax_agent',
    'champion_learned': 'agents.champion_jax_learned_agent',
    'champion_ppo': 'agents.champion_jax_ppo_agent',
    'champion_memdistill': 'agents.champion_jax_memdistill_agent',
}
# lb1224 excluded — too slow (heavy mission planner with orbital physics)


def load_expert(name, import_path):
    """Load an expert agent function. Returns agent_fn(obs, cfg) -> dict."""
    try:
        mod = __import__(import_path, fromlist=['agent'])
        agent_fn = mod.agent
        # Quick smoke test
        return agent_fn
    except Exception as e:
        print(f"  [{name}] SKIP: {e}")
        return None


def get_opp_action(opp_name, planets):
    if opp_name == 'random':
        opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]; rand_acts = []
        if opp_pl:
            src = opp_pl[np.random.randint(0,len(opp_pl))]
            others = [p for p in planets if p[0]!=src[0]]
            if others:
                tgt = others[np.random.randint(0,len(others))]
                a2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                s2 = max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                rand_acts = [[int(src[0]), float(a2), float(s2)]]
        return rand_acts
    else:
        opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]; rand_acts = []
        for src in opp_pl[:max(1,int(len(opp_pl)*0.5))]:
            others = [p for p in planets if p[0]!=src[0]]
            if others:
                tgt = others[np.random.randint(0,len(others))]
                a2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                s2 = max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                rand_acts.append([int(src[0]), float(a2), float(s2)])
        return rand_acts


def should_keep(obs, step):
    if step > MAX_STEP: return False
    obs_data = obs.get('observation', obs)
    planets = obs_data.get('planets', [])
    owned = sum(1 for p in planets if p[1] == 0)
    if owned > MAX_OWNED: return False
    for p in planets:
        if p[1] == 0 and p[5] > MAX_SRC_SHIPS: return False
    return True


def build_sample(obs, actions, step):
    obs_data = obs.get('observation', obs)
    planets = obs_data.get('planets', [])
    planets_out = [[int(p[0]), int(p[1]), float(p[2]), float(p[3]),
                    float(p[4]) if len(p)>4 else 5.0,
                    float(p[5]) if len(p)>5 else 0.0,
                    float(p[6]) if len(p)>6 else 3.0] for p in planets]
    expert_moves = [[int(a[0]), float(a[1]), float(a[2])] for a in actions]
    return {'planets': planets_out, 'expert_moves': expert_moves, 'step': step}


def parse_actions(act_result):
    """Parse agent output into list of [src_id, angle, ships]."""
    if isinstance(act_result, dict):
        actions = act_result.get('actions', act_result.get('action', []))
    elif isinstance(act_result, list):
        actions = act_result
    else:
        return []
    if not actions: return []
    out = []
    for a in actions:
        if isinstance(a, dict):
            out.append([int(a.get('src_id', a.get('source_id', 0))),
                        float(a.get('angle', 0)),
                        float(a.get('ship_count', a.get('num_ships', 1)))])
        elif isinstance(a, (list, tuple)) and len(a) >= 3:
            out.append([int(a[0]), float(a[1]), float(a[2])])
    return out


def main():
    print(f"=== Phase 52N: Expert Early-Game Trace Collection ===")
    print(f"Games per (expert, opponent): {N_GAMES}")
    t_start = time.perf_counter()

    # Load experts
    experts = {}
    for name, path in EXPERT_SOURCES.items():
        fn = load_expert(name, path)
        if fn:
            experts[name] = fn
            print(f"  [{name}] LOADED")
    print(f"\n{len(experts)} experts available: {list(experts.keys())}")

    total_all = 0
    for expert_name, expert_fn in experts.items():
        for opp_name in OPPONENTS:
            out_file = f'{OUT_DIR}/{expert_name}_vs_{opp_name}.jsonl'
            print(f'\n--- {expert_name} vs {opp_name} -> {out_file} ---')
            total_samples = 0
            f_out = open(out_file, 'w')
            save_counter = 0
            t0 = time.perf_counter()

            for batch_start in range(0, N_GAMES, B_BATCH):
                batch_end = min(batch_start + B_BATCH, N_GAMES)
                n_b = batch_end - batch_start
                envs = [kgo_make('orbit_wars', debug=False) for _ in range(n_b)]
                states = [e.reset(num_agents=2) for e in envs]
                done = [False] * n_b

                for step in range(400):
                    active = [i for i in range(n_b) if not done[i]]
                    if not active: break
                    for i in active:
                        obs_outer = states[i][0]
                        obs_inner = obs_outer.get('observation', obs_outer).copy()
                        obs_inner['player'] = 0
                        try:
                            act = expert_fn(obs_inner, None)
                            actions = parse_actions(act)
                        except Exception:
                            actions = []
                        if should_keep(obs_inner, step) and actions:
                            f_out.write(json.dumps(build_sample(obs_inner, actions, step)) + '\n')
                            total_samples += 1; save_counter += 1
                        planets = obs_inner.get('planets',[])
                        rand_acts = get_opp_action(opp_name, planets)
                        try:
                            obs1 = states[i][1].copy(); obs1['player'] = 1
                            opp_act = get_opp_action(opp_name, planets)  # random opponent
                        except Exception:
                            opp_act = []
                        states[i] = envs[i].step([actions, opp_act])
                        if states[i][0].get('status','ACTIVE') != 'ACTIVE':
                            done[i] = True

                if save_counter >= SAVE_EVERY:
                    f_out.flush()
                    elapsed = (time.perf_counter()-t0)/60
                    rate = total_samples/max(0.001,elapsed)
                    print(f'  {total_samples:,} samples ({elapsed:.0f}m, {rate:.0f}/m)', flush=True)
                    save_counter = 0

            f_out.close()
            total_all += total_samples
            dt = (time.perf_counter()-t0)/60
            print(f'  Done: {total_samples} samples in {dt:.0f}m')

    total_h = (time.perf_counter()-t_start)/3600
    print(f'\nTotal: {total_all} samples in {total_h:.1f}h')


if __name__ == '__main__':
    main()
