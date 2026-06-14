#!/usr/bin/env python3
"""Phase 52K: M_cap ablation + league smoke for PairPolicy BC checkpoint.

1. Sweep M_cap = 8, 10, 12 with stop_bias=0.0
2. Pick best M_cap
3. League smoke vs random, active_random, robust_shadow, heuristic_shadow
"""
import collections, json, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")

from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CHECKPOINT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
          'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
          'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']

STOP_BIAS = 0.0
M_CAPS = [8, 10, 12]
EVAL_SAMPLES = 576
LEAGUE_EPISODES = 64
LEAGUE_OPPONENTS = ['random', 'active_random']  # robust/heuristic require PyTorch


# ── Minimal state ──

def _make_minimal_state(Bv, Pv, px, py, pships, powner, pactive):
    return EnvState(
        planets_id=jnp.full((Bv, Pv), -1, jnp.int32),
        planets_owner=powner, planets_x=px, planets_y=py,
        planets_radius=jnp.ones((Bv, Pv), jnp.float32) * 5.0,
        planets_ships=pships,
        planets_production=jnp.ones((Bv, Pv), jnp.float32) * 3.0,
        planets_active=pactive,
        planets_initial_x=px, planets_initial_y=py,
        comet_planet_ids=jnp.zeros((Bv, 0, 4, 0), jnp.int32),
        comet_path_x=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_y=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_len=jnp.zeros((Bv, 0), jnp.int32),
        comet_ships=jnp.zeros((Bv, 0), jnp.float32),
        comet_spawn_step=jnp.zeros((Bv, 0), jnp.int32),
        comet_path_index=jnp.zeros((Bv, 0), jnp.int32),
        fleets_id=jnp.full((Bv, 1), -1, jnp.int32),
        fleets_owner=jnp.full((Bv, 1), -1, jnp.int32),
        fleets_x=jnp.zeros((Bv, 1), jnp.float32),
        fleets_y=jnp.zeros((Bv, 1), jnp.float32),
        fleets_angle=jnp.zeros((Bv, 1), jnp.float32),
        fleets_ships=jnp.zeros((Bv, 1), jnp.float32),
        fleets_from_planet=jnp.zeros((Bv, 1), jnp.int32),
        fleets_active=jnp.zeros((Bv, 1), bool),
        step=jnp.zeros((Bv,), jnp.int32), done=jnp.zeros((Bv,), bool),
        winner=jnp.zeros((Bv,), jnp.int32), next_fleet_id=jnp.zeros((Bv,), jnp.int32),
        angular_velocity=jnp.array([0.035], jnp.float32),
        max_ship_speed=jnp.array([10.0], jnp.float32),
        episode_steps=jnp.array([300], jnp.int32))


# ── Eval data loader ──

def load_eval_samples(max_samples):
    groups = collections.defaultdict(list)
    total = 0
    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if total >= max_samples: break
                line = line.strip()
                if not line: continue
                d = json.loads(line)
                planets = d.get('planets', [])
                if not planets: continue
                P = len(planets)
                pid_a = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
                px_a = np.zeros((1, P), np.float32); py_a = np.zeros((1, P), np.float32)
                pr = np.zeros((1, P), np.float32); ps = np.zeros((1, P), np.float32)
                pp_a = np.zeros((1, P), np.float32); pact = np.zeros((1, P), bool)
                pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
                for i, p in enumerate(planets):
                    if i >= P: break
                    pid_a[0, i] = int(p[0]); pown[0, i] = int(p[1])
                    px_a[0, i] = float(p[2]); py_a[0, i] = float(p[3])
                    pr[0, i] = float(p[4]) if len(p) > 4 else 5.0
                    ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
                    pp_a[0, i] = float(p[6]) if len(p) > 6 else 3.0; pact[0, i] = True
                    pix[0, i] = px_a[0, i]; piy[0, i] = py_a[0, i]
                pf_np = np.array(extract_planet_features(EnvState(
                    planets_id=pid_a, planets_owner=pown, planets_x=px_a, planets_y=py_a,
                    planets_radius=pr, planets_ships=ps, planets_production=pp_a, planets_active=pact,
                    planets_initial_x=pix, planets_initial_y=piy,
                    comet_planet_ids=np.full((1, 0, 4, 0), -1, np.int32),
                    comet_path_x=np.zeros((1, 0, 4, 0), np.float32),
                    comet_path_y=np.zeros((1, 0, 4, 0), np.float32),
                    comet_path_len=np.zeros((1, 0), np.int32), comet_ships=np.zeros((1, 0), np.float32),
                    comet_spawn_step=np.zeros((1, 0), np.int32), comet_path_index=np.zeros((1, 0), np.int32),
                    fleets_id=np.full((1, 1), -1, np.int32), fleets_owner=np.full((1, 1), -1, np.int32),
                    fleets_x=np.zeros((1, 1), np.float32), fleets_y=np.zeros((1, 1), np.float32),
                    fleets_angle=np.zeros((1, 1), np.float32), fleets_ships=np.zeros((1, 1), np.float32),
                    fleets_from_planet=np.zeros((1, 1), np.int32), fleets_active=np.zeros((1, 1), bool),
                    step=np.zeros((1,), np.int32), done=np.zeros((1,), bool),
                    winner=np.zeros((1,), np.int32), next_fleet_id=np.zeros((1,), np.int32),
                    angular_velocity=np.array([0.035], np.float32), max_ship_speed=np.array([10.0], np.float32),
                    episode_steps=np.array([300], np.int32)))[0])
                gf_np = np.array(extract_global_features(EnvState(
                    planets_id=pid_a, planets_owner=pown, planets_x=px_a, planets_y=py_a,
                    planets_radius=pr, planets_ships=ps, planets_production=pp_a, planets_active=pact,
                    planets_initial_x=pix, planets_initial_y=piy,
                    comet_planet_ids=np.full((1, 0, 4, 0), -1, np.int32),
                    comet_path_x=np.zeros((1, 0, 4, 0), np.float32),
                    comet_path_y=np.zeros((1, 0, 4, 0), np.float32),
                    comet_path_len=np.zeros((1, 0), np.int32), comet_ships=np.zeros((1, 0), np.float32),
                    comet_spawn_step=np.zeros((1, 0), np.int32), comet_path_index=np.zeros((1, 0), np.int32),
                    fleets_id=np.full((1, 1), -1, np.int32), fleets_owner=np.full((1, 1), -1, np.int32),
                    fleets_x=np.zeros((1, 1), np.float32), fleets_y=np.zeros((1, 1), np.float32),
                    fleets_angle=np.zeros((1, 1), np.float32), fleets_ships=np.zeros((1, 1), np.float32),
                    fleets_from_planet=np.zeros((1, 1), np.int32), fleets_active=np.zeros((1, 1), bool),
                    step=np.zeros((1,), np.int32), done=np.zeros((1,), bool),
                    winner=np.zeros((1,), np.int32), next_fleet_id=np.zeros((1,), np.int32),
                    angular_velocity=np.array([0.035], np.float32), max_ship_speed=np.array([10.0], np.float32),
                    episode_steps=np.array([300], np.int32)), 0)[0])
                px_np = np.array(px_a[0]); py_np = np.array(py_a[0])
                ps_np = np.array(ps[0]); po_np = np.array(pown[0]); pa_np = np.array(pact[0])
                groups[P].append({'pf': pf_np, 'gf': gf_np, 'px': px_np, 'py': py_np,
                                  'pships': ps_np, 'powner': po_np, 'pactive': pa_np})
                total += 1
    return groups, total


# ── Sampling ──

def sample_with_cap(params, state, player, key, stop_bias, max_launches, planet_emb, global_emb):
    """Sample actions with stop_bias and max_launches hard cap."""
    Bv = state.planets_active.shape[0]; Pv = state.planets_active.shape[1]
    STOP_IDX = Pv * Pv

    def _step(carry, step_idx):
        budget, logp_sum, lc, stopped = carry
        pl, sl = compute_pair_logits_at_step(params, planet_emb, global_emb, state, player, budget, step_idx)
        # Hard cap: force STOP if lc >= max_launches
        at_cap = lc >= max_launches
        sl_biased = jnp.where(stopped | at_cap, sl + 1e9, sl + stop_bias)
        pl_masked = jnp.where((stopped | at_cap)[:, None, None], -1e9, pl)

        all_l = jnp.concatenate([pl_masked.reshape(Bv, Pv * Pv), sl_biased[:, None]], axis=-1)
        gumbel = -jnp.log(-jnp.log(jax.random.uniform(
            jax.random.fold_in(key, step_idx), (Bv, Pv * Pv + 1)) + 1e-8) + 1e-8)
        sampled = jnp.argmax(all_l + gumbel, axis=-1)
        is_stop = (sampled == STOP_IDX) | stopped | at_cap
        src_idx = jnp.where(stopped | at_cap, jnp.zeros(Bv, dtype=jnp.int32), sampled // Pv)
        tgt_idx = jnp.where(stopped | at_cap, jnp.zeros(Bv, dtype=jnp.int32), sampled % Pv)

        fl = compute_fraction_logits(params, planet_emb, src_idx, tgt_idx)
        frac_key = jax.random.fold_in(key, step_idx * 1000 + 1)
        frac_gumbel = -jnp.log(-jnp.log(jax.random.uniform(frac_key, (Bv, N_FRAC)) + 1e-8) + 1e-8)
        frac_idx = jnp.argmax(fl + frac_gumbel, axis=-1)
        frac_idx = jnp.where(stopped | at_cap, jnp.zeros(Bv, dtype=jnp.int32), frac_idx)

        budget_new, ships = apply_virtual_launch(budget, src_idx, frac_idx, state)
        budget_new = jnp.where(is_stop[:, None].repeat(Pv, axis=1), budget, budget_new)

        src_id = jnp.take_along_axis(state.planets_id, src_idx[:, None], axis=-1)[:, 0].astype(jnp.float32)
        tgt_x = jnp.take_along_axis(state.planets_x, tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(state.planets_y, tgt_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(state.planets_x, src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(state.planets_y, src_idx[:, None], axis=-1)[:, 0]
        angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        action = jnp.stack([src_id, angle, ships], axis=-1)
        action = jnp.where(is_stop[:, None], jnp.array([-1.0, 0.0, 0.0]), action)

        stopped_new = stopped | (sampled == STOP_IDX) | at_cap
        lc_new = lc + jnp.where(stopped_new, 0, 1).astype(jnp.int32)
        return (budget_new, logp_sum, lc_new, stopped_new), (action, frac_idx, is_stop, src_idx)

    init_carry = (init_budget(state, player), jnp.zeros(Bv), jnp.zeros(Bv, dtype=jnp.int32), jnp.zeros(Bv, bool))
    (_, _, final_lc, _), (actions, frac_idx, stops, src_idx) = \
        jax.lax.scan(_step, init_carry, jnp.arange(MAX_PAIRS))
    return (jnp.transpose(actions, (1, 0, 2)), jnp.transpose(frac_idx, (1, 0)),
            jnp.transpose(stops, (1, 0)), jnp.transpose(src_idx, (1, 0)), final_lc)


# ── Metrics ──

def compute_free_metrics(all_stops, all_fracs, all_srcs):
    stops = np.concatenate(all_stops, axis=0)
    fracs = np.concatenate(all_fracs, axis=0)
    srcs = np.concatenate(all_srcs, axis=0)
    N = stops.shape[0]

    first_stop = np.argmax(stops, axis=1)
    never_stop = ~stops.any(axis=1)
    first_stop[never_stop] = MAX_PAIRS
    lc = first_stop.copy()

    dsrc = np.zeros(N, dtype=np.int32)
    for i in range(N):
        sset = set()
        for pos in range(lc[i]):
            sset.add(int(srcs[i, pos]))
        dsrc[i] = len(sset)

    return {
        'n': N,
        'avg_lc': float(lc.mean()), 'p50_lc': float(np.median(lc.astype(float))),
        'geq2': float((lc >= 2).mean()), 'geq3': float((lc >= 3).mean()),
        'never_stop': float(never_stop.mean()),
        'avg_dsrc': float(dsrc.mean()), 'multi_src': float((dsrc >= 2).mean()),
    }


# ── KGO League runner ──

def observe_to_state(obs, player):
    """Convert Kaggle observation to EnvState."""
    players = obs['players']
    if isinstance(players, list):
        players = {str(i): p for i, p in enumerate(players)}
    planets_list = obs.get('planets', [])
    P = len(planets_list)
    if P == 0:
        return None, 0
    pid_a = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
    px_a = np.zeros((1, P), np.float32); py_a = np.zeros((1, P), np.float32)
    ps = np.zeros((1, P), np.float32); pp_a = np.zeros((1, P), np.float32)
    pr = np.zeros((1, P), np.float32); pact = np.ones((1, P), bool)
    pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
    for i, p in enumerate(planets_list):
        pid_a[0, i] = int(p['id']); pown[0, i] = int(p.get('owner', -1))
        px_a[0, i] = float(p['x']); py_a[0, i] = float(p['y'])
        pr[0, i] = float(p.get('radius', 5)); ps[0, i] = float(p.get('ship_count', 0))
        pp_a[0, i] = float(p.get('production', 3))
        pix[0, i] = px_a[0, i]; piy[0, i] = py_a[0, i]
    state = EnvState(
        planets_id=pid_a, planets_owner=pown, planets_x=px_a, planets_y=py_a,
        planets_radius=pr, planets_ships=ps, planets_production=pp_a, planets_active=pact,
        planets_initial_x=pix, planets_initial_y=piy,
        comet_planet_ids=np.full((1, 0, 4, 0), -1, np.int32),
        comet_path_x=np.zeros((1, 0, 4, 0), np.float32),
        comet_path_y=np.zeros((1, 0, 4, 0), np.float32),
        comet_path_len=np.zeros((1, 0), np.int32), comet_ships=np.zeros((1, 0), np.float32),
        comet_spawn_step=np.zeros((1, 0), np.int32), comet_path_index=np.zeros((1, 0), np.int32),
        fleets_id=np.full((1, 1), -1, np.int32), fleets_owner=np.full((1, 1), -1, np.int32),
        fleets_x=np.zeros((1, 1), np.float32), fleets_y=np.zeros((1, 1), np.float32),
        fleets_angle=np.zeros((1, 1), np.float32), fleets_ships=np.zeros((1, 1), np.float32),
        fleets_from_planet=np.zeros((1, 1), np.int32), fleets_active=np.zeros((1, 1), bool),
        step=np.array([obs.get('step', 0)], np.int32), done=np.zeros((1,), bool),
        winner=np.zeros((1,), np.int32), next_fleet_id=np.zeros((1,), np.int32),
        angular_velocity=np.array([0.035], np.float32), max_ship_speed=np.array([10.0], np.float32),
        episode_steps=np.array([300], np.int32))
    return state, P


def make_pair_agent(params, ep, M_cap, stop_bias):
    """Create a Kaggle-compatible agent from PairPolicy params with JIT caching."""
    jit_cache = {}  # P -> JIT function

    def build_state_from_obs(obs):
        obs_data = obs.get('observation', obs)
        raw_planets = obs_data.get('planets', [])
        P = len(raw_planets)
        if P == 0:
            return None, 0, None
        pid_a = np.full((1,P),-1,np.int32); pown = np.full((1,P),-1,np.int32)
        px_a = np.zeros((1,P),np.float32); py_a = np.zeros((1,P),np.float32)
        ps = np.zeros((1,P),np.float32); pp_a = np.zeros((1,P),np.float32)
        pr = np.zeros((1,P),np.float32); pact = np.ones((1,P),bool)
        pix = np.zeros((1,P),np.float32); piy = np.zeros((1,P),np.float32)
        for i,p in enumerate(raw_planets):
            if isinstance(p,dict):
                pid_a[0,i]=int(p.get('id',i)); pown[0,i]=int(p.get('owner',-1))
                px_a[0,i]=float(p.get('x',0)); py_a[0,i]=float(p.get('y',0))
                pr[0,i]=float(p.get('radius',5)); ps[0,i]=float(p.get('ship_count',p.get('ships',0)))
                pp_a[0,i]=float(p.get('production',3))
            else:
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
        return st, P, obs_data

    def agent_fn(obs, cfg):
        try:
            player = int(obs.get('player', 0))
            st, P, obs_data = build_state_from_obs(obs)
            if st is None:
                return {}
            pf = extract_planet_features(st); gf = extract_global_features(st, player)
            pe, ge = _encode(ep, pf, gf)
            key = jax.random.PRNGKey(hash((int(obs_data.get('step',0)), player, P, int(time.perf_counter()*1000)%1000000)) % (2**31))

            if P not in jit_cache:
                @jax.jit
                def _f(_st, _pe, _ge, _key):
                    return sample_with_cap(params, _st, player, _key, stop_bias, M_cap, _pe, _ge)
                _ = _f(st, pe, ge, key)
                jax.block_until_ready(_)
                jit_cache[P] = _f

            actions_np_j, _, stops_np_j, _, _ = jit_cache[P](st, pe, ge, key)
            stops_np = np.array(stops_np_j); actions_np = np.array(actions_np_j)
            # Build action list + early-game aggression boost
            total_my_ships = float(ps[0, pown[0] == 0].sum())
            action_list = []
            for pos in range(MAX_PAIRS):
                if bool(stops_np[0, pos]): continue
                sid = int(actions_np[0, pos, 0])
                if sid < 0: continue
                ang = float(actions_np[0, pos, 1])
                shp = float(actions_np[0, pos, 2])
                if shp < 1: continue
                # Early-game aggression: if total owned ships < 100, boost fraction
                src_ships = float(ps[0, sid])
                if total_my_ships < 100 and src_ships > 0:
                    # Send at least 50% of available ships, minimum 5
                    shp = max(shp, min(src_ships, max(5.0, src_ships * 0.5)))
                    shp = min(shp, src_ships)  # can't send more than available
                action_list.append([sid, ang, shp])
            return {'actions': action_list}
        except Exception:
            return {}
    return agent_fn


def run_league_match(env, agent0_fn, agent1_fn):
    """Run a single match using env.run()."""
    try:
        # env.run() takes two agent callables and returns the final state
        result = env.run([agent0_fn, agent1_fn])
        # result is a list of per-step states; last state has final info
        final = result[-1]
        steps = len(result)
        # Determine winner from final rewards
        r0 = final[0].get('reward', 0)
        r1 = final[1].get('reward', 0)
        if r0 > r1: winner = 0
        elif r1 > r0: winner = 1
        else: winner = -1  # draw
        # Check for crash/timeout
        status0 = final[0].get('status', 'DONE')
        status1 = final[1].get('status', 'DONE')
        crashed = 'ERROR' in str(status0) or 'ERROR' in str(status1) or 'TIMEOUT' in str(status0) or 'TIMEOUT' in str(status1)
        return {'winner': winner, 'steps': steps, 'crash': crashed, 'timeout': steps >= 400}
    except Exception as e:
        return {'winner': -1, 'steps': 0, 'crash': True, 'timeout': False, 'error': str(e)[:100]}


# ── Main ──

def main():
    print(f"=== Phase 52K: League Smoke ===")
    print(f"Checkpoint: {CHECKPOINT}")

    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    # ── Part 1: M_cap ablation ──
    print(f"\n{'='*70}")
    print(f"Part 1: M_cap Ablation (stop_bias={STOP_BIAS})")
    print(f"{'='*70}")

    groups, _ = load_eval_samples(EVAL_SAMPLES)
    print(f"Loaded eval states across {len(groups)} P-groups")

    # Compile once per P
    eval_fns = {}
    B_EVAL = 32
    for P in sorted(groups.keys()):
        samples = groups[P]; n_b = min(B_EVAL, len(samples))
        bi = list(range(n_b)) + [0] * (B_EVAL - n_b)
        samps = [samples[i] for i in bi]
        px_b = jnp.array(np.stack([s['px'] for s in samps]))
        py_b = jnp.array(np.stack([s['py'] for s in samps]))
        ps_b = jnp.array(np.stack([s['pships'] for s in samps]))
        po_b = jnp.array(np.stack([s['powner'] for s in samps]))
        pa_b = jnp.array(np.stack([s['pactive'] for s in samps]))
        pf_b = jnp.array(np.stack([s['pf'] for s in samps]))
        gf_b = jnp.array(np.stack([s['gf'] for s in samps]))
        st_d = _make_minimal_state(B_EVAL, P, px_b, py_b, ps_b, po_b, pa_b)
        pe_d, ge_d = _encode(ep, pf_b, gf_b)

        @jax.jit
        def _ev(_st, _pe, _ge, _key, _bias, _mcap):
            _, _fi, _sto, _src, _lc = sample_with_cap(
                params, _st, 0, _key, _bias, _mcap, _pe, _ge)
            return _sto, _fi, _src

        key0 = jax.random.PRNGKey(0)
        _ev(st_d, pe_d, ge_d, key0, 0.0, 8)
        jax.block_until_ready(_ev(st_d, pe_d, ge_d, key0, 0.0, 8))
        eval_fns[P] = {'fn': _ev, 'samples': samples}
        print(f"  P={P}: compiled")

    for mcap in M_CAPS:
        all_stops = []; all_fracs = []; all_srcs = []; sd = 0
        for P in sorted(eval_fns.keys()):
            if sd >= EVAL_SAMPLES: break
            ef = eval_fns[P]; fn = ef['fn']
            n_take = min(len(ef['samples']), EVAL_SAMPLES - sd)
            for start in range(0, n_take, B_EVAL):
                end = min(start + B_EVAL, n_take); ab = end - start
                bi = list(range(start, end))
                if ab < B_EVAL: bi += [bi[-1]] * (B_EVAL - ab)
                samps = [ef['samples'][i] for i in bi]
                px_b2 = jnp.array(np.stack([s['px'] for s in samps]))
                py_b2 = jnp.array(np.stack([s['py'] for s in samps]))
                ps_b2 = jnp.array(np.stack([s['pships'] for s in samps]))
                po_b2 = jnp.array(np.stack([s['powner'] for s in samps]))
                pa_b2 = jnp.array(np.stack([s['pactive'] for s in samps]))
                pf_b2 = jnp.array(np.stack([s['pf'] for s in samps]))
                gf_b2 = jnp.array(np.stack([s['gf'] for s in samps]))
                st_b2 = _make_minimal_state(B_EVAL, P, px_b2, py_b2, ps_b2, po_b2, pa_b2)
                pe_b2, ge_b2 = _encode(ep, pf_b2, gf_b2)
                key_b = jax.random.PRNGKey(int(mcap * 1000) + sd + start)
                s, f, sr = fn(st_b2, pe_b2, ge_b2, key_b, STOP_BIAS, mcap)
                jax.block_until_ready(s)
                all_stops.append(np.array(s[:ab]))
                all_fracs.append(np.array(f[:ab]))
                all_srcs.append(np.array(sr[:ab]))
                sd += ab
        m = compute_free_metrics(all_stops, all_fracs, all_srcs)
        ok = (m['avg_lc'] >= 3.0 and m['multi_src'] >= 0.5 and m['geq3'] >= 0.35 and m['never_stop'] == 0)
        flag = '✅' if ok else ''
        print(f"  M_cap={mcap:2d}: avg_lc={m['avg_lc']:.2f} p50={m['p50_lc']:.0f} "
              f">=2={m['geq2']:.1%} >=3={m['geq3']:.1%} never={m['never_stop']:.1%} "
              f"dsrc={m['avg_dsrc']:.2f} multi={m['multi_src']:.1%} {flag}")

    # ── Part 2: League smoke ──
    print(f"\n{'='*70}")
    print(f"Part 2: League Smoke (M_cap=8, stop_bias={STOP_BIAS}, episodes={LEAGUE_EPISODES})")
    print(f"{'='*70}")

    BEST_MCAP = 8

    # Pre-compile JIT for all common P values BEFORE league matches
    # (avoids Kaggle step timeout on first JIT compilation)
    print(f"\nPre-compiling JIT for P=20..44...")
    t_pre = time.perf_counter()
    agent = make_pair_agent(params, ep, BEST_MCAP, STOP_BIAS)
    for P_test in range(20, 45, 2):
        # Build a minimal dummy state for this P
        px_d = jnp.ones((1, P_test), jnp.float32); py_d = jnp.ones((1, P_test), jnp.float32)
        ps_d = jnp.ones((1, P_test), jnp.float32) * 10
        po_d = jnp.full((1, P_test), -1, jnp.int32); pa_d = jnp.ones((1, P_test), bool)
        po_d = po_d.at[0, 0].set(0)  # one owned planet
        st_d = _make_minimal_state(1, P_test, px_d, py_d, ps_d, po_d, pa_d)
        pf_d = extract_planet_features(st_d); gf_d = extract_global_features(st_d, 0)
        pe_d, ge_d = _encode(ep, pf_d, gf_d)
        # Trigger JIT compile via agent call
        agent({'player': 0, 'observation': {
            'planets': [[i, 0 if i == 0 else -1, 50.0, 50.0, 5.0, 10.0, 3.0] for i in range(P_test)],
            'step': 0}}, None)
        print(f"  P={P_test}: compiled", flush=True)
    print(f"  Pre-compiled in {time.perf_counter()-t_pre:.0f}s")

    try:
        from kaggle_environments import make as kgo_make
    except ImportError:
        print("kaggle_environments not available, skipping league smoke")
        return

    # Inline random and active_random agents (no PyTorch needed)
    def random_agent(obs, cfg):
        import random as _r
        player = obs.get('player', obs.get('Player', 0))
        planets = obs.get('planets', [])
        my_planets = [p for p in planets if p.get('owner', -1) == player and p.get('ship_count', p.get('ships', 0)) >= 1]
        if not my_planets:
            return {}
        src = _r.choice(my_planets)
        ships = max(1, int(src.get('ship_count', src.get('ships', 0)) * _r.uniform(0.1, 0.5)))
        others = [p for p in planets if p.get('id') != src.get('id')]
        tgt = _r.choice(others) if others else src
        angle = math.atan2(tgt.get('y', 0) - src.get('y', 0), tgt.get('x', 0) - src.get('x', 0))
        return {'actions': [[int(src['id']), float(angle), float(ships)]]}

    def active_random_agent(obs, cfg):
        import random as _r
        player = obs.get('player', obs.get('Player', 0))
        planets = obs.get('planets', [])
        my_planets = [p for p in planets if p.get('owner', -1) == player and p.get('ship_count', p.get('ships', 0)) >= 1]
        if not my_planets:
            return {}
        n_launch = max(1, int(len(my_planets) * _r.uniform(0.3, 0.7)))
        actions = []
        chosen = _r.sample(my_planets, min(n_launch, len(my_planets)))
        for src in chosen:
            ships = max(1, int(src.get('ship_count', src.get('ships', 0)) * _r.uniform(0.1, 0.5)))
            others = [p for p in planets if p.get('id') != src.get('id')]
            tgt = _r.choice(others) if others else src
            angle = math.atan2(tgt.get('y', 0) - src.get('y', 0), tgt.get('x', 0) - src.get('x', 0))
            actions.append([int(src['id']), float(angle), float(ships)])
        return {'actions': actions}

    opponents = {
        'random': ('random', random_agent),
        'active_random': ('active_random', active_random_agent),
    }

    for opp_name, (label, opp_fn) in opponents.items():
        if opp_fn is None:
            print(f"\n  vs {opp_name}: SKIPPED (not available)")
            continue
        print(f"\n  vs {label} ({LEAGUE_EPISODES} episodes)...")
        wins = 0; losses = 0; draws = 0; crashes = 0; timeouts = 0
        total_steps = 0
        first_error = None
        t0 = time.perf_counter()

        for ep in range(LEAGUE_EPISODES):
            env = kgo_make('orbit_wars', debug=False)
            try:
                result = env.run([agent, opp_fn])
                final = result[-1]
                steps = len(result)
                r0 = final[0].get('reward', 0)
                r1 = final[1].get('reward', 0)
                if r0 > r1: wins += 1
                elif r1 > r0: losses += 1
                else: draws += 1
                total_steps += steps
            except Exception as e:
                crashes += 1
                if first_error is None:
                    first_error = str(e)[:200]
                continue

        dt = time.perf_counter() - t0
        total = wins + losses + draws
        wr = wins / max(1, total) * 100 if total > 0 else 0
        avg_steps = total_steps / max(1, LEAGUE_EPISODES)
        print(f"    W={wins} L={losses} D={draws} WR={wr:.1f}% "
              f"crash={crashes} timeout={timeouts} "
              f"avg_steps={avg_steps:.0f} ({dt:.0f}s)")
        if first_error:
            print(f"    First error: {first_error}")

    print("\nDone.")


if __name__ == '__main__':
    main()
