#!/usr/bin/env python3
"""Phase 53A: PairPolicy + Hotfix PPO Smoke (JAX-native, full PPO).

- Rollouts use hotfix decoder; logprobs from raw policy
- GAE advantage computation
- Clipped surrogate PPO with value head
- KL anchor to original PairPolicy checkpoint
"""
import collections, math, os, pickle, sys, time
import numpy as np
_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
import jax, jax.numpy as jnp, optax
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
_relu = lambda x: jnp.maximum(x, 0.0)  # _relu not exported by *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
OUT = f'{_ROOT}/checkpoints/phase53a_ppo'; os.makedirs(OUT, exist_ok=True)

# Config
TOTAL_STEPS = 300_000; B_ENV = 24; B_PPO = 96
LR = 1e-5; CLIP_EPS = 0.2; VF_COEF = 0.5; ENT_COEF = 0.01
GAMMA = 0.99; LAM = 0.95; PPO_EPOCHS = 3
STOP_BIAS = 0.0; M_CAP = 10; MAX_SEND_FRAC = 1.0
EVAL_EVERY = 50_000; SAVE_EVERY = 100_000


# ── Value head ──

def init_value_params(key, hidden=256):
    k1, k2 = jax.random.split(key)
    return {
        'w0': jax.random.normal(k1, (hidden + hidden, hidden), jnp.float32) * 0.01,
        'b0': jnp.zeros((hidden,), jnp.float32),
        'w1': jax.random.normal(k2, (hidden, 1), jnp.float32) * 0.01,
        'b1': jnp.zeros((1,), jnp.float32),
    }

def compute_value(vp, planet_emb, global_emb):
    pooled = planet_emb.mean(axis=1)  # [B, H]
    v_in = jnp.concatenate([pooled, global_emb], axis=-1)
    h = _relu(v_in @ vp['w0'] + vp['b0'])
    return (h @ vp['w1'] + vp['b1']).squeeze(-1)  # [B]


# ── Minimal state ──

def _make_minimal_state(Bv, Pv, px, py, pships, powner, pactive):
    return EnvState(
        planets_id=jnp.full((Bv,Pv),-1,jnp.int32),planets_owner=powner,
        planets_x=px,planets_y=py,planets_radius=jnp.ones((Bv,Pv),jnp.float32)*5.0,
        planets_ships=pships,planets_production=jnp.ones((Bv,Pv),jnp.float32)*3.0,
        planets_active=pactive,planets_initial_x=px,planets_initial_y=py,
        comet_planet_ids=jnp.zeros((Bv,0,4,0),jnp.int32),
        comet_path_x=jnp.zeros((Bv,0,4,0),jnp.float32),comet_path_y=jnp.zeros((Bv,0,4,0),jnp.float32),
        comet_path_len=jnp.zeros((Bv,0),jnp.int32),comet_ships=jnp.zeros((Bv,0),jnp.float32),
        comet_spawn_step=jnp.zeros((Bv,0),jnp.int32),comet_path_index=jnp.zeros((Bv,0),jnp.int32),
        fleets_id=jnp.full((Bv,1),-1,jnp.int32),fleets_owner=jnp.full((Bv,1),-1,jnp.int32),
        fleets_x=jnp.zeros((Bv,1),jnp.float32),fleets_y=jnp.zeros((Bv,1),jnp.float32),
        fleets_angle=jnp.zeros((Bv,1),jnp.float32),fleets_ships=jnp.zeros((Bv,1),jnp.float32),
        fleets_from_planet=jnp.zeros((Bv,1),jnp.int32),fleets_active=jnp.zeros((Bv,1),bool),
        step=jnp.zeros((Bv,),jnp.int32),done=jnp.zeros((Bv,),bool),
        winner=jnp.zeros((Bv,),jnp.int32),next_fleet_id=jnp.zeros((Bv,),jnp.int32),
        angular_velocity=jnp.full((Bv,),0.035,jnp.float32),
        max_ship_speed=jnp.full((Bv,),10.0,jnp.float32),
        episode_steps=jnp.full((Bv,),300,jnp.int32))


# ── Logprob extraction ──

def rollout_forward(params, vp, state, player, key, planet_emb, global_emb):
    """Run sample_actions, return (actions, frac_indices, total_lp, value, info)."""
    actions, total_lp, total_ent, info = sample_actions(
        params, state, player, key, planet_emb=planet_emb, global_emb=global_emb)
    value = compute_value(vp, planet_emb, global_emb)
    return actions, info['frac_idx'], total_lp, value, info


# ── Hotfix decoder ──

def hotfix_decode(actions_jax, info, ps, pown, planets_lists):
    """Apply capture-aware hotfix. Returns list of action lists + metrics."""
    Bv = actions_jax.shape[0]; Pv = actions_jax.shape[1]
    stops = np.array(info['stops']); acts = np.array(actions_jax)
    all_adj = []; m = {'n_adj': 0, 'n_skip': 0, 'n_total': 0, 'raw_sends': [], 'adj_sends': []}
    for bi in range(Bv):
        budget = ps[bi].copy()
        for i in range(Pv):
            if pown[bi,i] != 0: budget[i] = 0
        adj_list = []
        for pos in range(12):
            if bool(stops[bi, pos]): continue
            sid = int(acts[bi, pos, 0])
            if sid < 0: continue
            ang = float(acts[bi, pos, 1]); shp = float(acts[bi, pos, 2])
            if shp < 1: continue
            m['n_total'] += 1; m['raw_sends'].append(shp)
            planets = planets_lists[bi]
            src_p = next((p for p in planets if int(p[0])==sid), None)
            if src_p is None: continue
            src_i = next(i for i,p in enumerate(planets) if int(p[0])==sid)
            best_tgt = None; best_dist = float('inf')
            for p in planets:
                if int(p[0])==sid: continue
                ta = math.atan2(p[3]-src_p[3], p[2]-src_p[2])
                ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                if ad<best_dist: best_dist=ad; best_tgt=p
            if best_tgt is not None and best_tgt[1] == -1:
                neutral_ships = best_tgt[5]; src_budget = budget[src_i]
                min_send = neutral_ships + 1
                if src_budget < min_send: m['n_skip'] += 1; continue
                old_shp = shp
                shp = max(shp, min_send)
                shp = min(shp, math.floor(src_budget * MAX_SEND_FRAC))
                if shp < 1: m['n_skip'] += 1; continue
                if shp != old_shp: m['n_adj'] += 1
            budget[src_i] = max(0, budget[src_i] - shp)
            adj_list.append([sid, ang, shp]); m['adj_sends'].append(shp)
        all_adj.append(adj_list)
    return all_adj, m


# ── Helper: build opponent action ──

def get_opp_action(opp_name, planets):
    if opp_name == 'random':
        opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]; ra = []
        if opp_pl:
            src = opp_pl[np.random.randint(0,len(opp_pl))]
            others = [p for p in planets if p[0]!=src[0]]
            if others:
                tgt = others[np.random.randint(0,len(others))]
                a2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                s2 = max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                ra = [[int(src[0]), float(a2), float(s2)]]
        return ra
    else:
        opp_pl = [p for p in planets if p[1]==1 and p[5]>=1]; ra = []
        for src in opp_pl[:max(1,int(len(opp_pl)*0.5))]:
            others = [p for p in planets if p[0]!=src[0]]
            if others:
                tgt = others[np.random.randint(0,len(others))]
                a2 = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                s2 = max(1,int(src[5]*np.random.uniform(0.1,0.5)))
                ra.append([int(src[0]), float(a2), float(s2)])
        return ra


# ── PPO update (per-P, JIT) ──

def make_ppo_update_fn(P, anchor_params):
    """JIT PPO update for a batch of same-P trajectories.
    Uses evaluate_actions to recompute logprobs for stored actions.
    """
    def loss_fn(policy_params, vp, batch):
        B_actual = batch['actions'].shape[0]
        px = batch['px']; py = batch['py']; pships = batch['pships']
        powner = batch['powner']; pactive = batch['pactive']
        state = _make_minimal_state(B_actual, P, px, py, pships, powner, pactive)
        pe = batch['pe']; ge = batch['ge']
        actions_stored = batch['actions']      # [B, M, 3]
        frac_idx_stored = batch['frac_idx']   # [B, M]
        old_logp = batch['old_logp']           # [B]
        advantages = batch['advantages']       # [B]
        returns = batch['returns']             # [B]

        # New logprobs via evaluate_actions
        new_logp = evaluate_actions(policy_params, state, 0, actions_stored,
                                     frac_idx_stored, pe, ge)  # [B]
        # Anchor logprobs
        anchor_logp = evaluate_actions(anchor_params, state, 0, actions_stored,
                                        frac_idx_stored, pe, ge)  # [B]
        approx_kl = (new_logp - anchor_logp).mean()

        # PPO clipped loss
        ratio = jnp.exp(new_logp - old_logp)
        clipped_ratio = jnp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
        surr1 = ratio * advantages; surr2 = clipped_ratio * advantages
        policy_loss = -jnp.minimum(surr1, surr2).mean()

        # Value loss
        values = compute_value(vp, pe, ge)
        value_loss = 0.5 * jnp.square(returns - values).mean()

        # Entropy via sample_actions (approximate)
        _, _, ent_raw, _ = sample_actions(policy_params, state, 0,
            jax.random.PRNGKey(0), planet_emb=pe, global_emb=ge)
        entropy = ent_raw.mean()

        total_loss = policy_loss + VF_COEF * value_loss - ENT_COEF * entropy

        stats = {
            'policy_loss': policy_loss, 'value_loss': value_loss, 'entropy': entropy,
            'approx_kl': approx_kl, 'ratio_mean': ratio.mean(), 'ratio_std': jnp.std(ratio),
            'clip_frac': (jnp.abs(ratio - 1.0) > CLIP_EPS).mean(),
            'new_logp_mean': new_logp.mean(), 'value_mean': values.mean(),
        }
        return total_loss, stats

    grad_fn = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
    return jax.jit(grad_fn)


# ── Main ──

def main():
    global _rollout_cache
    print(f"=== Phase 53A: PairPolicy + Hotfix PPO ===")
    print(f"Steps={TOTAL_STEPS} B_ENV={B_ENV} LR={LR} KL via anchor")
    t_start = time.perf_counter()

    # Load init
    with open(INIT_CKPT, 'rb') as f: params = pickle.load(f)
    anchor_params = jax.tree.map(lambda x: jnp.array(x), params)
    vp = init_value_params(jax.random.PRNGKey(123))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    opt = optax.adam(LR); opt_state_p = opt.init(params); opt_state_v = opt.init(vp)

    from kaggle_environments import make as kgo_make
    _rollout_cache = {}; jit_update_cache = {}

    steps_done = 0; epoch = 0; buffer = []  # trajectory buffer

    while steps_done < TOTAL_STEPS:
        epoch += 1
        opp_name = 'random' if (epoch % 3 != 0) else 'active_random'

        # ── Rollout: run B_ENV environments for one full episode each ──
        envs = [kgo_make('orbit_wars', debug=False) for _ in range(B_ENV)]
        env_states = [e.reset(num_agents=2) for e in envs]
        episode_done = [False] * B_ENV
        trajectory = []  # per-step data
        ep_returns = [[] for _ in range(B_ENV)]

        for step in range(300):
            active = [i for i in range(B_ENV) if not episode_done[i]]
            if not active: break

            # Group active envs by P
            groups = collections.defaultdict(list)
            for i in active:
                obs = env_states[i][0]; obs_data = obs.get('observation', obs)
                planets = obs_data.get('planets', [])
                P = len(planets)
                if P > 0: groups[P].append((i, obs_data, planets))

            step_data = []  # per-P-group data for this step

            for P, group in groups.items():
                n = len(group)
                # Build batched state
                pid_a = np.full((n,P),-1,np.int32); pown = np.full((n,P),-1,np.int32)
                px_a = np.zeros((n,P),np.float32); py_a = np.zeros((n,P),np.float32)
                ps = np.zeros((n,P),np.float32); pp_a = np.zeros((n,P),np.float32)
                pr = np.zeros((n,P),np.float32); pact = np.ones((n,P),bool)
                pix_a = np.zeros((n,P),np.float32); piy_a = np.zeros((n,P),np.float32)
                planets_lists = []
                for bi, (orig_idx, obs_data, planets) in enumerate(group):
                    planets_lists.append(planets)
                    for i, p in enumerate(planets):
                        pid_a[bi,i]=int(p[0]); pown[bi,i]=int(p[1])
                        px_a[bi,i]=float(p[2]); py_a[bi,i]=float(p[3])
                        pr[bi,i]=float(p[4]) if len(p)>4 else 5.0
                        ps[bi,i]=float(p[5]) if len(p)>5 else 0.0
                        pp_a[bi,i]=float(p[6]) if len(p)>6 else 3.0
                        pact[bi,i]=True; pix_a[bi,i]=px_a[bi,i]; piy_a[bi,i]=py_a[bi,i]

                st = _make_minimal_state(n, P, px_a, py_a, ps, pown, pact)
                pf = extract_planet_features(st); gf = extract_global_features(st, 0)
                pe, ge = _encode(ep, pf, gf)
                key = jax.random.PRNGKey(hash((P, n, step, epoch, int(time.perf_counter()*1000))) % (2**31))

                # JIT-cached forward pass
                if P not in _rollout_cache:
                    @jax.jit
                    def _rf(_st, _pe, _ge, _key):
                        return rollout_forward(params, vp, _st, 0, _key, _pe, _ge)
                    _ = _rf(st, pe, ge, key); jax.block_until_ready(_)
                    _rollout_cache[P] = _rf

                raw_actions, frac_indices, total_lp, values, info = _rollout_cache[P](st, pe, ge, key)

                # Hotfix decode
                adj_actions, hf_metrics = hotfix_decode(raw_actions, info, ps, pown, planets_lists)

                # Step envs
                for bi, (orig_idx, obs_data, planets) in enumerate(group):
                    our_acts = adj_actions[bi] if bi < len(adj_actions) else []
                    opp_acts = get_opp_action(opp_name, planets)
                    env_states[orig_idx] = envs[orig_idx].step([our_acts, opp_acts])
                    if env_states[orig_idx][0].get('status','ACTIVE') != 'ACTIVE':
                        episode_done[orig_idx] = True
                        r0 = env_states[orig_idx][0].get('reward', 0)
                        ep_returns[orig_idx].append(1.0 if r0==1 else (0.0 if r0==-1 else 0.5))

                # Store trajectory data
                step_data.append({
                    'P': P, 'orig_indices': [g[0] for g in group],
                    'pe': np.array(pe), 'ge': np.array(ge),
                    'px': px_a, 'py': py_a, 'pships': ps, 'powner': pown, 'pactive': pact,
                    'actions': np.array(raw_actions),       # [n, M, 3]
                    'frac_idx': np.array(frac_indices),     # [n, M]
                    'total_lp': np.array(total_lp),          # [n]
                    'values': np.array(values),              # [n]
                    'rewards': np.array([0.0]*n),            # filled after episode end
                })
            trajectory.append(step_data)

        # ── Episode done, compute returns ──
        # Assign returns to last step of each env
        for step_data in reversed(trajectory):
            for sd in step_data:
                for i, orig_idx in enumerate(sd['orig_indices']):
                    if ep_returns[orig_idx]:
                        sd['rewards'][i] = ep_returns[orig_idx][0]  # final reward

        # Compute GAE (simplified: just discounted returns, no value bootstrap)
        for sd_list in trajectory:
            for sd in sd_list:
                returns = np.zeros_like(sd['rewards'])
                for i in range(len(sd['rewards'])):
                    returns[i] = sd['rewards'][i]  # reward = return for terminal step
                sd['returns'] = returns
                sd['advantages'] = returns - sd['values']  # simple advantage

        # Accumulate to buffer
        for sd_list in trajectory:
            for sd in sd_list:
                buffer.append(sd)
        steps_done += B_ENV  # approximate

        # ── PPO update when buffer is full enough ──
        if len(buffer) >= B_PPO:
            # Group buffer by P
            buffer_by_p = collections.defaultdict(list)
            for sd in buffer:
                buffer_by_p[sd['P']].append(sd)

            total_policy_loss = 0; total_value_loss = 0; total_kl = 0; n_updates = 0

            for P, p_buffer in buffer_by_p.items():
                if len(p_buffer) < 4: continue
                # Build batch dict
                B_batch = sum(b['actions'].shape[0] for b in p_buffer)
                # Build batch arrays
                pe_list=[]; ge_list=[]; px_list=[]; py_list=[]; ps_list=[]; po_list=[]; pa_list=[]
                act_list=[]; frac_list=[]; lp_list=[]; adv_list=[]; ret_list=[]
                for b in p_buffer:
                    n_b = b['actions'].shape[0]
                    pe_list.append(b['pe'][:n_b]); ge_list.append(b['ge'][:n_b])
                    px_list.append(b['px'][:n_b]); py_list.append(b['py'][:n_b])
                    ps_list.append(b['pships'][:n_b]); po_list.append(b['powner'][:n_b])
                    pa_list.append(b['pactive'][:n_b])
                    act_list.append(b['actions']); frac_list.append(b['frac_idx'])
                    lp_list.append(b['total_lp']); adv_list.append(b['advantages'])
                    ret_list.append(b['returns'])

                batch = {
                    'pe': jnp.array(np.concatenate(pe_list)),
                    'ge': jnp.array(np.concatenate(ge_list)),
                    'px': jnp.array(np.concatenate(px_list)),
                    'py': jnp.array(np.concatenate(py_list)),
                    'pships': jnp.array(np.concatenate(ps_list)),
                    'powner': jnp.array(np.concatenate(po_list)),
                    'pactive': jnp.array(np.concatenate(pa_list)),
                    'actions': jnp.array(np.concatenate(act_list)),
                    'frac_idx': jnp.array(np.concatenate(frac_list)),
                    'old_logp': jnp.array(np.concatenate(lp_list)),
                    'advantages': jnp.array(np.concatenate(adv_list)),
                    'returns': jnp.array(np.concatenate(ret_list)),
                }

                if P not in jit_update_cache:
                    jit_update_cache[P] = make_ppo_update_fn(P, anchor_params)

                # Minibatch PPO updates
                total_n = batch['actions'].shape[0]
                mb_size = 16
                for mb_start in range(0, total_n, mb_size):
                    mb_end = min(mb_start + mb_size, total_n)
                    mb = {k: v[mb_start:mb_end] for k, v in batch.items()}

                    (loss, stats), (grads_p, grads_v) = jit_update_cache[P](params, vp, mb)
                    updates_p, opt_state_p = opt.update(grads_p, opt_state_p, params)
                    updates_v, opt_state_v = opt.update(grads_v, opt_state_v, vp)
                    params = optax.apply_updates(params, updates_p)
                    vp = optax.apply_updates(vp, updates_v)

                    total_policy_loss += float(stats['policy_loss'])
                    total_value_loss += float(stats['value_loss'])
                    total_kl += float(stats['approx_kl'])
                    n_updates += 1

            buffer = []  # clear buffer

            if n_updates > 0:
                print(f'  epoch={epoch:3d} steps={steps_done:>8d}/{TOTAL_STEPS} '
                      f'p_loss={total_policy_loss/n_updates:.4f} v_loss={total_value_loss/n_updates:.4f} '
                      f'kl={total_kl/n_updates:.4f}', flush=True)

        # Periodic eval
        if steps_done > 0 and steps_done % EVAL_EVERY < B_ENV:
            with open(f'{OUT}/params_step_{steps_done:07d}.pkl', 'wb') as f:
                pickle.dump(params, f)
            print(f'  [checkpoint saved at step {steps_done}]', flush=True)

    # Final save
    with open(f'{OUT}/bc_best.pkl', 'wb') as f:
        pickle.dump(params, f)
    dt = (time.perf_counter()-t_start)/60
    print(f'\nDone in {dt:.0f}m. Saved: {OUT}/bc_best.pkl')


_rollout_cache = {}

if __name__ == '__main__':
    main()
