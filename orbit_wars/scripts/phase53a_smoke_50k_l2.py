#!/usr/bin/env python3
"""Phase 53A: 50K PPO Smoke with Level 2 (JAX step_batched + P_MAX padding).

Usage:
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    python scripts/phase53a_smoke_50k_l2.py
"""
import collections, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import (EnvState, init_state_from_python,
                                         step_batched, stack_env_states)
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
OUT_DIR = f'{_ROOT}/checkpoints/phase53a_smoke_50k_l2'
LOG_PATH = f'{_ROOT}/results/phase53a_smoke_50k_l2.log'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

# ── Config ──
B_ENV = 64; P_MAX = 48; M = 10; M_ACT = 16
MAX_STEPS = 512; TOTAL_STEPS = 50_000; MB_SIZE = 256
LR = 1e-5; CLIP_EPS = 0.1; ENT_COEF = 0.001; VF_COEF = 0.5; MAX_GRAD_NORM = 0.5
MAX_SEND_FRAC = 1.0
EVAL_EVERY = 10_000; SAVE_EVERY = 10_000; PARITY_EVERY = 1
EVAL_B_ENV = 16

_relu = lambda x: jnp.maximum(x, 0.0)


# ── Model helpers ──
def init_value_params(key, h=256):
    k1, k2 = jax.random.split(key)
    return {'w0': jax.random.normal(k1, (2*h, h), jnp.float32) * 0.02,
            'b0': jnp.zeros((h,), jnp.float32),
            'w1': jax.random.normal(k2, (h, 1), jnp.float32) * 0.02,
            'b1': jnp.zeros((1,), jnp.float32)}


def compute_value(vp, pe, ge):
    h = _relu(jnp.concatenate([pe.mean(axis=1), ge], -1) @ vp['w0'] + vp['b0'])
    return (h @ vp['w1'] + vp['b1']).squeeze(-1)


def grad_norm(g):
    return float(jnp.sqrt(sum(jnp.sum(l**2) for l in jax.tree_util.tree_leaves(g) if l is not None)))


# ── Minimal state builder (for eval only) ──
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
        angular_velocity=jnp.full((Bv,), 0.035, jnp.float32),
        max_ship_speed=jnp.full((Bv,), 10.0, jnp.float32),
        episode_steps=jnp.full((Bv,), 300, jnp.int32))


# ── Hotfix decode ──
def hotfix_decode(actions_jax, info, ps, pown, planets_lists):
    stops = np.array(info['stops']); acts = np.array(actions_jax)
    adj = []; m = {'n_adj': 0, 'n_skip': 0, 'n_total': 0}
    for bi in range(acts.shape[0]):
        bgt = ps[bi].copy()
        for i in range(bgt.shape[0]):
            if pown[bi, i] != 0: bgt[i] = 0
        al = []
        for pos in range(M):
            if bool(stops[bi, pos]): break
            sid = int(acts[bi, pos, 0]); ang = float(acts[bi, pos, 1])
            shp = float(acts[bi, pos, 2])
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
                shp = min(shp, math.floor(bgt[si] * MAX_SEND_FRAC))
                if shp != old: m['n_adj'] += 1
            bgt[si] = max(0, bgt[si] - shp)
            al.append([sid, ang, shp])
        adj.append(al)
    return adj, m


# ── State → planet lists ──
def _state_to_planet_lists(state):
    p_id = np.array(state.planets_id); p_owner = np.array(state.planets_owner)
    p_x = np.array(state.planets_x); p_y = np.array(state.planets_y)
    p_radius = np.array(state.planets_radius); p_ships = np.array(state.planets_ships)
    p_prod = np.array(state.planets_production); p_active = np.array(state.planets_active)
    B, P = p_id.shape; plists = []
    for b in range(B):
        planets = []
        for p_idx in range(P):
            if not p_active[b, p_idx]: continue
            planets.append([int(p_id[b, p_idx]), int(p_owner[b, p_idx]),
                           float(p_x[b, p_idx]), float(p_y[b, p_idx]),
                           float(p_radius[b, p_idx]), int(p_ships[b, p_idx]),
                           int(p_prod[b, p_idx])])
        plists.append(planets)
    return plists


# ── PPO loss (jit-compiled, params passed explicitly → no stale closure) ──
def make_ppo_fn(P):
    def loss_fn(pp, vp, batch):
        Ba = batch['actions'].shape[0]
        st = _ms(Ba, P, batch['px'], batch['py'], batch['pships'],
                 batch['powner'], batch['pactive'], pids=batch['planets_id'])
        nl = evaluate_actions(pp, st, 0, batch['actions'], batch['frac_idx'],
                              batch['pe'], batch['ge'], logprob_mask=batch['active_mask'],
                              hotfix_aware=True, tgt_idx_stored=batch.get('tgt_idx'))
        r = jnp.exp(nl - batch['old_logp']); cr = jnp.clip(r, 1-CLIP_EPS, 1+CLIP_EPS)
        pl = -jnp.minimum(r * batch['advantages'], cr * batch['advantages']).mean()
        ent = -(jnp.exp(nl) * nl).mean()  # approximate entropy
        v = compute_value(vp, batch['pe'], batch['ge'])
        vl = 0.5 * jnp.square(batch['returns'] - v).mean()
        s = {'policy_loss': pl, 'value_loss': vl, 'ratio_mean': r.mean(),
             'ratio_std': jnp.std(r), 'clip_frac': (jnp.abs(r-1) > CLIP_EPS).mean(),
             'approx_kl': (nl - batch['old_logp']).mean(), 'entropy': -nl.mean(),
             'val_mean': v.mean(), 'ret_mean': batch['returns'].mean(),
             'adv_std': jnp.std(batch['advantages'])}
        return pl + VF_COEF * vl - ENT_COEF * ent, s
    return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))


# ── Level 2 Rollout ──
def run_rollout(params, ep, rng_key):
    """Level 2 rollout: JAX step_batched, fixed B_ENV×P_MAX batch."""
    from kaggle_environments import make as kgo_make

    # Init Kaggle envs for map generation
    envs = [kgo_make('orbit_wars', debug=False) for _ in range(B_ENV)]
    py_states = [e.reset(num_agents=2) for e in envs]

    # Build JAX states
    jax_states = []
    for s in py_states:
        obs = s[0]; od = obs.get('observation', obs)
        planets = od.get('planets', []); fleets = od.get('fleets', [])
        js = init_state_from_python(planets, fleets, step=0,
                                     max_planets=P_MAX, max_fleets=128, batch_size=1)
        jax_states.append(js)
    state = stack_env_states(jax_states)

    done = [False] * B_ENV; traj = []; ep_rew = [0.0] * B_ENV
    outcomes = ['?'] * B_ENV
    rm = {'skip': 0, 'adj': 0, 'total': 0}
    total_transitions = 0

    # JIT-compile sample_actions once (params passed as arg → no stale closure)
    rf_cache = {}

    for step_idx in range(MAX_STEPS):
        was_active = np.array([not d for d in done])
        n_active = was_active.sum()
        if n_active == 0: break

        pf = extract_planet_features(state)
        gf = extract_global_features(state, player=0)
        pe_arr, ge_arr = _encode(ep, pf, gf)
        jax.block_until_ready((pe_arr[0, 0, 0], ge_arr[0, 0]))

        # JAX forward with explicit params arg
        if 'rf' not in rf_cache:
            @jax.jit
            def _rf(_params, _s, _pe, _ge, _k):
                return sample_actions(_params, _s, 0, _k, planet_emb=_pe,
                                      global_emb=_ge, hotfix_aware=True)
            _ = _rf(params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
            jax.block_until_ready(_); rf_cache['rf'] = _rf
        key = jax.random.PRNGKey(hash((rng_key, step_idx)) % (2**31))
        act_raw, tlp, _, info = rf_cache['rf'](params, state, pe_arr, ge_arr, key)
        jax.block_until_ready((act_raw[0, 0, 0], tlp[0]))

        # Hotfix
        plists = _state_to_planet_lists(state)
        ps_arr = np.array(state.planets_ships); po = np.array(state.planets_owner)
        adj, hfm = hotfix_decode(act_raw, info, ps_arr, po, plists)
        rm['skip'] += hfm['n_skip']; rm['adj'] += hfm['n_adj']
        rm['total'] += hfm['n_total']

        # Actions → [B_ENV, M_ACT, 3]
        our_actions = np.full((B_ENV, M_ACT, 3), -1.0, dtype=np.float32)
        our_actions[:, :, 0] = -1
        for b in range(B_ENV):
            for pos, a in enumerate(adj[b]):
                if pos >= M_ACT: break
                our_actions[b, pos, 0] = float(a[0])
                our_actions[b, pos, 1] = float(a[1])
                our_actions[b, pos, 2] = float(a[2])

        # Opponent actions (random first)
        opp_actions = np.full((B_ENV, M_ACT, 3), -1.0, dtype=np.float32)
        opp_actions[:, :, 0] = -1
        for b in range(B_ENV):
            planets_b = plists[b]
            opp = [p for p in planets_b if p[1] == 1 and p[5] >= 1]
            if opp:
                src = opp[np.random.randint(0, len(opp))]
                others = [p for p in planets_b if p[0] != src[0]]
                if others:
                    tgt = others[np.random.randint(0, len(others))]
                    ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                    s = max(1, int(src[5] * np.random.uniform(0.1, 0.5)))
                    opp_actions[b, 0, 0] = float(src[0])
                    opp_actions[b, 0, 1] = float(ang)
                    opp_actions[b, 0, 2] = float(s)

        # Freeze pre-step state
        pre_pid = np.array(state.planets_id)
        pre_px = np.array(state.planets_x); pre_py = np.array(state.planets_y)
        pre_pships = np.array(state.planets_ships)
        pre_powner = np.array(state.planets_owner)
        pre_pactive = np.array(state.planets_active)
        pre_pe = np.array(pe_arr); pre_ge = np.array(ge_arr)
        pre_act = np.array(act_raw); pre_frac = np.array(info['frac_idx'])
        pre_tlp = np.array(tlp); pre_amask = np.array(info['active_mask'])
        pre_src = np.array(info['src_idx']); pre_tgt = np.array(info['tgt_idx'])

        # JAX batched step
        state = step_batched(state, jnp.asarray(our_actions), jnp.asarray(opp_actions),
                             max_planets=P_MAX, max_fleets=128, max_actions=M_ACT)
        jax.block_until_ready(state.planets_ships)

        # Check done
        done_np = np.array(state.done); winner_np = np.array(state.winner)
        for b in range(B_ENV):
            if bool(done_np[b]) and not done[b]:
                done[b] = True
                w = int(winner_np[b])
                ep_rew[b] = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
                outcomes[b] = 'W' if w == 0 else ('L' if w == 1 else 'D')

        # Trajectory
        traj.append({
            'P': P_MAX,
            'planets_id': pre_pid[was_active].copy(),
            'orig_idx': [int(i) for i in np.where(was_active)[0]],
            'pe': pre_pe[was_active].copy(), 'ge': pre_ge[was_active].copy(),
            'px': pre_px[was_active].copy(), 'py': pre_py[was_active].copy(),
            'pships': pre_pships[was_active].copy(),
            'powner': pre_powner[was_active].copy(),
            'pactive': pre_pactive[was_active].copy(),
            'actions': pre_act[was_active].copy(),
            'frac_idx': pre_frac[was_active].copy(),
            'total_lp': pre_tlp[was_active].copy(),
            'active_mask': pre_amask[was_active].copy(),
            'src_idx': pre_src[was_active].copy(),
            'tgt_idx': pre_tgt[was_active].copy(),
            'rewards': np.array([ep_rew[i] for i in np.where(was_active)[0]]),
            'dones': np.array([done[i] for i in np.where(was_active)[0]]),
        })
        total_transitions += n_active

    wins = sum(1 for o in outcomes if o == 'W')
    draws = sum(1 for o in outcomes if o == 'D')
    losses = sum(1 for o in outcomes if o == 'L')
    unf = sum(1 for d in done if not d)
    return traj, rm, {'wins': wins, 'draws': draws, 'losses': losses,
                       'unf': unf, 'transitions': total_transitions}


# ── Buffer parity ──
def buffer_parity(params, traj, mode='sample'):
    buf_by_p = collections.defaultdict(list)
    for sd in traj: buf_by_p[sd['P']].append(sd)
    all_ok = True; results = {}
    for P in sorted(buf_by_p.keys()):
        pb = buf_by_p[P]; total_n = sum(b['actions'].shape[0] for b in pb)
        nc = total_n if mode == 'full' else min(256, total_n)
        pec = []; gec = []; pxc = []; pyc = []; psc = []; poc = []; pac_ = []
        pidc = []; actc = []; frc = []; lpc = []; amc = []; tcc = []
        collected = 0
        for b in pb:
            nb = b['actions'].shape[0]; take = min(nb, nc - collected)
            if take <= 0: break
            pec.append(b['pe'][:take]); gec.append(b['ge'][:take])
            pxc.append(b['px'][:take]); pyc.append(b['py'][:take])
            psc.append(b['pships'][:take]); poc.append(b['powner'][:take])
            pac_.append(b['pactive'][:take]); pidc.append(b['planets_id'][:take])
            actc.append(b['actions'][:take]); frc.append(b['frac_idx'][:take])
            lpc.append(b['total_lp'][:take]); amc.append(b['active_mask'][:take])
            tcc.append(b['tgt_idx'][:take]); collected += take
        if collected == 0: continue
        pe_c = jnp.array(np.concatenate(pec)); ge_c = jnp.array(np.concatenate(gec))
        st_c = _ms(collected, P,
                   jnp.array(np.concatenate(pxc)), jnp.array(np.concatenate(pyc)),
                   jnp.array(np.concatenate(psc)), jnp.array(np.concatenate(poc)),
                   jnp.array(np.concatenate(pac_)),
                   pids=jnp.array(np.concatenate(pidc)))
        elp = evaluate_actions(params, st_c, 0,
                               jnp.array(np.concatenate(actc)),
                               jnp.array(np.concatenate(frc)),
                               pe_c, ge_c,
                               logprob_mask=jnp.array(np.concatenate(amc)),
                               hotfix_aware=True,
                               tgt_idx_stored=jnp.array(np.concatenate(tcc)))
        jax.block_until_ready(elp)
        old = jnp.concatenate(lpc); diff = jnp.abs(old - elp)
        md = float(diff.max()); ad = float(diff.mean())
        rat = jnp.exp(elp - old); kl = float((elp - old).mean())
        rm_val = float(rat.mean())
        if md <= 5e-4 and ad <= 1e-4: flag = '✅'
        elif md <= 1e-3 and ad <= 3e-4 and 0.999 <= rm_val <= 1.001 and abs(kl) <= 1e-3:
            flag = '⚠️'
        else:
            flag = '❌'; all_ok = False
        results[P] = {'max': md, 'mean': ad, 'ratio': rm_val, 'kl': kl,
                       'flag': flag, 'n': collected}
    return all_ok, results


# ── PPO update ──
def ppo_update_step(params, vp, osp, osv, traj):
    opt = optax.chain(optax.clip_by_global_norm(MAX_GRAD_NORM), optax.adam(LR))
    jc = {}
    buf_by_p = collections.defaultdict(list)
    for sd in traj: buf_by_p[sd['P']].append(sd)
    metrics = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0, 'approx_kl': 0,
               'n_updates': 0, 'grad_p': 0, 'grad_v': 0, 'clip_frac': 0,
               'ratio_mean': 0, 'ratio_std': 0}
    all_ret = []; all_adv = []
    for P, pb in buf_by_p.items():
        if len(pb) < 2: continue
        pec = []; gec = []; pxc = []; pyc = []; psc = []; poc = []; pac_ = []
        pidc = []; actc = []; frc = []; lpc = []; amc = []; rwc = []; tcc2 = []
        for b in pb:
            nb = b['actions'].shape[0]
            pec.append(b['pe'][:nb]); gec.append(b['ge'][:nb])
            pxc.append(b['px'][:nb]); pyc.append(b['py'][:nb])
            psc.append(b['pships'][:nb]); poc.append(b['powner'][:nb])
            pac_.append(b['pactive'][:nb]); pidc.append(b['planets_id'][:nb])
            actc.append(b['actions']); frc.append(b['frac_idx'])
            lpc.append(b['total_lp']); amc.append(b['active_mask'])
            rwc.append(b['rewards'][:nb]); tcc2.append(b['tgt_idx'][:nb])
        rets = np.concatenate(rwc); advs = rets - rets.mean()
        all_ret.extend(rets); all_adv.extend(advs)
        Bb = sum(x.shape[0] for x in actc)
        batch = {
            'pe': jnp.array(np.concatenate(pec)),
            'ge': jnp.array(np.concatenate(gec)),
            'px': jnp.array(np.concatenate(pxc)),
            'py': jnp.array(np.concatenate(pyc)),
            'pships': jnp.array(np.concatenate(psc)),
            'powner': jnp.array(np.concatenate(poc)),
            'pactive': jnp.array(np.concatenate(pac_)),
            'planets_id': jnp.array(np.concatenate(pidc)),
            'actions': jnp.array(np.concatenate(actc)),
            'frac_idx': jnp.array(np.concatenate(frc)),
            'old_logp': jnp.array(np.concatenate(lpc)),
            'advantages': jnp.array(advs),
            'returns': jnp.array(rets),
            'active_mask': jnp.array(np.concatenate(amc)),
            'tgt_idx': jnp.array(np.concatenate(tcc2)),
        }
        if P not in jc: jc[P] = make_ppo_fn(P)
        for ms in range(0, Bb, MB_SIZE):
            me = min(ms+MB_SIZE, Bb); mb = {k: v[ms:me] for k, v in batch.items()}
            (loss, st), (gp, gv) = jc[P](params, vp, mb)
            jax.block_until_ready((st['policy_loss'], st['value_loss']))
            up, _ = opt.update(gp, osp, params); uv, _ = opt.update(gv, osv, vp)
            params = optax.apply_updates(params, up)
            vp = optax.apply_updates(vp, uv)
            for mk in ['policy_loss', 'value_loss', 'entropy', 'approx_kl',
                        'clip_frac', 'ratio_mean', 'ratio_std']:
                if mk in st: metrics[mk] += float(st[mk])
            metrics['n_updates'] += 1
            metrics['grad_p'] += grad_norm(gp); metrics['grad_v'] += grad_norm(gv)
    nu = max(1, metrics['n_updates'])
    for k in ['policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_frac',
              'ratio_mean', 'ratio_std', 'grad_p', 'grad_v']:
        metrics[k] /= nu
    metrics['ret_mean'] = float(np.mean(all_ret)); metrics['ret_std'] = float(np.std(all_ret))
    metrics['adv_std'] = float(np.std(all_adv))
    metrics['ret_min'] = float(np.min(all_ret)); metrics['ret_max'] = float(np.max(all_ret))
    return params, vp, osp, osv, metrics


# ── Eval vs random ──
def eval_vs_random(params, ep, n_envs=EVAL_B_ENV):
    """Quick eval with hotfix decode vs random opponent."""
    from kaggle_environments import make as kgo_make
    envs = [kgo_make('orbit_wars', debug=False) for _ in range(n_envs)]
    states = [e.reset(num_agents=2) for e in envs]
    done = [False] * n_envs; outcomes = ['?'] * n_envs
    total_launches = 0; total_steps = 0

    rf_cache = {}
    for step_idx in range(300):
        active = [i for i in range(n_envs) if not done[i]]
        if not active: break
        n = len(active)

        # Build padded state
        pa = np.full((n, P_MAX), -1, np.int32); po = np.full((n, P_MAX), -1, np.int32)
        px = np.zeros((n, P_MAX), np.float32); py = np.zeros((n, P_MAX), np.float32)
        ps_arr = np.zeros((n, P_MAX), np.float32)
        pp = np.zeros((n, P_MAX), np.float32); pactv = np.zeros((n, P_MAX), bool)
        plists = []
        for bi, i in enumerate(active):
            obs = states[i][0]; od = obs.get('observation', obs)
            planets = od.get('planets', []); plists.append(planets)
            for j, p in enumerate(planets):
                pa[bi, j] = int(p[0]); po[bi, j] = int(p[1])
                px[bi, j] = float(p[2]); py[bi, j] = float(p[3])
                ps_arr[bi, j] = float(p[5]) if len(p) > 5 else 0
                pp[bi, j] = float(p[6]) if len(p) > 6 else 3; pactv[bi, j] = True

        st = _ms(n, P_MAX, px, py, ps_arr, po, pactv, pids=jnp.array(pa))
        pf = extract_planet_features(st); gf = extract_global_features(st, 0)
        pe_arr, ge_arr = _encode(ep, pf, gf)
        jax.block_until_ready((pe_arr[0, 0, 0], ge_arr[0, 0]))

        if 'rf' not in rf_cache:
            @jax.jit
            def _rf_eval(_params, _s, _pe, _ge, _k):
                return sample_actions(_params, _s, 0, _k, planet_emb=_pe,
                                      global_emb=_ge, hotfix_aware=True)
            _ = _rf_eval(params, st, pe_arr, ge_arr, jax.random.PRNGKey(0))
            jax.block_until_ready(_); rf_cache['rf'] = _rf_eval
        key = jax.random.PRNGKey(hash((step_idx, 9999)) % (2**31))
        act_raw, _, _, info = rf_cache['rf'](params, st, pe_arr, ge_arr, key)
        jax.block_until_ready(act_raw[0, 0, 0])

        adj, _ = hotfix_decode(act_raw, info, ps_arr, po, plists)

        for bi, i in enumerate(active):
            oa = adj[bi] if bi < len(adj) else []
            if oa: total_launches += len(oa)
            planets_list = plists[bi]
            opp_planets = [p for p in planets_list if p[1] == 1 and p[5] >= 1]
            ra = []
            if opp_planets:
                src = opp_planets[np.random.randint(0, len(opp_planets))]
                others = [p for p in planets_list if p[0] != src[0]]
                if others:
                    tgt = others[np.random.randint(0, len(others))]
                    a = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
                    s = max(1, int(src[5] * np.random.uniform(0.1, 0.5)))
                    ra = [[int(src[0]), float(a), float(s)]]
            states[i] = envs[i].step([oa, ra])
            if states[i][0].get('status', 'ACTIVE') != 'ACTIVE':
                done[i] = True
                r0 = states[i][0].get('reward', 0)
                outcomes[i] = 'W' if r0 == 1 else ('L' if r0 == -1 else 'D')
        total_steps += 1

    wins = sum(1 for o in outcomes if o == 'W')
    draws = sum(1 for o in outcomes if o == 'D')
    losses = sum(1 for o in outcomes if o == 'L')
    avg_launches = total_launches / max(1, n_envs * total_steps)
    wr = wins / max(1, n_envs) * 100
    return {'wr': wr, 'wins': wins, 'draws': draws, 'losses': losses,
            'avg_launches': avg_launches, 'total_steps': total_steps}


# ── Logging ──
def log_msg(msg):
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{timestamp}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, 'a') as f: f.write(line + '\n')


def log_metrics(step, rollout_metrics, ppo_metrics, parity_ok, eval_metrics=None):
    r = rollout_metrics; p = ppo_metrics
    lines = [
        f"=== Step {step} ===",
        f"  Rollout: W={r['wins']} L={r['losses']} D={r['draws']} unf={r['unf']} "
        f"skip={r['skip']} adj={r['adj']} total_actions={r['total']} "
        f"transitions={r['transitions']} time={r['time']:.1f}s sps={r['sps']:.1f}",
        f"  Rewards: ret_mean={p['ret_mean']:.4f} ret_std={p['ret_std']:.4f} "
        f"ret_min={p['ret_min']:.4f} ret_max={p['ret_max']:.4f} adv_std={p['adv_std']:.4f}",
        f"  PPO: pl={p['policy_loss']:.4f} vl={p['value_loss']:.4f} "
        f"ent={p['entropy']:.4f} kl={p['approx_kl']:.4f} "
        f"clip={p['clip_frac']:.4f} ratio_m={p['ratio_mean']:.4f}±{p['ratio_std']:.4f}",
        f"  Grad: gp={p['grad_p']:.2f} gv={p['grad_v']:.2f} updates={p['n_updates']}",
        f"  Parity: {'✅' if parity_ok else '❌'}",
    ]
    if eval_metrics:
        lines.append(
            f"  Eval: WR={eval_metrics['wr']:.1f}% "
            f"W={eval_metrics['wins']} D={eval_metrics['draws']} L={eval_metrics['losses']} "
            f"avg_launches={eval_metrics['avg_launches']:.2f}")
    for line in lines: log_msg(line)


# ── Main ──
def main():
    log_msg("=== Phase 53A 50K PPO Smoke (Level 2) ===")
    log_msg(f"B_ENV={B_ENV} P_MAX={P_MAX} M={M} TOTAL_STEPS={TOTAL_STEPS}")
    log_msg(f"LR={LR} CLIP_EPS={CLIP_EPS} ENT_COEF={ENT_COEF} VF_COEF={VF_COEF}")

    # Init
    t0 = time.perf_counter()
    with open(INIT_CKPT, 'rb') as f: params = pickle.load(f)
    vp = init_value_params(jax.random.PRNGKey(123))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    opt = optax.chain(optax.clip_by_global_norm(MAX_GRAD_NORM), optax.adam(LR))
    osp = opt.init(params); osv = opt.init(vp)
    rng_key = 42
    total_env_steps = 0
    update_count = 0

    while total_env_steps < TOTAL_STEPS:
        update_count += 1; rng_key += 1

        # ── Rollout ──
        t_roll = time.perf_counter()
        traj, rm, outcomes = run_rollout(params, ep, rng_key)
        dt_roll = time.perf_counter() - t_roll
        tr = outcomes['transitions']; total_env_steps += tr
        rollout_metrics = {
            'wins': outcomes['wins'], 'losses': outcomes['losses'],
            'draws': outcomes['draws'], 'unf': outcomes['unf'],
            'skip': rm['skip'], 'adj': rm['adj'], 'total': rm['total'],
            'transitions': tr, 'time': dt_roll, 'sps': tr / dt_roll,
        }
        log_msg(f"Rollout {update_count}: {tr} transitions in {dt_roll:.1f}s "
                f"({tr/dt_roll:.1f} sps) W={outcomes['wins']} L={outcomes['losses']} "
                f"D={outcomes['draws']} skip={rm['skip']}")

        # ── Parity ──
        parity_ok = True
        if update_count % PARITY_EVERY == 0:
            ok, results = buffer_parity(params, traj, 'sample')
            parity_ok = ok
            for P, r in results.items():
                log_msg(f"  Parity P={P}: max={r['max']:.2e} mean={r['mean']:.2e} "
                        f"ratio={r['ratio']:.6f} kl={r['kl']:.6f} {r['flag']}")

        # ── PPO Update ──
        params, vp, osp, osv, ppo_metrics = ppo_update_step(params, vp, osp, osv, traj)

        # ── Log ──
        log_metrics(total_env_steps, rollout_metrics, ppo_metrics, parity_ok)

        # ── Gate checks ──
        gates = [
            ('skip==0', rm['skip'] == 0),
            ('unf==0', outcomes['unf'] == 0),
            ('no_NaN_policy_loss', not math.isnan(ppo_metrics['policy_loss'])),
            ('no_NaN_value_loss', not math.isnan(ppo_metrics['value_loss'])),
            ('no_inf_policy_loss', not math.isinf(ppo_metrics['policy_loss'])),
            ('no_inf_value_loss', not math.isinf(ppo_metrics['value_loss'])),
            ('KL<0.05', abs(ppo_metrics['approx_kl']) < 0.05),
            ('entropy>0', ppo_metrics['entropy'] > 0),
        ]
        all_gates_ok = all(g for _, g in gates)
        for n, g in gates:
            if not g: log_msg(f"  ❌ GATE FAIL: {n}")
        if not all_gates_ok:
            log_msg("❌❌❌ GATE FAILURE — stopping ❌❌❌")
            break

        # ── Eval ──
        if total_env_steps % EVAL_EVERY < tr or total_env_steps >= TOTAL_STEPS:
            log_msg("--- Eval vs random ---")
            eval_metrics = eval_vs_random(params, ep, EVAL_B_ENV)
            log_metrics(total_env_steps, rollout_metrics, ppo_metrics, parity_ok, eval_metrics)

        # ── Save checkpoint ──
        if total_env_steps % SAVE_EVERY < tr or total_env_steps >= TOTAL_STEPS:
            ckpt_path = f'{OUT_DIR}/ckpt_{total_env_steps:06d}.pkl'
            with open(ckpt_path, 'wb') as f:
                pickle.dump(params, f)
            log_msg(f"Saved checkpoint: {ckpt_path}")

    # ── Final ──
    dt_total = time.perf_counter() - t0
    log_msg(f"=== Complete: {total_env_steps} steps in {dt_total:.0f}s "
            f"({total_env_steps/dt_total:.1f} e2e_sps) ===")
    ckpt_final = f'{OUT_DIR}/ckpt_final.pkl'
    with open(ckpt_final, 'wb') as f: pickle.dump(params, f)
    log_msg(f"Final checkpoint: {ckpt_final}")


if __name__ == '__main__':
    main()
