#!/usr/bin/env python3
"""Phase 54: Rule-Augmented Adaptive League PPO.

Key features vs Phase53E:
- JAX rule zoo opponents (33K SPS, no training overhead)
- Category quotas: rule_zoo=45%, self=30%, core=25%
- Within-category adaptive sampling based on EMA WR
- Pre-compiled rule opponent functions
- E1@104K hot-start
"""
import argparse, collections, dataclasses, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import (EnvState, init_state_from_python,
                                         step_batched, stack_env_states)
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode
from src.jax_rl.rule_opponents import get_jit_opponent_fn, OPPONENT_POOL_NAMES

INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
E1_BEST = f'{_ROOT}/runs/phase53e_adaptive_e1/checkpoints/best_active_random.pkl'

P_MAX, M, M_ACT = 48, 10, 16

# ── Category config ──
CATEGORY_QUOTA = {'rule_zoo': 0.45, 'self_pool': 0.30, 'core': 0.25}
RULE_NAMES = [n for n in OPPONENT_POOL_NAMES if n not in ('random_jax', 'active_random_jax')]
CORE_NAMES = ['active_random', 'random_jax', 'bc_baseline']

# ── Model helpers ──
_relu = lambda x: jnp.maximum(x, 0.0)

def init_value_params(key, h=256):
    k1, k2 = jax.random.split(key)
    return {'w0': jax.random.normal(k1, (2*h, h), jnp.float32)*0.02,
            'b0': jnp.zeros((h,), jnp.float32),
            'w1': jax.random.normal(k2, (h, 1), jnp.float32)*0.02,
            'b1': jnp.zeros((1,), jnp.float32)}

def compute_value(vp, pe, ge):
    h = _relu(jnp.concatenate([pe.mean(axis=1), ge], -1) @ vp['w0'] + vp['b0'])
    return (h @ vp['w1'] + vp['b1']).squeeze(-1)

def grad_norm(g):
    return float(jnp.sqrt(sum(jnp.sum(l**2) for l in jax.tree_util.tree_leaves(g) if l is not None)))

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


# ── Hotfix ──
def hotfix_decode_for_player(actions_jax, info, ps, pown, planets_lists, player=0, max_send_frac=1.0):
    stops = np.array(info['stops']); acts = np.array(actions_jax)
    adj = []; m = {'n_adj': 0, 'n_skip': 0, 'n_total': 0}
    for bi in range(acts.shape[0]):
        bgt = ps[bi].copy()
        for i in range(bgt.shape[0]):
            if pown[bi, i] != player: bgt[i] = 0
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
                shp = min(shp, math.floor(bgt[si] * max_send_frac))
                if shp != old: m['n_adj'] += 1
            bgt[si] = max(0, bgt[si] - shp)
            al.append([sid, ang, shp])
        adj.append(al)
    return adj, m


def _state_to_planet_lists(state):
    p_id = np.array(state.planets_id); p_owner = np.array(state.planets_owner)
    p_x = np.array(state.planets_x); p_y = np.array(state.planets_y)
    p_r = np.array(state.planets_radius); p_s = np.array(state.planets_ships)
    p_p = np.array(state.planets_production); p_a = np.array(state.planets_active)
    B, P = p_id.shape; plists = []
    for b in range(B):
        planets = []
        for p_idx in range(P):
            if not p_a[b, p_idx]: continue
            planets.append([int(p_id[b, p_idx]), int(p_owner[b, p_idx]),
                           float(p_x[b, p_idx]), float(p_y[b, p_idx]),
                           float(p_r[b, p_idx]), int(p_s[b, p_idx]), int(p_p[b, p_idx])])
        plists.append(planets)
    return plists


def actions_to_batched(adj_list, B, M_ACT):
    act = np.full((B, M_ACT, 3), -1.0, dtype=np.float32); act[:, :, 0] = -1
    for b in range(B):
        for pos, a in enumerate(adj_list[b]):
            if pos >= M_ACT: break
            act[b, pos, 0] = float(a[0]); act[b, pos, 1] = float(a[1])
            act[b, pos, 2] = float(a[2])
    return jnp.asarray(act)


def gen_opp_actions(plists, B, M_ACT, opp_type):
    opp_arr = np.full((B, M_ACT, 3), -1.0, dtype=np.float32); opp_arr[:, :, 0] = -1
    for b in range(B):
        planets_b = plists[b]
        if opp_type == 'active_random':
            cand = [p for p in planets_b if p[1] == 1 and p[5] >= 1]
        else:
            cand = [p for p in planets_b if p[5] >= 1]
        if not cand: continue
        src = cand[np.random.randint(0, len(cand))]
        others = [p for p in planets_b if p[0] != src[0]]
        if not others: continue
        tgt = others[np.random.randint(0, len(others))]
        ang = math.atan2(tgt[3]-src[3], tgt[2]-src[2])
        s = max(1, int(src[5] * np.random.uniform(0.1, 0.5)))
        opp_arr[b, 0, 0] = float(src[0]); opp_arr[b, 0, 1] = float(ang)
        opp_arr[b, 0, 2] = float(s)
    return jnp.asarray(opp_arr)


# ── Adaptive Opponent Tracker ──
@dataclasses.dataclass
class OppTracker:
    name: str; category: str; ema_wr: float = 0.60; recent_wr: float = 0.60
    times_played: int = 0; last_played_step: int = 0
    min_w: float = 0.02; max_w: float = 0.30; current_w: float = 0.10
    rule_fn: object = None  # pre-compiled JAX function for rule opponents

    def update_ema(self, wr_pct: float, decay: float = 0.75):
        wr = wr_pct / 100.0
        self.recent_wr = wr
        self.ema_wr = decay * self.ema_wr + (1 - decay) * wr

    def compute_weight(self, current_step: int, eval_every: int, target_wr: float = 0.60):
        h = math.exp(-((self.ema_wr - target_wr)**2) / (2 * 0.20**2))
        if self.ema_wr > 0.90: h *= 0.25
        elif self.ema_wr < 0.20: h *= 0.50
        if 0.40 <= self.ema_wr <= 0.75: h *= 1.2
        periods = (current_step - self.last_played_step) / max(1, eval_every) if self.last_played_step > 0 else 0
        recall = min(0.50, 0.08 * periods)
        raw = self.min_w + h + recall
        self.current_w = max(self.min_w, min(raw, self.max_w))
        return self.current_w


# ── PPO loss ──
def make_ppo_fn(P, player, clip_eps, vf_coef, ent_coef):
    def loss_fn(pp, vp, batch):
        Ba = batch['actions'].shape[0]
        st = _ms(Ba, P, batch['px'], batch['py'], batch['pships'],
                 batch['powner'], batch['pactive'], pids=batch['planets_id'])
        nl = evaluate_actions(pp, st, player, batch['actions'], batch['frac_idx'],
                              batch['pe'], batch['ge'], logprob_mask=batch['active_mask'],
                              hotfix_aware=True, tgt_idx_stored=batch.get('tgt_idx'))
        r = jnp.exp(nl - batch['old_logp']); cr = jnp.clip(r, 1-clip_eps, 1+clip_eps)
        pl = -jnp.minimum(r * batch['advantages'], cr * batch['advantages']).mean()
        ent = -(jnp.exp(nl) * nl).mean()
        v = compute_value(vp, batch['pe'], batch['ge'])
        vl = 0.5 * jnp.square(batch['returns'] - v).mean()
        s = {'policy_loss': pl, 'value_loss': vl, 'ratio_mean': r.mean(),
             'ratio_std': jnp.std(r), 'clip_frac': (jnp.abs(r-1)>clip_eps).mean(),
             'approx_kl': (nl-batch['old_logp']).mean(), 'entropy': -nl.mean(),
             'val_mean': v.mean(), 'ret_mean': batch['returns'].mean(),
             'adv_std': jnp.std(batch['advantages'])}
        return pl + vf_coef*vl - ent_coef*ent, s
    return jax.jit(jax.value_and_grad(loss_fn, argnums=(0,1), has_aux=True))


# ── Rollout ──
def run_rollout(params, ep, opp_tracker, opp_pool_snapshots, bc_params, cfg, rng_key, rng_state):
    from kaggle_environments import make as kgo_make
    B = cfg['b_env']; P_MAX = cfg['p_max']; M_ACT = cfg['m_act']
    max_send_frac = cfg['max_send_frac']; name = opp_tracker.name; cat = opp_tracker.category

    envs = [kgo_make('orbit_wars', debug=False) for _ in range(B)]
    py_states = [e.reset(num_agents=2) for e in envs]
    state = stack_env_states([init_state_from_python(
        s[0].get('observation', s[0]).get('planets', []),
        s[0].get('observation', s[0]).get('fleets', []),
        step=0, max_planets=P_MAX, max_fleets=128, batch_size=1) for s in py_states])

    done = [False]*B; traj = []; ep_rew = [0.0]*B; outcomes = ['?']*B
    rm = {'skip': 0, 'adj': 0, 'total': 0}; total_trans = 0
    rf_ours = {}; rf_opp = {}

    for step_idx in range(cfg['max_steps']):
        was_active = np.array([not d for d in done])
        if was_active.sum() == 0: break

        pf = extract_planet_features(state); gf = extract_global_features(state, player=0)
        pe_arr, ge_arr = _encode(ep, pf, gf)
        jax.block_until_ready((pe_arr[0,0,0], ge_arr[0,0]))

        if 'rf' not in rf_ours:
            @jax.jit
            def _rf(_params, _s, _pe, _ge, _k):
                return sample_actions(_params, _s, 0, _k, planet_emb=_pe,
                                      global_emb=_ge, hotfix_aware=True)
            _ = _rf(params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
            jax.block_until_ready(_); rf_ours['rf'] = _rf
        key = jax.random.PRNGKey(hash((rng_key, step_idx, 0)) % (2**31))
        act_raw, tlp, _, info = rf_ours['rf'](params, state, pe_arr, ge_arr, key)
        jax.block_until_ready((act_raw[0,0,0], tlp[0]))

        plists = _state_to_planet_lists(state)
        ps_arr = np.array(state.planets_ships); po = np.array(state.planets_owner)
        adj, hfm = hotfix_decode_for_player(act_raw, info, ps_arr, po, plists,
                                             player=0, max_send_frac=max_send_frac)
        rm['skip'] += hfm['n_skip']; rm['adj'] += hfm['n_adj']; rm['total'] += hfm['n_total']
        our_actions = actions_to_batched(adj, B, M_ACT)

        # Opponent actions
        if cat == 'rule_zoo' and opp_tracker.rule_fn is not None:
            opp_actions = opp_tracker.rule_fn(state, jax.random.PRNGKey(hash((rng_key, step_idx, 1)) % (2**31)))
        elif cat == 'self_pool':
            opp_params = opp_pool_snapshots[np.random.randint(0, len(opp_pool_snapshots))]
            if 'rf' not in rf_opp:
                @jax.jit
                def _rf2(_params, _s, _pe, _ge, _k):
                    return sample_actions(_params, _s, 1, _k, planet_emb=_pe,
                                          global_emb=_ge, hotfix_aware=True)
                _ = _rf2(opp_params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
                jax.block_until_ready(_); rf_opp['rf'] = _rf2
            key_opp = jax.random.PRNGKey(hash((rng_key, step_idx, 1)) % (2**31))
            opp_raw, _, _, opp_info = rf_opp['rf'](opp_params, state, pe_arr, ge_arr, key_opp)
            jax.block_until_ready(opp_raw[0,0,0])
            opp_adj, _ = hotfix_decode_for_player(opp_raw, opp_info, ps_arr, po, plists,
                                                   player=1, max_send_frac=max_send_frac)
            opp_actions = actions_to_batched(opp_adj, B, M_ACT)
        elif name == 'bc_baseline':
            if 'rf' not in rf_opp:
                @jax.jit
                def _rf3(_params, _s, _pe, _ge, _k):
                    return sample_actions(_params, _s, 1, _k, planet_emb=_pe,
                                          global_emb=_ge, hotfix_aware=True)
                _ = _rf3(bc_params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
                jax.block_until_ready(_); rf_opp['rf'] = _rf3
            key_opp = jax.random.PRNGKey(hash((rng_key, step_idx, 1)) % (2**31))
            opp_raw, _, _, opp_info = rf_opp['rf'](bc_params, state, pe_arr, ge_arr, key_opp)
            jax.block_until_ready(opp_raw[0,0,0])
            opp_adj, _ = hotfix_decode_for_player(opp_raw, opp_info, ps_arr, po, plists,
                                                   player=1, max_send_frac=max_send_frac)
            opp_actions = actions_to_batched(opp_adj, B, M_ACT)
        else:
            opp_actions = gen_opp_actions(plists, B, M_ACT, name)

        pre_pid = np.array(state.planets_id); pre_px = np.array(state.planets_x)
        pre_py = np.array(state.planets_y); pre_pships = np.array(state.planets_ships)
        pre_powner = np.array(state.planets_owner); pre_pactive = np.array(state.planets_active)
        pre_pe = np.array(pe_arr); pre_ge = np.array(ge_arr)
        pre_act = np.array(act_raw); pre_frac = np.array(info['frac_idx'])
        pre_tlp = np.array(tlp); pre_amask = np.array(info['active_mask'])
        pre_src = np.array(info['src_idx']); pre_tgt = np.array(info['tgt_idx'])

        state = step_batched(state, our_actions, opp_actions,
                             max_planets=P_MAX, max_fleets=128, max_actions=M_ACT)
        jax.block_until_ready(state.planets_ships)

        done_np = np.array(state.done); winner_np = np.array(state.winner)
        for b in range(B):
            if bool(done_np[b]) and not done[b]:
                done[b] = True; w = int(winner_np[b])
                ep_rew[b] = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
                outcomes[b] = 'W' if w == 0 else ('L' if w == 1 else 'D')

        traj.append({k: v for k, v in [
            ('P', P_MAX), ('player', 0),
            ('planets_id', pre_pid[was_active].copy()),
            ('orig_idx', [int(i) for i in np.where(was_active)[0]]),
            ('pe', pre_pe[was_active].copy()), ('ge', pre_ge[was_active].copy()),
            ('px', pre_px[was_active].copy()), ('py', pre_py[was_active].copy()),
            ('pships', pre_pships[was_active].copy()),
            ('powner', pre_powner[was_active].copy()),
            ('pactive', pre_pactive[was_active].copy()),
            ('actions', pre_act[was_active].copy()),
            ('frac_idx', pre_frac[was_active].copy()),
            ('total_lp', pre_tlp[was_active].copy()),
            ('active_mask', pre_amask[was_active].copy()),
            ('src_idx', pre_src[was_active].copy()),
            ('tgt_idx', pre_tgt[was_active].copy()),
            ('rewards', np.array([ep_rew[i] for i in np.where(was_active)[0]])),
            ('dones', np.array([done[i] for i in np.where(was_active)[0]])),
        ]})
        total_trans += was_active.sum()

    wins = sum(1 for o in outcomes if o == 'W')
    draws = sum(1 for o in outcomes if o == 'D')
    losses = sum(1 for o in outcomes if o == 'L')
    unf = sum(1 for d in done if not d)
    return traj, rm, {'wins': wins, 'draws': draws, 'losses': losses,
                       'unf': unf, 'transitions': total_trans}


# ── Parity + PPO ──
def buffer_parity(params, traj, mode='sample'):
    buf = collections.defaultdict(list)
    for sd in traj: buf[(sd['P'], sd.get('player', 0))].append(sd)
    all_ok = True; results = {}
    for (P, player), pb in sorted(buf.items()):
        total_n = sum(b['actions'].shape[0] for b in pb)
        nc = total_n if mode == 'full' else min(256, total_n)
        pec = []; gec = []; pxc = []; pyc = []; psc = []; poc = []; pac_ = []
        pidc = []; actc = []; frc = []; lpc = []; amc = []; tcc = []; collected = 0
        for b in pb:
            nb = b['actions'].shape[0]; take = min(nb, nc-collected)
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
        st_c = _ms(collected, P, jnp.array(np.concatenate(pxc)), jnp.array(np.concatenate(pyc)),
                   jnp.array(np.concatenate(psc)), jnp.array(np.concatenate(poc)),
                   jnp.array(np.concatenate(pac_)), pids=jnp.array(np.concatenate(pidc)))
        elp = evaluate_actions(params, st_c, player, jnp.array(np.concatenate(actc)),
                               jnp.array(np.concatenate(frc)), pe_c, ge_c,
                               logprob_mask=jnp.array(np.concatenate(amc)),
                               hotfix_aware=True, tgt_idx_stored=jnp.array(np.concatenate(tcc)))
        jax.block_until_ready(elp)
        old = jnp.concatenate(lpc); diff = jnp.abs(old-elp)
        md = float(diff.max()); ad = float(diff.mean())
        flag = '✅' if (md<=5e-4 and ad<=1e-4) else (
            '⚠️' if (md<=1e-3 and ad<=3e-4) else '❌')
        if flag == '❌': all_ok = False
        results[(P,player)] = {'max':md, 'mean':ad, 'flag':flag, 'n':collected}
    return all_ok, results


def ppo_update(params, vp, osp, osv, traj, cfg):
    opt = optax.chain(optax.clip_by_global_norm(cfg['max_grad_norm']), optax.adam(cfg['lr']))
    jc = {}; buf = collections.defaultdict(list)
    for sd in traj: buf[(sd['P'], sd.get('player',0))].append(sd)
    mets = {'policy_loss':0, 'value_loss':0, 'entropy':0, 'approx_kl':0,
            'n_updates':0, 'grad_p':0, 'grad_v':0, 'clip_frac':0,
            'ratio_mean':0, 'ratio_std':0}
    all_ret = []; all_adv = []
    for (P, player), pb in buf.items():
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
        batch = {k: jnp.array(np.concatenate(v)) for k, v in [
            ('pe',pec),('ge',gec),('px',pxc),('py',pyc),('pships',psc),
            ('powner',poc),('pactive',pac_),('planets_id',pidc),
            ('actions',actc),('frac_idx',frc),('old_logp',lpc),
            ('active_mask',amc),('tgt_idx',tcc2),
        ]}
        batch['advantages'] = jnp.array(advs); batch['returns'] = jnp.array(rets)
        kp = (P, player)
        if kp not in jc: jc[kp] = make_ppo_fn(P, player, cfg['clip_eps'], cfg['vf_coef'], cfg['ent_coef'])
        for ms in range(0, Bb, cfg['mb_size']):
            me = min(ms+cfg['mb_size'], Bb); mb = {k: v[ms:me] for k, v in batch.items()}
            (loss, st), (gp, gv) = jc[kp](params, vp, mb)
            jax.block_until_ready((st['policy_loss'], st['value_loss']))
            up, _ = opt.update(gp, osp, params); uv, _ = opt.update(gv, osv, vp)
            params = optax.apply_updates(params, up); vp = optax.apply_updates(vp, uv)
            for mk in ['policy_loss','value_loss','entropy','approx_kl',
                        'clip_frac','ratio_mean','ratio_std']:
                if mk in st: mets[mk] += float(st[mk])
            mets['n_updates'] += 1
            mets['grad_p'] += grad_norm(gp); mets['grad_v'] += grad_norm(gv)
    nu = max(1, mets['n_updates'])
    for k in ['policy_loss','value_loss','entropy','approx_kl','clip_frac',
              'ratio_mean','ratio_std','grad_p','grad_v']:
        mets[k] /= nu
    mets['ret_mean'] = float(np.mean(all_ret)); mets['ret_std'] = float(np.std(all_ret))
    mets['adv_std'] = float(np.std(all_adv))
    return params, vp, osp, osv, mets


# ── Light eval ──
def eval_light(params, ep, bc_params, opp_pool, cfg, n_games=64):
    from kaggle_environments import make as kgo_make
    results = {}
    for oname in ['random', 'active_random', 'bc_baseline']:
        B = min(n_games, cfg['b_env']); P_MAX = cfg['p_max']; M_ACT = cfg['m_act']
        tw = td = tl = tg = 0; tlaunch = 0; rf_ours = {}; rf_opp = {}
        for _ in range((n_games+B-1)//B):
            this_B = min(B, n_games-tg)
            envs = [kgo_make('orbit_wars', debug=False) for _ in range(this_B)]
            state = stack_env_states([init_state_from_python(
                e.reset(num_agents=2)[0].get('observation',{}).get('planets',[]),
                [], step=0, max_planets=P_MAX, max_fleets=128, batch_size=1) for e in envs])
            done = [False]*this_B; outcomes = ['?']*this_B; launches = [0]*this_B
            for _ in range(cfg['max_steps']):
                if all(done): break
                pf = extract_planet_features(state); gf = extract_global_features(state, 0)
                pe_arr, ge_arr = _encode(ep, pf, gf)
                jax.block_until_ready((pe_arr[0,0,0], ge_arr[0,0]))
                if 'rf' not in rf_ours:
                    @jax.jit
                    def _rf(_p,_s,_pe,_ge,_k):
                        return sample_actions(_p,_s,0,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
                    _ = _rf(params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
                    jax.block_until_ready(_); rf_ours['rf'] = _rf
                act_raw, _, _, info = rf_ours['rf'](params, state, pe_arr, ge_arr,
                    jax.random.PRNGKey(abs(hash(len(done)))%(2**31)))
                jax.block_until_ready(act_raw[0,0,0])
                plists = _state_to_planet_lists(state)
                ps_arr = np.array(state.planets_ships); po = np.array(state.planets_owner)
                adj, _ = hotfix_decode_for_player(act_raw, info, ps_arr, po, plists,
                                                   player=0, max_send_frac=cfg['max_send_frac'])
                for b in range(this_B):
                    if adj[b]: launches[b] += len(adj[b])
                if oname == 'bc_baseline':
                    if 'rf' not in rf_opp:
                        @jax.jit
                        def _rf2(_p,_s,_pe,_ge,_k):
                            return sample_actions(_p,_s,1,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
                        _ = _rf2(bc_params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
                        jax.block_until_ready(_); rf_opp['rf'] = _rf2
                    opp_raw, _, _, oi = rf_opp['rf'](bc_params, state, pe_arr, ge_arr,
                        jax.random.PRNGKey(abs(hash(len(done)+1))%(2**31)))
                    jax.block_until_ready(opp_raw[0,0,0])
                    opp_adj, _ = hotfix_decode_for_player(opp_raw, oi, ps_arr, po, plists,
                                                           player=1, max_send_frac=cfg['max_send_frac'])
                    opp_actions = actions_to_batched(opp_adj, this_B, M_ACT)
                else:
                    opp_actions = gen_opp_actions(plists, this_B, M_ACT,
                        'active_random' if oname=='active_random' else 'random_jax')
                state = step_batched(state, actions_to_batched(adj, this_B, M_ACT), opp_actions,
                                     max_planets=P_MAX, max_fleets=128, max_actions=M_ACT)
                jax.block_until_ready(state.planets_ships)
                dn = np.array(state.done); wn = np.array(state.winner)
                for b in range(this_B):
                    if bool(dn[b]) and not done[b]:
                        done[b] = True; w = int(wn[b])
                        outcomes[b] = 'W' if w==0 else ('L' if w==1 else 'D')
            for b in range(this_B):
                if outcomes[b]=='W': tw+=1
                elif outcomes[b]=='D': td+=1
                elif outcomes[b]=='L': tl+=1
            tlaunch += sum(launches); tg += this_B
        results[oname] = {'wr': tw/max(1,tg)*100, 'wins':tw, 'draws':td, 'losses':tl,
                           'avg_launches': tlaunch/max(1,tg)}
    return results


class Logger:
    def __init__(self, path):
        self.path = path; os.makedirs(os.path.dirname(path), exist_ok=True)
    def log(self, msg):
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        line = f"[{ts}] {msg}"; print(line, flush=True)
        with open(self.path, 'a') as f: f.write(line+'\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-tag', required=True)
    p.add_argument('--total-steps', type=int, default=300000)
    p.add_argument('--init-ckpt', default=E1_BEST)
    p.add_argument('--freeze-every', type=int, default=3)
    p.add_argument('--pool-size', type=int, default=5)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--ent-coef', type=float, default=0.005)
    p.add_argument('--b-env', type=int, default=64)
    p.add_argument('--eval-every', type=int, default=50000)
    p.add_argument('--eval-games', type=int, default=64)
    p.add_argument('--save-every', type=int, default=50000)
    args = p.parse_args()

    cfg = {
        'b_env': args.b_env, 'p_max': P_MAX, 'm': M, 'm_act': M_ACT,
        'max_steps': 512, 'mb_size': 64, 'lr': args.lr,
        'clip_eps': 0.1, 'ent_coef': args.ent_coef, 'vf_coef': 0.5,
        'max_grad_norm': 0.5, 'max_send_frac': 1.0, 'ppo_epochs': 1,
    }

    RUN_DIR = f'{_ROOT}/runs/phase54_{args.run_tag}'
    CKPT_DIR = f'{RUN_DIR}/checkpoints'; os.makedirs(CKPT_DIR, exist_ok=True)
    log = Logger(f'{RUN_DIR}/train.log')

    log.log(f"=== Phase 54 Rule-Augmented Adaptive League: {args.run_tag} ===")
    log.log(f"init={args.init_ckpt} total_steps={args.total_steps}")
    log.log(f"category_quota: {CATEGORY_QUOTA}")
    log.log(f"rule_opponents: {RULE_NAMES}")
    log.log(f"lr={args.lr} ent_coef={args.ent_coef}")

    # ── Pre-compile rule opponents ──
    log.log("Pre-compiling rule opponents...")
    rule_fns = {}
    for name in RULE_NAMES:
        rule_fns[name] = get_jit_opponent_fn(name, player=1, num_slots=M_ACT)
        log.log(f"  {name}: compiled OK")

    # ── Init model ──
    t0 = time.perf_counter()
    with open(args.init_ckpt, 'rb') as f:
        data = pickle.load(f)
    params = data['params'] if isinstance(data, dict) and 'params' in data else data
    with open(INIT_CKPT, 'rb') as f: bc_params = pickle.load(f)
    vp = init_value_params(jax.random.PRNGKey(123))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    opt = optax.chain(optax.clip_by_global_norm(cfg['max_grad_norm']), optax.adam(cfg['lr']))
    osp = opt.init(params); osv = opt.init(vp)
    rng_state = np.random.RandomState(42); rng_key = 42
    total_env_steps = 0; update_count = 0

    # ── Self-play pool ──
    opp_pool_snapshots = [bc_params]
    if isinstance(data, dict) and 'pool' in data:
        for snap in data['pool']:
            if snap is not None and snap is not bc_params:
                opp_pool_snapshots.append(snap)
    opp_pool_snapshots = opp_pool_snapshots[-args.pool_size:]
    log.log(f"Self-play pool: {len(opp_pool_snapshots)} snapshots loaded")

    # ── Adaptive opponent trackers ──
    trackers = {}
    # Rule zoo
    for name in RULE_NAMES:
        trackers[name] = OppTracker(name=name, category='rule_zoo',
                                     rule_fn=rule_fns[name], min_w=0.04, max_w=0.35)
    # Core
    trackers['active_random'] = OppTracker(name='active_random', category='core',
                                            min_w=0.08, max_w=0.40)
    trackers['random_jax'] = OppTracker(name='random_jax', category='core',
                                         min_w=0.03, max_w=0.12)
    trackers['bc_baseline'] = OppTracker(name='bc_baseline', category='core',
                                          min_w=0.03, max_w=0.15)
    # Self pool (one entry that delegates to snapshots)
    trackers['self_pool'] = OppTracker(name='self_pool', category='self_pool',
                                        min_w=0.08, max_w=0.40)

    # ── Training loop ──
    best_wr = {}; best_ckpts = {}; eval_history = []

    while total_env_steps < args.total_steps:
        update_count += 1; rng_key += 1

        # ── Freeze snapshot ──
        if update_count > 1 and update_count % args.freeze_every == 0:
            frozen = pickle.loads(pickle.dumps(params))
            opp_pool_snapshots.append(frozen)
            if len(opp_pool_snapshots) > args.pool_size:
                opp_pool_snapshots = opp_pool_snapshots[-args.pool_size:]
            log.log(f"Froze snapshot (pool={len(opp_pool_snapshots)})")

        # ── Sample opponent with category quota ──
        # Step 1: pick category
        cats = list(CATEGORY_QUOTA.keys()); cat_probs = list(CATEGORY_QUOTA.values())
        cat = cats[rng_state.choice(len(cats), p=cat_probs)]

        # Step 2: within category, sample adaptively
        cat_trackers = [(n, t) for n, t in trackers.items() if t.category == cat]
        if not cat_trackers:
            cat_trackers = [(n, t) for n, t in trackers.items()]  # fallback

        # Compute adaptive weights within category
        for _, t in cat_trackers:
            t.compute_weight(total_env_steps, args.eval_every, target_wr=0.55)
        cat_weights = [t.current_w for _, t in cat_trackers]
        total_w = sum(cat_weights)
        cat_probs_inner = [w/total_w for w in cat_weights] if total_w > 0 else None
        chosen_idx = rng_state.choice(len(cat_trackers), p=cat_probs_inner)
        chosen_name, chosen_tracker = cat_trackers[chosen_idx]
        chosen_tracker.times_played += 1
        chosen_tracker.last_played_step = total_env_steps

        # ── Rollout ──
        t_roll = time.perf_counter()
        traj, rm, outcomes = run_rollout(params, ep, chosen_tracker,
                                          opp_pool_snapshots, bc_params, cfg, rng_key, rng_state)
        dt_roll = time.perf_counter() - t_roll
        tr = outcomes['transitions']; total_env_steps += tr
        adj_rate = rm['adj']/max(1,rm['total'])*100
        log.log(f"Rollout {update_count} [{chosen_name}] cat={cat} w={chosen_tracker.current_w:.4f}: "
                f"{tr} trans {dt_roll:.1f}s ({tr/dt_roll:.1f}sps) "
                f"W={outcomes['wins']} L={outcomes['losses']} D={outcomes['draws']} "
                f"skip={rm['skip']} adj={rm['adj']}/{rm['total']} ({adj_rate:.1f}%)")

        # Parity
        ok, results = buffer_parity(params, traj, 'sample')
        for k, r in results.items():
            log.log(f"  Parity P={k[0]} p{k[1]}: max={r['max']:.2e} {r['flag']}")

        # PPO
        try:
            params, vp, osp, osv, pm = ppo_update(params, vp, osp, osv, traj, cfg)
        except Exception as e:
            log.log(f"  ❌ PPO crash: {e}"); raise

        kl_ok = not math.isnan(pm['approx_kl']) and abs(pm['approx_kl']) < 0.05
        for n, g in [
            ('skip<5', rm['skip']<5), ('unf==0', outcomes['unf']==0),
            ('no_NaN', not(math.isnan(pm['policy_loss']) or math.isnan(pm['value_loss']))),
            ('KL<0.05', kl_ok), ('entropy>0', pm['entropy']>0),
        ]:
            if not g: log.log(f"  ❌ GATE FAIL: {n}")
        if not all([rm['skip']<5, outcomes['unf']==0, kl_ok, pm['entropy']>0]):
            log.log("❌❌❌ STOPPING ❌❌❌"); break

        log.log(f"=== Step {total_env_steps} ===")
        log.log(f"  PPO: pl={pm['policy_loss']:.4f} vl={pm['value_loss']:.4f} "
                f"ent={pm['entropy']:.4f} kl={pm['approx_kl']:.4f} "
                f"clip={pm['clip_frac']:.4f} ratio={pm['ratio_mean']:.4f}±{pm['ratio_std']:.4f}")

        # ── Eval ──
        if total_env_steps % args.eval_every < tr or total_env_steps >= args.total_steps:
            log.log("--- Light Eval ---")
            ev = eval_light(params, ep, bc_params, opp_pool_snapshots, cfg, args.eval_games)
            ev_wrs = {}
            for oname, r in ev.items():
                log.log(f"  Eval vs {oname:15s}: WR={r['wr']:5.1f}% "
                        f"W={r['wins']:2d} D={r['draws']:2d} L={r['losses']:2d}")
                ev_wrs[oname] = r['wr']
                # Update tracker EMA
                tracker_name = 'bc_baseline' if oname == 'bc_baseline' else oname
                if tracker_name in trackers:
                    trackers[tracker_name].update_ema(r['wr'], decay=0.75)

            avg_wr = np.mean(list(ev_wrs.values())); worst_wr = min(ev_wrs.values())
            log.log(f"  avg_WR={avg_wr:.1f}% worst_WR={worst_wr:.1f}%")

            # Weight table
            log.log(f"  Opponent weights:")
            for n, t in sorted(trackers.items()):
                log.log(f"    {n:<25s} cat={t.category:<10s} ema={t.ema_wr*100:5.1f}% "
                        f"w={t.current_w:.4f} played={t.times_played}")

            # Best checkpoints
            for oname, wr in ev_wrs.items():
                ck = oname.replace('_baseline','')
                if wr > best_wr.get(ck, 0):
                    best_wr[ck] = wr; best_ckpts[ck] = (total_env_steps, wr)
                    with open(f'{CKPT_DIR}/best_{ck}.pkl', 'wb') as f:
                        pickle.dump({'params': params, 'pool': opp_pool_snapshots}, f)
                    log.log(f"  🏆 best_{ck}: {wr:.1f}% @ {total_env_steps}")
            if avg_wr > best_wr.get('avg', 0):
                best_wr['avg'] = avg_wr; best_ckpts['avg'] = (total_env_steps, avg_wr)
                with open(f'{CKPT_DIR}/best_avg.pkl', 'wb') as f:
                    pickle.dump({'params': params, 'pool': opp_pool_snapshots}, f)
            if worst_wr > best_wr.get('worst', 0):
                best_wr['worst'] = worst_wr; best_ckpts['worst'] = (total_env_steps, worst_wr)
                with open(f'{CKPT_DIR}/best_worst.pkl', 'wb') as f:
                    pickle.dump({'params': params, 'pool': opp_pool_snapshots}, f)

            # Early stop
            eval_history.append((total_env_steps, avg_wr, worst_wr, ev_wrs.get('active_random',0)))
            if len(eval_history) >= 4:
                l3w = [e[2] for e in eval_history[-3:]]
                l3a = [e[3] for e in eval_history[-3:]]
                if (l3w[0]-l3w[-1] > 15) or (all(l3a[i]>l3a[i+1] for i in range(2)) and l3a[-1]<70):
                    log.log(f"⏸️  EARLY STOP: worst={l3w} ar={l3a}")
                    break

        if total_env_steps % args.save_every < tr or total_env_steps >= args.total_steps:
            ckpt_path = f'{CKPT_DIR}/ckpt_{total_env_steps:07d}.pkl'
            with open(ckpt_path, 'wb') as f:
                pickle.dump({'params': params, 'pool': opp_pool_snapshots}, f)
            log.log(f"Saved: {ckpt_path}")

    # Final
    dt_total = time.perf_counter() - t0
    log.log(f"=== DONE: {total_env_steps} steps in {dt_total:.0f}s "
            f"({total_env_steps/dt_total:.1f} e2e_sps) ===")
    ev = eval_light(params, ep, bc_params, opp_pool_snapshots, cfg, args.eval_games)
    for oname, r in ev.items():
        log.log(f"  Final vs {oname:15s}: WR={r['wr']:5.1f}%")
    log.log("=== Best ===")
    for n in sorted(best_ckpts): log.log(f"  best_{n}: {best_wr[n]:.1f}% @ {best_ckpts[n][0]}")


if __name__ == '__main__':
    main()
