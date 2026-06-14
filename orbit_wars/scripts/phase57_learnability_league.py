#!/usr/bin/env python3
"""Phase 57: Learnability-based opponent curriculum (PFSP-style).

WR bands:
  <15%:    eval-only (too hard, zero signal)
  15-35%:  boss — low freq (max 5% of training)
  35-75%:  learnable — active training (main pool)
  75-90%:  regression — low freq (prevent forgetting)
  >90%:    retired — recall only (periodic check)

Weight: w = exp(-((ema_wr - 0.55)^2) / (2*sigma^2)) + recall + floor
Only learnable-band opponents are sampled for active training.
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
from src.jax_rl.rule_opponents import get_jit_opponent_fn

INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
P54B_BEST = f'{_ROOT}/runs/phase54b_rb_e1/checkpoints/best_rule_avg.pkl'
P_MAX, M, M_ACT = 48, 10, 16

RULE_NAMES = [
    'greedy_expand_hard', 'growth_hunter_hard', 'balanced_expert_hard',
    'community_tactical_expand_hard', 'community_snipe_hard',
    'community_defense_counter_hard', 'community_commitment_aware_hard',
    'community_balanced_v2_hard', 'community_pressure_v2_hard',
    'community_snipe_aggressive', 'community_snipe_multisource',
    'balanced_expert_aggressive', 'pressure_rush_hard_v2',
    'defense_counter_aggressive', 'tactical_expand_fast',
    'commitment_aware_less_conservative',
]


def tier_from_wr(wr):
    if wr < 0.15: return 'eval_only'
    elif wr < 0.35: return 'boss'
    elif wr < 0.75: return 'learnable'
    elif wr < 0.90: return 'regression'
    else: return 'retired'


TIER_MAX_WEIGHT = {'eval_only': 0.0, 'boss': 0.08, 'learnable': 0.30,
                    'regression': 0.12, 'retired': 0.05}
TIER_FLOOR = {'eval_only': 0.0, 'boss': 0.01, 'learnable': 0.03,
               'regression': 0.02, 'retired': 0.01}
SIGMA = 0.18
TARGET_WR = 0.55


@dataclasses.dataclass
class Opp:
    name: str; cat: str; rule_fn: object = None
    ema_wr: float = 0.50; recent_wr: float = 0.50
    tier: str = 'learnable'; weight: float = 0.10
    times_played: int = 0; last_played: int = 0
    min_w: float = 0.005; max_w: float = 0.30

    def update_ema(self, wr_pct, decay=0.75):
        self.recent_wr = wr_pct / 100.0
        self.ema_wr = decay * self.ema_wr + (1 - decay) * self.recent_wr
        self.tier = tier_from_wr(self.ema_wr)
        self.max_w = TIER_MAX_WEIGHT[self.tier]

    def compute_weight(self, step, eval_every):
        # Gaussian centered at target
        g = math.exp(-((self.ema_wr - TARGET_WR)**2) / (2 * SIGMA**2))
        # Recall bonus
        periods = (step - self.last_played) / max(1, eval_every) if self.last_played > 0 else 0
        recall = min(0.30, 0.06 * periods)
        raw = TIER_FLOOR[self.tier] + g + recall
        self.weight = max(self.min_w, min(raw, self.max_w))
        return self.weight


# ── Helpers ──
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
        comet_planet_ids=jnp.zeros((Bv,0,4,0), jnp.int32),
        comet_path_x=jnp.zeros((Bv,0,4,0), jnp.float32),
        comet_path_y=jnp.zeros((Bv,0,4,0), jnp.float32),
        comet_path_len=jnp.zeros((Bv,0), jnp.int32), comet_ships=jnp.zeros((Bv,0), jnp.float32),
        comet_spawn_step=jnp.zeros((Bv,0), jnp.int32), comet_path_index=jnp.zeros((Bv,0), jnp.int32),
        fleets_id=jnp.full((Bv,1), -1, jnp.int32), fleets_owner=jnp.full((Bv,1), -1, jnp.int32),
        fleets_x=jnp.zeros((Bv,1), jnp.float32), fleets_y=jnp.zeros((Bv,1), jnp.float32),
        fleets_angle=jnp.zeros((Bv,1), jnp.float32), fleets_ships=jnp.zeros((Bv,1), jnp.float32),
        fleets_from_planet=jnp.zeros((Bv,1), jnp.int32), fleets_active=jnp.zeros((Bv,1), bool),
        step=jnp.zeros((Bv,), jnp.int32), done=jnp.zeros((Bv,), bool),
        winner=jnp.zeros((Bv,), jnp.int32), next_fleet_id=jnp.zeros((Bv,), jnp.int32),
        angular_velocity=jnp.full((Bv,), 0.035, jnp.float32),
        max_ship_speed=jnp.full((Bv,), 10.0, jnp.float32),
        episode_steps=jnp.full((Bv,), 300, jnp.int32))

def hotfix_decode(actions_jax, info, ps, pown, planets_lists, player=0, mf=1.0):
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
                shp = min(shp, math.floor(bgt[si] * mf))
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
        cand = ([p for p in planets_b if p[1] == 1 and p[5] >= 1] if 'active' in opp_type
                else [p for p in planets_b if p[5] >= 1])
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
             'adv_std': jnp.std(batch['advantages'])}
        return pl + vf_coef*vl - ent_coef*ent, s
    return jax.jit(jax.value_and_grad(loss_fn, argnums=(0,1), has_aux=True))


# ── Rollout ──
def run_rollout(params, ep, opp, opp_pool, bc_params, cfg, rng_key):
    from kaggle_environments import make as kgo_make
    B = cfg['b_env']; P_MAX = cfg['p_max']; M_ACT = cfg['m_act']; mf = cfg['max_send_frac']
    name = opp.name; cat = opp.cat

    envs = [kgo_make('orbit_wars', debug=False) for _ in range(B)]
    py_states = [e.reset(num_agents=2) for e in envs]
    state = stack_env_states([init_state_from_python(
        s[0].get('observation',{}).get('planets',[]), [],
        step=0,
        angular_velocity=s[0].get('observation',{}).get('angular_velocity', 0.035),
        episode_seed=(getattr(e, 'info', None) or {}).get('seed', 0) or 0,
        initial_planets_list=getattr(s[0].get('observation',{}), 'initial_planets',
                                     s[0].get('observation',{}).get('planets',[])),
        max_planets=P_MAX, max_fleets=128, batch_size=1) for s, e in zip(py_states, envs)])

    done = [False]*B; traj = []; ep_rew = [0.0]*B; outcomes = ['?']*B
    rm = {'skip':0, 'adj':0, 'total':0}; total_trans = 0; rf_o = {}; rf_p = {}

    for si in range(cfg['max_steps']):
        wa = np.array([not d for d in done])
        if wa.sum() == 0: break
        pf = extract_planet_features(state); gf = extract_global_features(state, 0)
        pe_arr, ge_arr = _encode(ep, pf, gf)
        jax.block_until_ready((pe_arr[0,0,0], ge_arr[0,0]))

        if 'rf' not in rf_o:
            @jax.jit
            def _rf(_p,_s,_pe,_ge,_k):
                return sample_actions(_p,_s,0,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
            _ = _rf(params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
            jax.block_until_ready(_); rf_o['rf'] = _rf
        key = jax.random.PRNGKey(hash((rng_key, si, 0))%(2**31))
        act_raw, tlp, _, info = rf_o['rf'](params, state, pe_arr, ge_arr, key)
        jax.block_until_ready((act_raw[0,0,0], tlp[0]))

        plists = _state_to_planet_lists(state)
        ps_arr = np.array(state.planets_ships); po = np.array(state.planets_owner)
        adj, hfm = hotfix_decode(act_raw, info, ps_arr, po, plists, player=0, mf=mf)
        rm['skip'] += hfm['n_skip']; rm['adj'] += hfm['n_adj']; rm['total'] += hfm['n_total']
        our_act = actions_to_batched(adj, B, M_ACT)

        # Opponent
        if cat == 'rule_zoo' and opp.rule_fn is not None:
            opp_act = opp.rule_fn(state, jax.random.PRNGKey(hash((rng_key,si,1))%(2**31)))
        elif cat in ('self_pool', 'bc'):
            opp_p = opp_pool[np.random.randint(0,len(opp_pool))] if cat == 'self_pool' else bc_params
            if 'rf' not in rf_p:
                @jax.jit
                def _rf2(_p,_s,_pe,_ge,_k):
                    return sample_actions(_p,_s,1,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
                _ = _rf2(opp_p, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
                jax.block_until_ready(_); rf_p['rf'] = _rf2
            ko = jax.random.PRNGKey(hash((rng_key,si,1))%(2**31))
            opp_raw, _, _, oi = rf_p['rf'](opp_p, state, pe_arr, ge_arr, ko)
            jax.block_until_ready(opp_raw[0,0,0])
            opp_adj, _ = hotfix_decode(opp_raw, oi, ps_arr, po, plists, player=1, mf=mf)
            opp_act = actions_to_batched(opp_adj, B, M_ACT)
        else:
            opp_act = gen_opp_actions(plists, B, M_ACT, name)

        pre = {k: np.array(v) for k, v in [
            ('pid', state.planets_id), ('px', state.planets_x), ('py', state.planets_y),
            ('ps', state.planets_ships), ('po', state.planets_owner), ('pa', state.planets_active),
            ('pe', pe_arr), ('ge', ge_arr), ('act', act_raw), ('frac', info['frac_idx']),
            ('tlp', tlp), ('amask', info['active_mask']), ('src', info['src_idx']),
            ('tgt', info['tgt_idx'])]}

        state = step_batched(state, our_act, opp_act,
                             max_planets=P_MAX, max_fleets=128, max_actions=M_ACT)
        jax.block_until_ready(state.planets_ships)

        dn = np.array(state.done); wn = np.array(state.winner)
        for b in range(B):
            if bool(dn[b]) and not done[b]:
                done[b] = True; w = int(wn[b])
                ep_rew[b] = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
                outcomes[b] = 'W' if w == 0 else ('L' if w == 1 else 'D')

        traj.append({'P': P_MAX, 'player': 0,
            'planets_id': pre['pid'][wa].copy(),
            'pe': pre['pe'][wa].copy(), 'ge': pre['ge'][wa].copy(),
            'px': pre['px'][wa].copy(), 'py': pre['py'][wa].copy(),
            'pships': pre['ps'][wa].copy(), 'powner': pre['po'][wa].copy(),
            'pactive': pre['pa'][wa].copy(), 'actions': pre['act'][wa].copy(),
            'frac_idx': pre['frac'][wa].copy(), 'total_lp': pre['tlp'][wa].copy(),
            'active_mask': pre['amask'][wa].copy(), 'src_idx': pre['src'][wa].copy(),
            'tgt_idx': pre['tgt'][wa].copy(),
            'rewards': np.array([ep_rew[i] for i in np.where(wa)[0]]),
            'dones': np.array([done[i] for i in np.where(wa)[0]])})
        total_trans += wa.sum()

    wins = sum(1 for o in outcomes if o == 'W')
    draws = sum(1 for o in outcomes if o == 'D')
    losses = sum(1 for o in outcomes if o == 'L')
    unf = sum(1 for d in done if not d)
    return traj, rm, {'wins': wins, 'draws': draws, 'losses': losses,
                       'unf': unf, 'transitions': total_trans}


# ── Parity + PPO ──
def buffer_parity(params, traj):
    buf = collections.defaultdict(list)
    for sd in traj: buf[(sd['P'], sd.get('player',0))].append(sd)
    all_ok = True; results = {}
    for (P, player), pb in sorted(buf.items()):
        tn = sum(b['actions'].shape[0] for b in pb); nc = min(256, tn)
        pec,gec,pxc,pyc,psc,poc,pac,pidc,actc,frc,lpc,amc,tcc = [],[],[],[],[],[],[],[],[],[],[],[],[]
        collected = 0
        for b in pb:
            nb = b['actions'].shape[0]; take = min(nb, nc-collected)
            if take <= 0: break
            pec.append(b['pe'][:take]); gec.append(b['ge'][:take])
            pxc.append(b['px'][:take]); pyc.append(b['py'][:take])
            psc.append(b['pships'][:take]); poc.append(b['powner'][:take])
            pac.append(b['pactive'][:take]); pidc.append(b['planets_id'][:take])
            actc.append(b['actions'][:take]); frc.append(b['frac_idx'][:take])
            lpc.append(b['total_lp'][:take]); amc.append(b['active_mask'][:take])
            tcc.append(b['tgt_idx'][:take]); collected += take
        if collected == 0: continue
        st_c = _ms(collected, P, jnp.array(np.concatenate(pxc)), jnp.array(np.concatenate(pyc)),
                   jnp.array(np.concatenate(psc)), jnp.array(np.concatenate(poc)),
                   jnp.array(np.concatenate(pac)), pids=jnp.array(np.concatenate(pidc)))
        elp = evaluate_actions(params, st_c, player, jnp.array(np.concatenate(actc)),
                               jnp.array(np.concatenate(frc)), jnp.array(np.concatenate(pec)),
                               jnp.array(np.concatenate(gec)), logprob_mask=jnp.array(np.concatenate(amc)),
                               hotfix_aware=True, tgt_idx_stored=jnp.array(np.concatenate(tcc)))
        jax.block_until_ready(elp)
        old = jnp.concatenate(lpc); diff = jnp.abs(old-elp)
        md = float(diff.max()); ad = float(diff.mean())
        flag = '✅' if (md<=5e-4 and ad<=1e-4) else ('⚠️' if (md<=1e-3 and ad<=3e-4) else '❌')
        if flag == '❌': all_ok = False
        results[(P,player)] = {'max':md, 'flag':flag}
    return all_ok, results


def ppo_update(params, vp, osp, osv, traj, cfg):
    opt = optax.chain(optax.clip_by_global_norm(cfg['max_grad_norm']), optax.adam(cfg['lr']))
    jc = {}; buf = collections.defaultdict(list)
    for sd in traj: buf[(sd['P'], sd.get('player',0))].append(sd)
    mets = {k:0 for k in ['policy_loss','value_loss','entropy','approx_kl','n_updates',
                            'grad_p','grad_v','clip_frac','ratio_mean','ratio_std']}
    all_ret = []; all_adv = []
    for (P, player), pb in buf.items():
        if len(pb) < 2: continue
        pec,gec,pxc,pyc,psc,poc,pac,pidc,actc,frc,lpc,amc,rwc,tcc = [],[],[],[],[],[],[],[],[],[],[],[],[],[]
        for b in pb:
            nb = b['actions'].shape[0]
            pec.append(b['pe'][:nb]); gec.append(b['ge'][:nb])
            pxc.append(b['px'][:nb]); pyc.append(b['py'][:nb])
            psc.append(b['pships'][:nb]); poc.append(b['powner'][:nb])
            pac.append(b['pactive'][:nb]); pidc.append(b['planets_id'][:nb])
            actc.append(b['actions']); frc.append(b['frac_idx'])
            lpc.append(b['total_lp']); amc.append(b['active_mask'])
            rwc.append(b['rewards'][:nb]); tcc.append(b['tgt_idx'][:nb])
        rets = np.concatenate(rwc); advs = rets - rets.mean()
        all_ret.extend(rets); all_adv.extend(advs)
        Bb = sum(x.shape[0] for x in actc)
        batch = {k: jnp.array(np.concatenate(v)) for k, v in [
            ('pe',pec),('ge',gec),('px',pxc),('py',pyc),('pships',psc),('powner',poc),
            ('pactive',pac),('planets_id',pidc),('actions',actc),('frac_idx',frc),
            ('old_logp',lpc),('active_mask',amc),('tgt_idx',tcc)]}
        batch['advantages'] = jnp.array(advs); batch['returns'] = jnp.array(rets)
        kp = (P, player)
        if kp not in jc: jc[kp] = make_ppo_fn(P, player, cfg['clip_eps'], cfg['vf_coef'], cfg['ent_coef'])
        for ms in range(0, Bb, cfg['mb_size']):
            me = min(ms+cfg['mb_size'], Bb); mb = {k: v[ms:me] for k, v in batch.items()}
            (loss, st), (gp, gv) = jc[kp](params, vp, mb)
            jax.block_until_ready((st['policy_loss'], st['value_loss']))
            up, _ = opt.update(gp, osp, params); uv, _ = opt.update(gv, osv, vp)
            params = optax.apply_updates(params, up); vp = optax.apply_updates(vp, uv)
            for mk in ['policy_loss','value_loss','entropy','approx_kl','clip_frac','ratio_mean','ratio_std']:
                if mk in st: mets[mk] += float(st[mk])
            mets['n_updates'] += 1
            mets['grad_p'] += grad_norm(gp); mets['grad_v'] += grad_norm(gv)
    nu = max(1, mets['n_updates'])
    for k in ['policy_loss','value_loss','entropy','approx_kl','clip_frac','ratio_mean','ratio_std','grad_p','grad_v']:
        mets[k] /= nu
    mets['ret_mean'] = float(np.mean(all_ret)); mets['ret_std'] = float(np.std(all_ret))
    mets['adv_std'] = float(np.std(all_adv))
    return params, vp, osp, osv, mets


def _expand_policy_params(p_256, h_old, h_new, key):
    """Expand policy params from hidden_size=h_old to h_new."""
    import jax.random as jr
    p_new = {}
    for mlp_name in ['pair_mlp', 'fraction_mlp', 'stop_head']:
        m = p_256[mlp_name]
        m_new = {}
        for wk in m:
            w = np.array(m[wk])
            old_h_dim = 1 if w.ndim == 1 else (0 if w.shape[0] == h_old else None)
            # Determine which axes to expand based on old shape
            if w.ndim == 2:
                in_dim, out_dim = w.shape
                expand_in = (in_dim == h_old)
                expand_out = (out_dim == h_old)
                if expand_in and expand_out:
                    # [h_old, h_old] → [h_new, h_new]
                    extra_r = np.random.randn(in_dim, h_new - h_old).astype(np.float32) * 0.01
                    extra_b = np.random.randn(h_new - h_old, h_new).astype(np.float32) * 0.01
                    top = np.concatenate([w, extra_r], axis=1)
                    m_new[wk] = np.concatenate([top, extra_b], axis=0)
                elif expand_out:
                    # [in_dim, h_old] → [in_dim, h_new]
                    extra = np.random.randn(in_dim, h_new - h_old).astype(np.float32) * 0.01
                    m_new[wk] = np.concatenate([w, extra], axis=1)
                elif expand_in:
                    # [h_old, out_dim] → [h_new, out_dim]
                    extra = np.random.randn(h_new - h_old, out_dim).astype(np.float32) * 0.01
                    m_new[wk] = np.concatenate([w, extra], axis=0)
                else:
                    m_new[wk] = w  # not a hidden-size dim
            elif w.ndim == 1 and w.shape[0] == h_old:
                # bias [h_old] → [h_new]
                extra = np.random.randn(h_new - h_old).astype(np.float32) * 0.01
                m_new[wk] = np.concatenate([w, extra])
            else:
                m_new[wk] = w
        p_new[mlp_name] = m_new
    se = np.array(p_256['step_emb'])
    extra_se = np.random.randn(12, h_new - h_old).astype(np.float32) * 0.01
    p_new['step_emb'] = np.concatenate([se, extra_se], axis=1)
    p_new['num_slots'] = p_256.get('num_slots', 1)
    return p_new


# ── Light eval ──
def eval_opponent(params, ep, opp_name, opp_config, cfg, n_games=64):
    from kaggle_environments import make as kgo_make
    B = min(n_games, cfg['b_env']); P_MAX = cfg['p_max']; M_ACT = cfg['m_act']
    mf = cfg['max_send_frac']
    tw = td = tl = tg = 0; tlaunch = 0; rf_o = {}; rf_p = {}
    for _ in range((n_games+B-1)//B):
        this_B = min(B, n_games-tg)
        envs = [kgo_make('orbit_wars', debug=False) for _ in range(this_B)]
        py_states = [e.reset(num_agents=2) for e in envs]
        state = stack_env_states([init_state_from_python(
            s[0].get('observation',{}).get('planets',[]), [], step=0,
            angular_velocity=s[0].get('observation',{}).get('angular_velocity', 0.035),
            episode_seed=(getattr(e, 'info', None) or {}).get('seed', 0) or 0,
            initial_planets_list=getattr(s[0].get('observation',{}), 'initial_planets',
                                         s[0].get('observation',{}).get('planets',[])),
            max_planets=P_MAX, max_fleets=128, batch_size=1) for s, e in zip(py_states, envs)])
        done = [False]*this_B; outcomes = ['?']*this_B; launches = [0]*this_B
        for _ in range(cfg['max_steps']):
            if all(done): break
            pf = extract_planet_features(state); gf = extract_global_features(state, 0)
            pe_arr, ge_arr = _encode(ep, pf, gf)
            jax.block_until_ready((pe_arr[0,0,0], ge_arr[0,0]))
            if 'rf' not in rf_o:
                @jax.jit
                def _rf(_p,_s,_pe,_ge,_k):
                    return sample_actions(_p,_s,0,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
                _ = _rf(params, state, pe_arr, ge_arr, jax.random.PRNGKey(0))
                jax.block_until_ready(_); rf_o['rf'] = _rf
            act_raw, _, _, info = rf_o['rf'](params, state, pe_arr, ge_arr,
                jax.random.PRNGKey(abs(hash(len(done)))%(2**31)))
            jax.block_until_ready(act_raw[0,0,0])
            plists = _state_to_planet_lists(state)
            ps_arr = np.array(state.planets_ships); po = np.array(state.planets_owner)
            adj, _ = hotfix_decode(act_raw, info, ps_arr, po, plists, player=0, mf=mf)
            for b in range(this_B):
                if adj[b]: launches[b] += len(adj[b])
            if opp_config.get('is_rule'):
                opp_act = opp_config['fn'](state, jax.random.PRNGKey(abs(hash(len(done)+1))%(2**31)))
            elif opp_name == 'bc_baseline':
                if 'rf' not in rf_p:
                    @jax.jit
                    def _rf2(_p,_s,_pe,_ge,_k):
                        return sample_actions(_p,_s,1,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
                    _ = _rf2(opp_config['params'], state, pe_arr, ge_arr, jax.random.PRNGKey(0))
                    jax.block_until_ready(_); rf_p['rf'] = _rf2
                opp_raw, _, _, oi = rf_p['rf'](opp_config['params'], state, pe_arr, ge_arr,
                    jax.random.PRNGKey(abs(hash(len(done)+1))%(2**31)))
                jax.block_until_ready(opp_raw[0,0,0])
                opp_adj, _ = hotfix_decode(opp_raw, oi, ps_arr, po, plists, player=1, mf=mf)
                opp_act = actions_to_batched(opp_adj, this_B, M_ACT)
            else:
                opp_act = gen_opp_actions(plists, this_B, M_ACT, opp_name)
            state = step_batched(state, actions_to_batched(adj, this_B, M_ACT), opp_act,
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
    return {'wr': tw/max(1,tg)*100, 'wins':tw, 'draws':td, 'losses':tl,
            'avg_launches': tlaunch/max(1,tg)}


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
    p.add_argument('--total-steps', type=int, default=200000)
    p.add_argument('--init-ckpt', default=P54B_BEST)
    p.add_argument('--freeze-every', type=int, default=3)
    p.add_argument('--pool-size', type=int, default=5)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--ent-coef', type=float, default=0.005)
    p.add_argument('--b-env', type=int, default=64)
    p.add_argument('--eval-every', type=int, default=25000)
    p.add_argument('--eval-games', type=int, default=64)
    p.add_argument('--save-every', type=int, default=50000)
    args = p.parse_args()

    cfg = {'b_env': args.b_env, 'p_max': P_MAX, 'm': M, 'm_act': M_ACT,
           'max_steps': 512, 'mb_size': 32, 'lr': args.lr, 'clip_eps': 0.1,
           'ent_coef': args.ent_coef, 'vf_coef': 0.5, 'max_grad_norm': 0.5,
           'max_send_frac': 1.0, 'ppo_epochs': 4}

    RUN_DIR = f'{_ROOT}/runs/phase57_{args.run_tag}'
    CKPT_DIR = f'{RUN_DIR}/checkpoints'; os.makedirs(CKPT_DIR, exist_ok=True)
    log = Logger(f'{RUN_DIR}/train.log')

    log.log(f"=== Phase 57 Learnability Curriculum: {args.run_tag} ===")
    log.log(f"bands: eval_only<15% boss<35% learnable<75% regression<90% retired")
    log.log(f"sigma={SIGMA} target_wr={TARGET_WR}")

    # Pre-compile rule opponents
    log.log("Pre-compiling rule opponents...")
    rule_fns = {}
    for name in RULE_NAMES:
        rule_fns[name] = get_jit_opponent_fn(name, player=1, num_slots=M_ACT)
    log.log(f"  {len(rule_fns)} compiled OK")

    # Init model
    t0 = time.perf_counter()
    with open(args.init_ckpt, 'rb') as f: data = pickle.load(f)
    params = data['params'] if isinstance(data, dict) and 'params' in data else data
    with open(INIT_CKPT, 'rb') as f: bc_params = pickle.load(f)
    vp = init_value_params(jax.random.PRNGKey(123), h=256)
    ep = init_policy_params(jax.random.PRNGKey(99), hidden_size=256, num_slots=8)
    opt = optax.chain(optax.clip_by_global_norm(cfg['max_grad_norm']), optax.adam(cfg['lr']))
    osp = opt.init(params); osv = opt.init(vp)
    rs = np.random.RandomState(42); rng_key = 42
    total_env_steps = 0; update_count = 0

    # Self-play pool
    opp_pool = [bc_params]
    if isinstance(data, dict) and 'pool' in data:
        for snap in data['pool']:
            if snap is not None: opp_pool.append(snap)
    opp_pool = opp_pool[-args.pool_size:]
    log.log(f"Self-play pool: {len(opp_pool)} snapshots")

    # ── Opponent registry ──
    opps = {}
    for name in RULE_NAMES:
        opps[name] = Opp(name=name, cat='rule_zoo', rule_fn=rule_fns[name])
    opps['active_random'] = Opp(name='active_random', cat='core', min_w=0.08, max_w=0.30)
    opps['random_jax'] = Opp(name='random_jax', cat='core', min_w=0.03, max_w=0.10)
    opps['bc_baseline'] = Opp(name='bc_baseline', cat='bc', min_w=0.03, max_w=0.12)
    opps['self_pool'] = Opp(name='self_pool', cat='self_pool', min_w=0.08, max_w=0.35)

    best_wr = {}; best_ckpts = {}; eval_history = []

    while total_env_steps < args.total_steps:
        update_count += 1; rng_key += 1

        # ── Freeze ──
        if update_count > 1 and update_count % args.freeze_every == 0:
            frozen = pickle.loads(pickle.dumps(params))
            opp_pool.append(frozen)
            if len(opp_pool) > args.pool_size: opp_pool = opp_pool[-args.pool_size:]
            log.log(f"Froze snapshot (pool={len(opp_pool)})")

        # ── Learnability-based sampling ──
        # Compute weights, identify learnable opponents
        for _, o in opps.items():
            o.compute_weight(total_env_steps, args.eval_every)
            o.tier = tier_from_wr(o.ema_wr)

        # Active floor for active_random (prevent forgetting)
        if opps['active_random'].weight < 0.08:
            opps['active_random'].weight = 0.08

        # Only sample from learnable + active_random floor
        learnable = [o for o in opps.values() if o.tier == 'learnable']
        if not learnable:
            learnable = [o for o in opps.values() if o.tier in ('learnable', 'boss')]
        # Always include active_random for regression prevention
        if opps['active_random'] not in learnable:
            learnable.append(opps['active_random'])

        weights = [o.weight for o in learnable]
        total_w = sum(weights)
        probs = [w/total_w for w in weights] if total_w > 0 else None
        chosen = learnable[rs.choice(len(learnable), p=probs)]
        chosen.times_played += 1; chosen.last_played = total_env_steps

        # ── Rollout ──
        t_roll = time.perf_counter()
        traj, rm, outcomes = run_rollout(params, ep, chosen, opp_pool, bc_params, cfg, rng_key)
        dt_roll = time.perf_counter() - t_roll
        tr = outcomes['transitions']; total_env_steps += tr
        arate = rm['adj']/max(1,rm['total'])*100
        log.log(f"Rollout {update_count} [{chosen.name}] tier={chosen.tier} w={chosen.weight:.4f}: "
                f"{tr} trans {dt_roll:.1f}s ({tr/dt_roll:.1f}sps) "
                f"W={outcomes['wins']} L={outcomes['losses']} D={outcomes['draws']} "
                f"skip={rm['skip']} adj={rm['adj']}/{rm['total']} ({arate:.1f}%)")

        # Parity
        ok, results = buffer_parity(params, traj)
        for k, r in results.items():
            log.log(f"  Parity P={k[0]}: max={r['max']:.2e} {r['flag']}")

        # PPO
        try:
            params, vp, osp, osv, pm = ppo_update(params, vp, osp, osv, traj, cfg)
        except Exception as e:
            log.log(f"  ❌ PPO crash: {e}"); raise

        kl_ok = not math.isnan(pm['approx_kl']) and abs(pm['approx_kl']) < 0.05
        for n, g in [('skip<5', rm['skip']<5), ('unf==0', outcomes['unf']==0),
                      ('no_NaN', not(math.isnan(pm['policy_loss']) or math.isnan(pm['value_loss']))),
                      ('KL<0.05', kl_ok), ('entropy>0', pm['entropy']>0)]:
            if not g: log.log(f"  ❌ GATE FAIL: {n}")
        if not all([rm['skip']<5, outcomes['unf']==0, kl_ok, pm['entropy']>0]):
            log.log("❌❌❌ STOPPING ❌❌❌"); break

        # ── Eval ──
        if total_env_steps % args.eval_every < tr or total_env_steps >= args.total_steps:
            log.log("--- Light Eval ---")
            ev_wrs = {}
            eval_names = ['random', 'active_random', 'bc_baseline', 'balanced_expert_hard',
                          'growth_hunter_hard']
            eval_configs = {}
            for ename in eval_names:
                if ename in rule_fns:
                    eval_configs[ename] = {'is_rule': True, 'fn': rule_fns[ename]}
                elif ename == 'bc_baseline':
                    eval_configs[ename] = {'is_rule': False, 'params': bc_params}
                else:
                    eval_configs[ename] = {'is_rule': False, 'params': None}

            for ename in eval_names:
                r = eval_opponent(params, ep, ename, eval_configs.get(ename, {}), cfg, args.eval_games)
                ev_wrs[ename] = r['wr']
                log.log(f"  Eval vs {ename:<25s}: WR={r['wr']:5.1f}% W={r['wins']:2d}")
                tname = 'bc_baseline' if ename == 'bc_baseline' else ename
                if tname in opps: opps[tname].update_ema(r['wr'], decay=0.75)

            # Full rule eval at first eval + every 50K thereafter
            if total_env_steps % 50000 < tr or len(eval_history) <= 1:
                log.log("--- Full Rule Eval ---")
                for rname in RULE_NAMES:  # all rules
                    if rname in eval_names: continue
                    r = eval_opponent(params, ep, rname, {'is_rule':True, 'fn':rule_fns[rname]},
                                      cfg, min(32, args.eval_games))
                    ev_wrs[rname] = r['wr']
                    if rname in opps: opps[rname].update_ema(r['wr'], decay=0.75)

            core_wrs = [ev_wrs.get(n,0) for n in ['random','active_random','bc_baseline'] if n in ev_wrs]
            rule_wrs = [ev_wrs.get(n,0) for n in ev_wrs if n in rule_fns]
            avg_wr = np.mean(core_wrs) if core_wrs else 0
            worst_wr = min(core_wrs) if core_wrs else 0
            rule_avg = np.mean(rule_wrs) if rule_wrs else 0
            log.log(f"  core_avg={avg_wr:.1f}% worst={worst_wr:.1f}% rule_avg={rule_avg:.1f}%")

            # Tier/weight table
            log.log(f"  {'opponent':<30s} {'EMA':>6s} {'tier':<12s} {'weight':>7s} {'played':>6s} {'cat':<10s}")
            log.log(f"  {'-'*75}")
            for n, o in sorted(opps.items()):
                log.log(f"  {n:<30s} {o.ema_wr*100:>5.1f}% {o.tier:<12s} {o.weight:>6.4f} {o.times_played:>5d}  {o.cat:<10s}")

            # Best checkpoints
            for ename, wr in ev_wrs.items():
                ck = ename.replace('_baseline','').replace('_jax','')
                if wr > best_wr.get(ck, 0):
                    best_wr[ck] = wr; best_ckpts[ck] = (total_env_steps, wr)
                    with open(f'{CKPT_DIR}/best_{ck}.pkl', 'wb') as f:
                        pickle.dump({'params': params, 'pool': opp_pool}, f)
                    log.log(f"  🏆 best_{ck}: {wr:.1f}% @ {total_env_steps}")

            # Early stop
            eval_history.append((total_env_steps, avg_wr, worst_wr, rule_avg))
            if len(eval_history) >= 5:
                l3r = [e[3] for e in eval_history[-3:]]
                if all(l3r[i] > l3r[i+1] for i in range(2)) and l3r[-1] < 45:
                    log.log(f"⏸️  EARLY STOP: rule_avg declining {l3r}")
                    break

        if total_env_steps % args.save_every < tr or total_env_steps >= args.total_steps:
            ckpt_path = f'{CKPT_DIR}/ckpt_{total_env_steps:07d}.pkl'
            with open(ckpt_path, 'wb') as f:
                pickle.dump({'params': params, 'pool': opp_pool}, f)
            log.log(f"Saved: {ckpt_path}")

    dt_total = time.perf_counter() - t0
    log.log(f"=== DONE: {total_env_steps} steps in {dt_total:.0f}s "
            f"({total_env_steps/dt_total:.1f} e2e_sps) ===")
    log.log("=== Tier Summary ===")
    for n, o in sorted(opps.items()):
        log.log(f"  {n:<30s} tier={o.tier:<12s} ema={o.ema_wr*100:.1f}% played={o.times_played}")
    log.log("=== Best ===")
    for n in sorted(best_ckpts):
        log.log(f"  best_{n}: {best_wr[n]:.1f}% @ {best_ckpts[n][0]}")


if __name__ == '__main__':
    main()
