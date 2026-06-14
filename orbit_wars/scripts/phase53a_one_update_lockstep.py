#!/usr/bin/env python3
"""Phase 53A Lockstep — B_ENV param + profiler (block_until_ready) + debug parity modes.
Usage: python scripts/phase53a_one_update_lockstep.py [--b-env N] [--debug-parity full|sample|off] [--no-ppo]
Default: sample parity (max 256/P), PPO update ON.
"""
import collections, math, os, pickle, sys, time, argparse
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState, init_state_from_python, step_batched, stack_env_states
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'

# Defaults, overridden by CLI
B_ENV = 32; MAX_STEPS = 512; MB_SIZE = 256; M = 10
LR = 1e-5; CLIP_EPS = 0.1; ENT_COEF = 0.001; VF_COEF = 0.5
MAX_SEND_FRAC = 1.0
DEBUG_PARITY = 'sample'
DO_PPO_UPDATE = True

_relu = lambda x: jnp.maximum(x, 0.0)


def init_value_params(key, h=256):
    k1,k2=jax.random.split(key)
    return {'w0':jax.random.normal(k1,(2*h,h),jnp.float32)*0.02,'b0':jnp.zeros((h,),jnp.float32),
            'w1':jax.random.normal(k2,(h,1),jnp.float32)*0.02,'b1':jnp.zeros((1,),jnp.float32)}

def compute_value(vp,pe,ge):
    h=_relu(jnp.concatenate([pe.mean(axis=1),ge],-1)@vp['w0']+vp['b0'])
    return (h@vp['w1']+vp['b1']).squeeze(-1)

def grad_norm(g):
    return float(jnp.sqrt(sum(jnp.sum(l**2)for l in jax.tree_util.tree_leaves(g)if l is not None)))

def _ms(Bv,Pv,px,py,pships,powner,pactive,pids=None):
    if pids is None:pids=jnp.full((Bv,Pv),-1,jnp.int32)
    return EnvState(planets_id=pids,planets_owner=powner,planets_x=px,planets_y=py,
        planets_radius=jnp.ones((Bv,Pv),jnp.float32)*5,planets_ships=pships,
        planets_production=jnp.ones((Bv,Pv),jnp.float32)*3,planets_active=pactive,
        planets_initial_x=px,planets_initial_y=py,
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
        max_ship_speed=jnp.full((Bv,),10.0,jnp.float32),episode_steps=jnp.full((Bv,),300,jnp.int32))


def hotfix_decode(actions_jax,info,ps,pown,planets_lists):
    stops=np.array(info['stops']);acts=np.array(actions_jax);adj=[];m={'n_adj':0,'n_skip':0,'n_total':0}
    for bi in range(acts.shape[0]):
        bgt=ps[bi].copy()
        for i in range(bgt.shape[0]):
            if pown[bi,i]!=0:bgt[i]=0
        al=[]
        for pos in range(M):
            if bool(stops[bi,pos]):break
            sid=int(acts[bi,pos,0]);ang=float(acts[bi,pos,1]);shp=float(acts[bi,pos,2])
            if sid<0 or shp<1:break
            m['n_total']+=1;pl=planets_lists[bi];sp=next((p for p in pl if int(p[0])==sid),None)
            if sp is None:break
            si=next(i for i,p in enumerate(pl)if int(p[0])==sid)
            bt=None;bd=float('inf')
            for p in pl:
                if int(p[0])==sid:continue
                ta=math.atan2(p[3]-sp[3],p[2]-sp[2]);ad=abs(ta-ang);ad=min(ad,2*math.pi-ad)
                if ad<bd:bd=ad;bt=p
            if bt is not None and bt[1]==-1:
                ms=bt[5]+1
                if bgt[si]<ms:m['n_skip']+=1;continue
                old=shp;shp=max(shp,ms);shp=min(shp,math.floor(bgt[si]*MAX_SEND_FRAC))
                if shp!=old:m['n_adj']+=1
            bgt[si]=max(0,bgt[si]-shp);al.append([sid,ang,shp])
        adj.append(al)
    return adj,m


def get_opp(planets):
    opp=[p for p in planets if p[1]==1 and p[5]>=1];ra=[]
    if opp:
        src=opp[np.random.randint(0,len(opp))]
        others=[p for p in planets if p[0]!=src[0]]
        if others:
            tgt=others[np.random.randint(0,len(others))]
            a=math.atan2(tgt[3]-src[3],tgt[2]-src[2]);s=max(1,int(src[5]*np.random.uniform(0.1,0.5)))
            ra=[[int(src[0]),float(a),float(s)]]
    return ra


def make_ppo_fn(P):
    def loss_fn(pp,vp,batch):
        Ba=batch['actions'].shape[0]
        st=_ms(Ba,P,batch['px'],batch['py'],batch['pships'],batch['powner'],batch['pactive'],pids=batch['planets_id'])
        nl=evaluate_actions(pp,st,0,batch['actions'],batch['frac_idx'],batch['pe'],batch['ge'],
                             logprob_mask=batch['active_mask'],hotfix_aware=True,tgt_idx_stored=batch.get('tgt_idx'))
        r=jnp.exp(nl-batch['old_logp']);cr=jnp.clip(r,1-CLIP_EPS,1+CLIP_EPS)
        pl=-jnp.minimum(r*batch['advantages'],cr*batch['advantages']).mean()
        v=compute_value(vp,batch['pe'],batch['ge']);vl=0.5*jnp.square(batch['returns']-v).mean()
        s={'policy_loss':pl,'value_loss':vl,'ratio_mean':r.mean(),'ratio_std':jnp.std(r),
           'clip_frac':(jnp.abs(r-1)>CLIP_EPS).mean(),'approx_kl':(nl-batch['old_logp']).mean(),
           'val_mean':v.mean(),'ret_mean':batch['returns'].mean(),'adv_std':jnp.std(batch['advantages'])}
        return pl+VF_COEF*vl,s
    return jax.jit(jax.value_and_grad(loss_fn,argnums=(0,1),has_aux=True))


P_MAX = 48  # Fixed planet dimension — eliminates per-P-group JAX dispatch

def _state_to_planet_lists(state):
    """Extract Python planet lists from batched EnvState for hotfix.
    Converts JAX→numpy ONCE, then iterates over numpy (fast)."""
    p_id = np.array(state.planets_id)
    p_owner = np.array(state.planets_owner)
    p_x = np.array(state.planets_x)
    p_y = np.array(state.planets_y)
    p_radius = np.array(state.planets_radius)
    p_ships = np.array(state.planets_ships)
    p_prod = np.array(state.planets_production)
    p_active = np.array(state.planets_active)
    B, P = p_id.shape
    plists = []
    for b in range(B):
        planets = []
        for p_idx in range(P):
            if not p_active[b, p_idx]:
                continue
            planets.append([
                int(p_id[b, p_idx]),
                int(p_owner[b, p_idx]),
                float(p_x[b, p_idx]),
                float(p_y[b, p_idx]),
                float(p_radius[b, p_idx]),
                int(p_ships[b, p_idx]),
                int(p_prod[b, p_idx]),
            ])
        plists.append(planets)
    return plists


def run_rollout(params, vp, ep, profile=None):
    """Level 2: JAX step_batched rollout — no Python env.step()."""
    if profile is None: profile = {}
    from kaggle_environments import make as kgo_make
    rc = {}
    t0 = time.perf_counter()

    # ── Init: Kaggle env.reset() for map generation only ──
    envs = [kgo_make('orbit_wars', debug=False) for _ in range(B_ENV)]
    py_states = [e.reset(num_agents=2) for e in envs]

    # Build [1, P_MAX] JAX state per env, then stack
    jax_states = []
    for s in py_states:
        obs = s[0]; od = obs.get('observation', obs)
        planets = od.get('planets', [])
        fleets = od.get('fleets', [])
        js = init_state_from_python(planets, fleets, step=0,
                                     max_planets=P_MAX, max_fleets=128,
                                     batch_size=1)
        jax_states.append(js)
    state = stack_env_states(jax_states)  # [B_ENV, P_MAX, ...]

    done = [False] * B_ENV
    ep_rew = [0.0] * B_ENV
    outcomes = ['?'] * B_ENV
    traj = []
    rm = {'skip': 0, 'adj': 0, 'total': 0}
    total_transitions = 0
    M_ACT = 16  # DEFAULT_MAX_ACTIONS for step_batched

    profile.setdefault('obs_parse', 0); profile.setdefault('p_group_python', 0)
    profile.setdefault('p_group_encode', 0); profile.setdefault('jax_forward', 0)
    profile.setdefault('hotfix', 0); profile.setdefault('env_step', 0)
    profile.setdefault('traj_append', 0)

    for step_idx in range(MAX_STEPS):
        was_active = np.array([not d for d in done])
        n_active = was_active.sum()
        if n_active == 0:
            break

        # ── Features from JAX state (no Python obs parsing!) ──
        t_py = time.perf_counter()
        pf = extract_planet_features(state)
        gf = extract_global_features(state, player=0)
        profile['obs_parse'] += time.perf_counter() - t_py
        profile['p_group_python'] += time.perf_counter() - t_py

        # ── JAX _encode (sync) ──
        t_enc = time.perf_counter()
        pe_arr, ge_arr = _encode(ep, pf, gf)
        jax.block_until_ready((pe_arr[0, 0, 0], ge_arr[0, 0]))
        profile['p_group_encode'] += time.perf_counter() - t_enc

        # ── JAX forward (sync) ──
        t_jax = time.perf_counter()
        if 'rf' not in rc:
            @jax.jit
            def _rf(_s, _pe, _ge, _k):
                return sample_actions(params, _s, 0, _k, planet_emb=_pe,
                                      global_emb=_ge, hotfix_aware=True)
            _ = _rf(state, pe_arr, ge_arr, jax.random.PRNGKey(0))
            jax.block_until_ready(_); rc['rf'] = _rf
        key = jax.random.PRNGKey(hash((step_idx,)) % (2**31))
        act_raw, tlp, _, info = rc['rf'](state, pe_arr, ge_arr, key)
        jax.block_until_ready((act_raw[0, 0, 0], tlp[0]))
        profile['jax_forward'] += time.perf_counter() - t_jax

        # ── Extract planet lists + hotfix ──
        plists = _state_to_planet_lists(state)
        ps_arr = np.array(state.planets_ships)
        po = np.array(state.planets_owner)

        t_hf = time.perf_counter()
        adj, hfm = hotfix_decode(act_raw, info, ps_arr, po, plists)
        rm['skip'] += hfm['n_skip']; rm['adj'] += hfm['n_adj']
        rm['total'] += hfm['n_total']
        profile['hotfix'] += time.perf_counter() - t_hf

        # ── Convert actions to [B_ENV, M_ACT, 3] for step_batched ──
        our_actions = np.full((B_ENV, M_ACT, 3), -1.0, dtype=np.float32)
        our_actions[:, :, 0] = -1  # STOP sentinel
        for b in range(B_ENV):
            for pos, a in enumerate(adj[b]):
                if pos >= M_ACT: break
                our_actions[b, pos, 0] = float(a[0])
                our_actions[b, pos, 1] = float(a[1])
                our_actions[b, pos, 2] = float(a[2])

        # ── Generate opponent actions [B_ENV, M_ACT, 3] ──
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
                    ang = math.atan2(tgt[3] - src[3], tgt[2] - src[2])
                    s = max(1, int(src[5] * np.random.uniform(0.1, 0.5)))
                    opp_actions[b, 0, 0] = float(src[0])
                    opp_actions[b, 0, 1] = float(ang)
                    opp_actions[b, 0, 2] = float(s)

        # ── Freeze pre-step state for trajectory ──
        pre_pid = np.array(state.planets_id)
        pre_px = np.array(state.planets_x); pre_py = np.array(state.planets_y)
        pre_pships = np.array(state.planets_ships); pre_powner = np.array(state.planets_owner)
        pre_pactive = np.array(state.planets_active)
        pre_pe = np.array(pe_arr); pre_ge = np.array(ge_arr)
        pre_act = np.array(act_raw); pre_frac = np.array(info['frac_idx'])
        pre_tlp = np.array(tlp); pre_amask = np.array(info['active_mask'])
        pre_src = np.array(info['src_idx']); pre_tgt = np.array(info['tgt_idx'])

        # ── JAX step_batched (replaces 32× Python env.step) ──
        t_env = time.perf_counter()
        state = step_batched(state,
                             jnp.asarray(our_actions),
                             jnp.asarray(opp_actions),
                             max_planets=P_MAX, max_fleets=128, max_actions=M_ACT)
        jax.block_until_ready(state.planets_ships)
        profile['env_step'] += time.perf_counter() - t_env

        # ── Check newly done envs ──
        done_np = np.array(state.done)
        winner_np = np.array(state.winner)
        for b in range(B_ENV):
            if bool(done_np[b]) and not done[b]:
                done[b] = True
                w = int(winner_np[b])
                ep_rew[b] = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
                outcomes[b] = 'W' if w == 0 else ('L' if w == 1 else 'D')

        # ── Trajectory: store pre-step state + post-step rewards ──
        t_tr = time.perf_counter()
        traj.append({
            'P': P_MAX,
            'planets_id': pre_pid[was_active].copy(),
            'orig_idx': [int(i) for i in np.where(was_active)[0]],
            'pe': pre_pe[was_active].copy(),
            'ge': pre_ge[was_active].copy(),
            'px': pre_px[was_active].copy(),
            'py': pre_py[was_active].copy(),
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
        profile['traj_append'] += time.perf_counter() - t_tr

    # Count outcomes (terminal rewards already assigned)
    wins = sum(1 for o in outcomes if o == 'W')
    draws = sum(1 for o in outcomes if o == 'D')
    losses = sum(1 for o in outcomes if o == 'L')
    unf = sum(1 for d in done if not d)
    profile['total_rollout'] = time.perf_counter() - t0
    return traj, rm, {'wins': wins, 'draws': draws, 'losses': losses,
                       'unf': unf, 'transitions': total_transitions}, profile


def buffer_parity(params,traj,mode='full'):
    """Check evaluate_actions parity on stored trajectories."""
    buf_by_p=collections.defaultdict(list)
    for sd in traj:buf_by_p[sd['P']].append(sd)
    all_ok=True;hard_fail=False;results={}
    for P in sorted(buf_by_p.keys()):
        pb=buf_by_p[P]
        total_n=sum(b['actions'].shape[0]for b in pb)
        nc=total_n if mode=='full' else min(256,total_n)
        pec=[];gec=[];pxc=[];pyc=[];psc=[];poc=[];pac_=[];pidc=[];actc=[];frc=[];lpc=[];amc=[];tcc=[]
        collected=0
        for b in pb:
            nb=b['actions'].shape[0];take=min(nb,nc-collected)
            if take<=0:break
            pec.append(b['pe'][:take]);gec.append(b['ge'][:take]);pxc.append(b['px'][:take])
            pyc.append(b['py'][:take]);psc.append(b['pships'][:take]);poc.append(b['powner'][:take])
            pac_.append(b['pactive'][:take]);pidc.append(b['planets_id'][:take])
            actc.append(b['actions'][:take]);frc.append(b['frac_idx'][:take]);lpc.append(b['total_lp'][:take])
            amc.append(b['active_mask'][:take]);tcc.append(b['tgt_idx'][:take]);collected+=take
        if collected==0:continue
        pe_c=jnp.array(np.concatenate(pec));ge_c=jnp.array(np.concatenate(gec))
        st_c=_ms(collected,P,jnp.array(np.concatenate(pxc)),jnp.array(np.concatenate(pyc)),
                  jnp.array(np.concatenate(psc)),jnp.array(np.concatenate(poc)),
                  jnp.array(np.concatenate(pac_)),pids=jnp.array(np.concatenate(pidc)))
        elp=evaluate_actions(params,st_c,0,jnp.array(np.concatenate(actc)),jnp.array(np.concatenate(frc)),
                              pe_c,ge_c,logprob_mask=jnp.array(np.concatenate(amc)),hotfix_aware=True,
                              tgt_idx_stored=jnp.array(np.concatenate(tcc)))
        jax.block_until_ready(elp)
        old=jnp.concatenate(lpc);diff=jnp.abs(old-elp)
        md=float(diff.max());ad=float(diff.mean());rat=jnp.exp(elp-old)
        kl=float((elp-old).mean());rm_val=float(rat.mean())
        if md<=5e-4 and ad<=1e-4:
            flag='✅'
        elif md<=1e-3 and ad<=3e-4 and 0.999<=rm_val<=1.001 and abs(kl)<=1e-3:
            flag='⚠️'
        else:
            flag='❌';all_ok=False
            if md>1e-3 or rm_val<0.999 or rm_val>1.001 or abs(kl)>1e-3:hard_fail=True
        results[P]={'max':md,'mean':ad,'ratio':rm_val,'kl':kl,'flag':flag,'n':collected}
        print(f"  P={P:2d} n={collected:4d}: max={md:.2e} mean={ad:.2e} ratio={rm_val:.6f} kl={kl:.6f} {flag}")
    return all_ok,hard_fail,results


def ppo_update_step(params,vp,osp,osv,traj):
    """Run one PPO epoch over trajectory buffer."""
    opt=optax.chain(optax.clip_by_global_norm(0.5),optax.adam(LR))
    jc={}
    buf_by_p=collections.defaultdict(list)
    for sd in traj:buf_by_p[sd['P']].append(sd)
    metrics={'policy_loss':0,'value_loss':0,'kl':0,'n_updates':0,'grad_p':0,'grad_v':0}
    all_ret=[];all_adv=[]
    for P,pb in buf_by_p.items():
        if len(pb)<2:continue
        pec=[];gec=[];pxc=[];pyc=[];psc=[];poc=[];pac_=[];pidc=[];actc=[];frc=[];lpc=[];amc=[];rwc=[];tcc2=[]
        for b in pb:
            nb=b['actions'].shape[0]
            pec.append(b['pe'][:nb]);gec.append(b['ge'][:nb]);pxc.append(b['px'][:nb]);pyc.append(b['py'][:nb])
            psc.append(b['pships'][:nb]);poc.append(b['powner'][:nb]);pac_.append(b['pactive'][:nb])
            pidc.append(b['planets_id'][:nb]);actc.append(b['actions']);frc.append(b['frac_idx'])
            lpc.append(b['total_lp']);amc.append(b['active_mask']);rwc.append(b['rewards'][:nb])
            tcc2.append(b['tgt_idx'][:nb])
        rets=np.concatenate(rwc);advs=rets-rets.mean()
        all_ret.extend(rets);all_adv.extend(advs)
        Bb=sum(x.shape[0]for x in actc)
        batch={'pe':jnp.array(np.concatenate(pec)),'ge':jnp.array(np.concatenate(gec)),
               'px':jnp.array(np.concatenate(pxc)),'py':jnp.array(np.concatenate(pyc)),
               'pships':jnp.array(np.concatenate(psc)),'powner':jnp.array(np.concatenate(poc)),
               'pactive':jnp.array(np.concatenate(pac_)),'planets_id':jnp.array(np.concatenate(pidc)),
               'actions':jnp.array(np.concatenate(actc)),'frac_idx':jnp.array(np.concatenate(frc)),
               'old_logp':jnp.array(np.concatenate(lpc)),'advantages':jnp.array(advs),
               'returns':jnp.array(rets),'active_mask':jnp.array(np.concatenate(amc)),
               'tgt_idx':jnp.array(np.concatenate(tcc2))}
        if P not in jc:jc[P]=make_ppo_fn(P)
        for ms in range(0,Bb,MB_SIZE):
            me=min(ms+MB_SIZE,Bb);mb={k:v[ms:me]for k,v in batch.items()}
            (loss,st),(gp,gv)=jc[P](params,vp,mb)
            jax.block_until_ready((st['policy_loss'],st['value_loss']))
            up,_=opt.update(gp,osp,params);uv,_=opt.update(gv,osv,vp)
            params=optax.apply_updates(params,up);vp=optax.apply_updates(vp,uv)
            metrics['policy_loss']+=float(st['policy_loss']);metrics['value_loss']+=float(st['value_loss'])
            metrics['kl']+=float(st['approx_kl']);metrics['n_updates']+=1
            metrics['grad_p']+=grad_norm(gp);metrics['grad_v']+=grad_norm(gv)
    nu=max(1,metrics['n_updates'])
    for k in['policy_loss','value_loss','kl','grad_p','grad_v']:metrics[k]/=nu
    metrics['ret_mean']=np.mean(all_ret);metrics['ret_std']=np.std(all_ret)
    metrics['adv_std']=np.std(all_adv);metrics['ret_min']=np.min(all_ret);metrics['ret_max']=np.max(all_ret)
    return params,vp,osp,osv,metrics


def main():
    global B_ENV, DEBUG_PARITY, DO_PPO_UPDATE
    # CLI args
    p=argparse.ArgumentParser()
    p.add_argument('--b-env',type=int,default=B_ENV)
    p.add_argument('--debug-parity',default=DEBUG_PARITY,choices=['full','sample','off'])
    p.add_argument('--no-ppo',action='store_true')
    args=p.parse_args()
    B_ENV=args.b_env;DEBUG_PARITY=args.debug_parity
    if args.no_ppo:DO_PPO_UPDATE=False

    print(f"=== Phase 53A Lockstep ===")
    print(f"B={B_ENV} parity={DEBUG_PARITY} ppo={DO_PPO_UPDATE}")
    t0=time.perf_counter()
    with open(INIT_CKPT,'rb')as f:params=pickle.load(f)
    vp=init_value_params(jax.random.PRNGKey(123))
    ep=init_policy_params(jax.random.PRNGKey(99),num_slots=8)
    opt=optax.chain(optax.clip_by_global_norm(0.5),optax.adam(LR))
    osp=opt.init(params);osv=opt.init(vp)

    # ── Rollout ──
    print(f"\n--- Rollout ---")
    profile={}
    traj,rm,outcomes,profile=run_rollout(params,vp,ep,profile)
    tr=outcomes['transitions'];rt=profile['total_rollout']
    print(f"  W={outcomes['wins']} L={outcomes['losses']} D={outcomes['draws']} unf={outcomes['unf']} skip={rm['skip']}")
    print(f"  transitions={tr} rollout_time={rt:.1f}s rollout_sps={tr/rt:.1f}")

    # ── Profile ──
    print(f"\n--- Profile ---")
    python_keys=['obs_parse','p_group_python','hotfix','env_step','traj_append']
    jax_keys=['p_group_encode','jax_forward']
    python_wall=sum(profile.get(k,0)for k in python_keys)
    jax_sync=sum(profile.get(k,0)for k in jax_keys)
    for k in python_keys+jax_keys:
        v=profile.get(k,0);pct=v/profile['total_rollout']*100
        label='[PY]'if k in python_keys else'[JAX]'
        print(f"  {label} {k:17s}: {v:6.1f}s ({pct:5.1f}%)")
    print(f"  {'─'*45}")
    print(f"  {'python_wall':>20s}: {python_wall:6.1f}s ({python_wall/profile['total_rollout']*100:5.1f}%)")
    print(f"  {'jax_sync':>20s}: {jax_sync:6.1f}s ({jax_sync/profile['total_rollout']*100:5.1f}%)")

    # ── Parity ──
    if DEBUG_PARITY!='off':
        print(f"\n--- Buffer Parity ({DEBUG_PARITY}) ---")
        t_par=time.perf_counter()
        ok,hf,results=buffer_parity(params,traj,DEBUG_PARITY)
        dt_par=time.perf_counter()-t_par
        print(f"  parity_time={dt_par:.1f}s")
        if hf:
            print(f"\n❌ PARITY HARD FAIL")
            return
        if not ok:
            print(f"\n⚠️  Engineering pass")
        else:
            print(f"✅ Parity passed")

    # ── PPO ──
    if DO_PPO_UPDATE and DEBUG_PARITY!='off':
        print(f"\n--- PPO Update ---")
        t_ppo=time.perf_counter()
        params,vp,osp,osv,pp=ppo_update_step(params,vp,osp,osv,traj)
        dt_ppo=time.perf_counter()-t_ppo
        print(f"  ppo_time={dt_ppo:.1f}s updates={pp['n_updates']}")
        print(f"  pl={pp['policy_loss']:.4f} vl={pp['value_loss']:.4f} kl={pp['kl']:.4f}")
        print(f"  ret mean={pp['ret_mean']:.3f} std={pp['ret_std']:.3f} adv_std={pp['adv_std']:.3f}")
        print(f"  grad p={pp['grad_p']:.2f} v={pp['grad_v']:.2f}")

    dt_total=time.perf_counter()-t0
    print(f"\n{'='*60}")
    print(f"Total: {dt_total:.0f}s  e2e_sps={tr/dt_total:.1f}")
    gates=[('skip==0',rm['skip']==0),('unf==0',outcomes['unf']==0)]
    ok=all(g for _,g in gates)
    for n,g in gates:print(f"  {'✅'if g else'❌'} {n}")
    print(f"  {'✅ ALL OK'if ok else'❌ FAIL'}")


if __name__=='__main__':
    main()
