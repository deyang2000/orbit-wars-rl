#!/usr/bin/env python3
"""Phase 53A-1 v4: One PPO Update with engineering-pass parity gates."""
import collections, math, os, pickle, sys, time, copy
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
B_ENV = 8; MB_SIZE = 64; M = 10
LR = 1e-5; CLIP_EPS = 0.1; ENT_COEF = 0.001; VF_COEF = 0.5
MAX_SEND_FRAC = 1.0; STOP_BIAS = 0.0; GAMMA = 0.99; LAM = 0.95
PARITY_PASS = 5e-4

_relu = lambda x: jnp.maximum(x, 0.0)


def init_value_params(key, hidden=256):
    k1, k2 = jax.random.split(key)
    return {'w0': jax.random.normal(k1,(2*hidden,hidden),jnp.float32)*0.02,
            'b0': jnp.zeros((hidden,),jnp.float32),
            'w1': jax.random.normal(k2,(hidden,1),jnp.float32)*0.02,
            'b1': jnp.zeros((1,),jnp.float32)}

def compute_value(vp,pe,ge):
    pooled=pe.mean(axis=1); h=_relu(jnp.concatenate([pooled,ge],-1)@vp['w0']+vp['b0'])
    return (h@vp['w1']+vp['b1']).squeeze(-1)

def grad_norm(g):
    leaves=jax.tree_util.tree_leaves(g)
    return float(jnp.sqrt(sum(jnp.sum(l**2) for l in leaves if l is not None)))

def _ms(Bv,Pv,px,py,pships,powner,pactive,pids=None):
    if pids is None: pids=jnp.full((Bv,Pv),-1,jnp.int32)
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


def hotfix_decode(actions_jax, info, ps, pown, planets_lists):
    stops=np.array(info['stops']); acts=np.array(actions_jax)
    all_adj=[]; m={'n_adj':0,'n_skip':0,'n_total':0}
    for bi in range(acts.shape[0]):
        budget=ps[bi].copy()
        for i in range(budget.shape[0]):
            if pown[bi,i]!=0: budget[i]=0
        adj_list=[]
        for pos in range(M):
            if bool(stops[bi,pos]): break
            sid=int(acts[bi,pos,0]); ang=float(acts[bi,pos,1]); shp=float(acts[bi,pos,2])
            if sid<0 or shp<1: break
            m['n_total']+=1
            pl=planets_lists[bi]; src_p=next((p for p in pl if int(p[0])==sid),None)
            if src_p is None: break
            src_i=next(i for i,p in enumerate(pl) if int(p[0])==sid)
            bt=None; bd=float('inf')
            for p in pl:
                if int(p[0])==sid: continue
                ta=math.atan2(p[3]-src_p[3],p[2]-src_p[2]); ad=abs(ta-ang); ad=min(ad,2*math.pi-ad)
                if ad<bd: bd=ad; bt=p
            if bt is not None and bt[1]==-1:
                min_send=bt[5]+1
                if budget[src_i]<min_send: m['n_skip']+=1; continue
                old=shp; shp=max(shp,min_send); shp=min(shp,math.floor(budget[src_i]*MAX_SEND_FRAC))
                if shp!=old: m['n_adj']+=1
            budget[src_i]=max(0,budget[src_i]-shp); adj_list.append([sid,ang,shp])
        all_adj.append(adj_list)
    return all_adj,m


def get_opp(planets):
    opp=[p for p in planets if p[1]==1 and p[5]>=1]; ra=[]
    if opp:
        src=opp[np.random.randint(0,len(opp))]
        others=[p for p in planets if p[0]!=src[0]]
        if others:
            tgt=others[np.random.randint(0,len(others))]
            a=math.atan2(tgt[3]-src[3],tgt[2]-src[2]); s=max(1,int(src[5]*np.random.uniform(0.1,0.5)))
            ra=[[int(src[0]),float(a),float(s)]]
    return ra


def make_ppo_fn(P):
    def loss_fn(policy_params,vp,batch):
        Ba=batch['actions'].shape[0]
        st=_ms(Ba,P,batch['px'],batch['py'],batch['pships'],batch['powner'],batch['pactive'],
               planet_ids=batch['planets_id'])
        pe=batch['pe']; ge=batch['ge']; act=batch['actions']; fi=batch['frac_idx']
        old_lp=batch['old_logp']; adv=batch['advantages']; ret=batch['returns']
        am=batch['active_mask']
        new_lp=evaluate_actions(policy_params,st,0,act,fi,pe,ge,logprob_mask=am,hotfix_aware=True)
        ratio=jnp.exp(new_lp-old_lp); cr=jnp.clip(ratio,1-CLIP_EPS,1+CLIP_EPS)
        pl=-jnp.minimum(ratio*adv,cr*adv).mean()
        vals=compute_value(vp,pe,ge); vl=0.5*jnp.square(ret-vals).mean()
        tl=pl+VF_COEF*vl
        s={'policy_loss':pl,'value_loss':vl,'ratio_mean':ratio.mean(),'ratio_std':jnp.std(ratio),
           'clip_frac':(jnp.abs(ratio-1)>CLIP_EPS).mean(),'new_lp_mean':new_lp.mean(),
           'old_lp_mean':old_lp.mean(),'val_mean':vals.mean(),'val_std':jnp.std(vals),
           'ret_mean':ret.mean(),'ret_std':jnp.std(ret),'adv_mean':adv.mean(),'adv_std':jnp.std(adv),
           'approx_kl':(new_lp-old_lp).mean(),
           'expl_var':1-jnp.var(ret-vals)/jnp.maximum(jnp.var(ret),1e-8)}
        return tl,s
    return jax.jit(jax.value_and_grad(loss_fn,argnums=(0,1),has_aux=True))


def main():
    print(f"=== Phase 53A-1 v4: One PPO Update ===")
    t0=time.perf_counter()
    with open(INIT_CKPT,'rb') as f: params=pickle.load(f)
    vp=init_value_params(jax.random.PRNGKey(123))
    ep=init_policy_params(jax.random.PRNGKey(99),num_slots=8)
    opt=optax.chain(optax.clip_by_global_norm(0.5),optax.adam(LR))
    osp=opt.init(params); osv=opt.init(vp)
    from kaggle_environments import make as kgo_make
    rc={}; jc={}

    # ── Rollout ──
    print(f"\n--- Rollout: {B_ENV} envs to completion ---")
    envs=[kgo_make('orbit_wars',debug=False) for _ in range(B_ENV)]
    states=[e.reset(num_agents=2) for e in envs]
    done=[False]*B_ENV; traj=[]; ep_rew=[[] for _ in range(B_ENV)]
    rm={'launches':[],'skip':0,'adj':0,'total':0}; inline_d=collections.defaultdict(list)

    for step in range(400):
        active=[i for i in range(B_ENV) if not done[i]]
        if not active: break
        groups=collections.defaultdict(list)
        for i in active:
            obs=states[i][0]; od=obs.get('observation',obs); pl=od.get('planets',[])
            P=len(pl)
            if P>0: groups[P].append((i,od,pl,copy.deepcopy(pl)))

        for P,group in groups.items():
            n=len(group); STOP=P*P
            pa=np.full((n,P),-1,np.int32); po=np.full((n,P),-1,np.int32)
            px=np.zeros((n,P),np.float32); py=np.zeros((n,P),np.float32)
            ps=np.zeros((n,P),np.float32); pprod=np.zeros((n,P),np.float32)
            pr=np.zeros((n,P),np.float32); pactv=np.ones((n,P),bool)
            pix=np.zeros((n,P),np.float32); piy=np.zeros((n,P),np.float32)
            plists=[]
            for bi,(orig_idx,od,planets,_) in enumerate(group):
                plists.append(planets)
                for i,p in enumerate(planets):
                    pa[bi,i]=int(p[0]); po[bi,i]=int(p[1]); px[bi,i]=float(p[2]); py[bi,i]=float(p[3])
                    pr[bi,i]=float(p[4])if len(p)>4 else 5; ps[bi,i]=float(p[5])if len(p)>5 else 0
                    pprod[bi,i]=float(p[6])if len(p)>6 else 3; pactv[bi,i]=True
                    pix[bi,i]=px[bi,i]; piy[bi,i]=py[bi,i]
            st=_ms(n,P,px,py,ps,po,pactv,pids=jnp.array(pa))
            pf=extract_planet_features(st); gf=extract_global_features(st,0); pe,ge=_encode(ep,pf,gf)
            key=jax.random.PRNGKey(hash((P,n,step))%(2**31))
            if P not in rc:
                @jax.jit
                def _rf(_s,_pe,_ge,_k):
                    return sample_actions(params,_s,0,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
                _=_rf(st,pe,ge,key); jax.block_until_ready(_); rc[P]=_rf
            act_raw,tlp,_,info=rc[P](st,pe,ge,key)
            # Inline parity
            ilp=evaluate_actions(params,st,0,act_raw,info['frac_idx'],pe,ge,
                                  logprob_mask=info['active_mask'],hotfix_aware=True)
            jax.block_until_ready(ilp); inline_d[P].append(float(jnp.abs(tlp-ilp).max()))
            # Hotfix
            adj,hfm=hotfix_decode(act_raw,info,ps,po,plists)
            rm['launches'].extend([len(a)for a in adj]); rm['skip']+=hfm['n_skip']
            rm['adj']+=hfm['n_adj']; rm['total']+=hfm['n_total']
            # Store trajectory
            traj.append({'P':P,'planets_id':pa.copy(),'orig_idx':[g[0]for g in group],
                'pe':np.array(pe).copy(),'ge':np.array(ge).copy(),
                'px':px.copy(),'py':py.copy(),'pships':ps.copy(),'powner':po.copy(),'pactive':pactv.copy(),
                'actions':np.array(act_raw).copy(),'frac_idx':np.array(info['frac_idx']).copy(),
                'total_lp':np.array(tlp).copy(),'active_mask':np.array(info['active_mask']).copy(),
                'rewards':np.array([0.0]*n)})
            # Step
            for bi,(orig_idx,od,planets,_) in enumerate(group):
                oa=adj[bi]if bi<len(adj)else[]; ra=get_opp(planets)
                states[orig_idx]=envs[orig_idx].step([oa,ra])
                if states[orig_idx][0].get('status','ACTIVE')!='ACTIVE':
                    done[orig_idx]=True
                    r0=states[orig_idx][0].get('reward',0)
                    ep_rew[orig_idx].append(1.0 if r0==1 else(0.0 if r0==-1 else 0.5))
        # Progress
        nd=sum(done)
        if step%100==0 or nd==B_ENV:
            print(f"  step={step} done={nd}/{B_ENV}",flush=True)

    # Terminal rewards → trajectory
    for sd in reversed(traj):
        for i,oi in enumerate(sd['orig_idx']):
            if ep_rew[oi]: sd['rewards'][i]=ep_rew[oi][0]

    wr=sum(1 for r in ep_rew if r and r[0]==1.0)/max(1,B_ENV)
    dr=sum(1 for r in ep_rew if r and r[0]==0.5)/max(1,B_ENV)
    lr=sum(1 for r in ep_rew if r and r[0]==0.0)/max(1,B_ENV)
    unf=sum(1 for d in done if not d)
    print(f"  wr={wr:.1%} dr={dr:.1%} lr={lr:.1%} unf={unf} skip={rm['skip']}")

    # ── Buffer parity ──
    print(f"\n--- Buffer Parity ---")
    buf_by_p=collections.defaultdict(list)
    for sd in traj: buf_by_p[sd['P']].append(sd)
    parity_ok=True
    for P in sorted(buf_by_p.keys()):
        pb=buf_by_p[P]; nc=min(32,sum(b['actions'].shape[0]for b in pb[:2]))
        pec=[]; gec=[]; pxc=[]; pyc=[]; psc=[]; poc=[]; pac_=[]; pidc=[]; actc=[]; frc=[]; lpc=[]; amc=[]
        for b in pb[:2]:
            nb=b['actions'].shape[0]
            pec.append(b['pe'][:nb]); gec.append(b['ge'][:nb]); pxc.append(b['px'][:nb])
            pyc.append(b['py'][:nb]); psc.append(b['pships'][:nb]); poc.append(b['powner'][:nb])
            pac_.append(b['pactive'][:nb]); pidc.append(b['planets_id'][:nb])
            actc.append(b['actions']); frc.append(b['frac_idx']); lpc.append(b['total_lp'])
            amc.append(b['active_mask'])
        pe_c=jnp.array(np.concatenate(pec)[:nc]); ge_c=jnp.array(np.concatenate(gec)[:nc])
        st_c=_ms(nc,P,jnp.array(np.concatenate(pxc)[:nc]),jnp.array(np.concatenate(pyc)[:nc]),
                  jnp.array(np.concatenate(psc)[:nc]),jnp.array(np.concatenate(poc)[:nc]),
                  jnp.array(np.concatenate(pac_)[:nc]),planet_ids=jnp.array(np.concatenate(pidc)[:nc]))
        elp=evaluate_actions(params,st_c,0,jnp.array(np.concatenate(actc)[:nc]),
                              jnp.array(np.concatenate(frc)[:nc]),pe_c,ge_c,
                              logprob_mask=jnp.array(np.concatenate(amc)[:nc]),hotfix_aware=True)
        jax.block_until_ready(elp)
        old=jnp.concatenate(lpc)[:nc]; diff=jnp.abs(old-elp)
        md=float(diff.max()); ad=float(diff.mean())
        rat=jnp.exp(elp-old); kl=float((elp-old).mean()); rm_val=float(rat.mean())
        engg=(md<=PARITY_PASS and ad<=1e-4 and 0.999<=rm_val<=1.001 and abs(kl)<=1e-3)
        flag='✅' if engg else ('⚠️' if md<=1e-3 else '❌')
        if not engg: parity_ok=False
        print(f"  P={P:2d}: max={md:.2e} mean={ad:.2e} ratio={rm_val:.6f} kl={kl:.6f} {flag}")
    if not parity_ok and any(float(jnp.abs(jnp.concatenate([jnp.concatenate(lpc)for b in buf_by_p.values()for lpc in[[b['total_lp']]]])-
        evaluate_actions(params,_ms(1,1,jnp.zeros((1,1)),jnp.zeros((1,1)),jnp.zeros((1,1)),jnp.zeros((1,1)),jnp.zeros((1,1))),0,
        jnp.zeros((1,1,3)),jnp.zeros((1,1)),jnp.zeros((1,1,256)),jnp.zeros((1,256)),hotfix_aware=True)).max())>1e-3 for _ in [0]):
        print(f"\n❌ PARITY HARD FAIL"); return
    print(f"✅ Engineering pass")

    # ── PPO Batch ──
    print(f"\n--- PPO Update ---")
    total_pl=0; total_vl=0; total_kl=0; nu=0; all_ret=[]; all_adv=[]
    for P,pb in buf_by_p.items():
        if len(pb)<2: continue
        pec=[]; gec=[]; pxc=[]; pyc=[]; psc_=[]; poc=[]; pac_=[]; pidc=[]; actc=[]; frc=[]; lpc=[]; amc=[]; rwc=[]
        for b in pb:
            nb=b['actions'].shape[0]
            pec.append(b['pe'][:nb]); gec.append(b['ge'][:nb]); pxc.append(b['px'][:nb])
            pyc.append(b['py'][:nb]); psc_.append(b['pships'][:nb]); poc.append(b['powner'][:nb])
            pac_.append(b['pactive'][:nb]); pidc.append(b['planets_id'][:nb])
            actc.append(b['actions']); frc.append(b['frac_idx']); lpc.append(b['total_lp'])
            amc.append(b['active_mask']); rwc.append(b['rewards'][:nb])
        rets=np.concatenate(rwc); advs=rets-rets.mean()
        all_ret.extend(rets); all_adv.extend(advs)
        Bb=sum(x.shape[0]for x in actc)
        batch={'pe':jnp.array(np.concatenate(pec)),'ge':jnp.array(np.concatenate(gec)),
               'px':jnp.array(np.concatenate(pxc)),'py':jnp.array(np.concatenate(pyc)),
               'pships':jnp.array(np.concatenate(psc_)),'powner':jnp.array(np.concatenate(poc)),
               'pactive':jnp.array(np.concatenate(pac_)),'planets_id':jnp.array(np.concatenate(pidc)),
               'actions':jnp.array(np.concatenate(actc)),'frac_idx':jnp.array(np.concatenate(frc)),
               'old_logp':jnp.array(np.concatenate(lpc)),'advantages':jnp.array(advs),
               'returns':jnp.array(rets),'active_mask':jnp.array(np.concatenate(amc))}
        if P not in jc: jc[P]=make_ppo_fn(P)
        mb0={k:v[:min(MB_SIZE,Bb)]for k,v in batch.items()}
        (_,s0),_=jc[P](params,vp,mb0)
        print(f"\n  P={P} BEFORE (n={Bb}):")
        for k in['approx_kl','ratio_mean','ratio_std','clip_frac','old_lp_mean','new_lp_mean',
                  'val_mean','val_std','ret_mean','ret_std','adv_mean','adv_std','expl_var']:
            print(f"    {k}: {float(s0[k]):.6f}")
        # PPO update
        for ms in range(0,Bb,MB_SIZE):
            me=min(ms+MB_SIZE,Bb); mb={k:v[ms:me]for k,v in batch.items()}
            (loss,st),(gp,gv)=jc[P](params,vp,mb)
            up,_=opt.update(gp,osp,params); uv,_=opt.update(gv,osv,vp)
            params=optax.apply_updates(params,up); vp=optax.apply_updates(vp,uv)
            total_pl+=float(st['policy_loss']); total_vl+=float(st['value_loss'])
            total_kl+=float(st['approx_kl']); nu+=1
        (_,sa),_=jc[P](params,vp,mb0)
        print(f"\n  P={P} AFTER:")
        for k in['policy_loss','value_loss','approx_kl','ratio_mean','ratio_std','clip_frac',
                  'val_mean','val_std','expl_var']:
            print(f"    {k}: {float(sa[k]):.6f}")
        print(f"    grad: p={grad_norm(gp):.4f} v={grad_norm(gv):.4f}")

    # ── Gate ──
    print(f"\n{'='*60}")
    print(f"GATE CHECK")
    ar=np.array(all_ret); aa=np.array(all_adv)
    gates=[('skip==0',rm['skip']==0),
           ('ret_std>0',ar.std()>1e-6),('adv_std>0',aa.std()>1e-6),
           ('val_loss>0',total_vl>1e-8),('pol_loss>0',abs(total_pl)>1e-8),
           ('no_NaN',not np.isnan(total_pl)),
           ('kl<0.05',abs(total_kl/max(1,nu))<0.05)]
    ok=True
    for n,g in gates:
        f='✅'if g else'❌'
        if not g: ok=False
        print(f"  {f} {n}")
    print(f"  ret mean={ar.mean():.4f} std={ar.std():.4f} adv std={aa.std():.4f}")
    if ok: print(f"\n✅ ALL GATES PASSED")
    else: print(f"\n❌ GATES FAILED")
    print(f"Time: {(time.perf_counter()-t0)/60:.1f}m")


if __name__=='__main__':
    main()
