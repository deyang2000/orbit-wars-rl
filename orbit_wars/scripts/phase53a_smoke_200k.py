#!/usr/bin/env python3
"""Phase 53A: 0.2M step PPO Smoke — lockstep batch rollout + hotfix decoder."""
import collections, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
OUT = f'{_ROOT}/checkpoints/phase53a_smoke_200k'; os.makedirs(OUT, exist_ok=True)

B_ENV = 32; MAX_STEPS = 512; MB_SIZE = 256; M = 10
TOTAL_STEPS = 50_000
LR = 1e-5; CLIP_EPS = 0.1; ENT_COEF = 0.001; VF_COEF = 0.5
MAX_SEND_FRAC = 1.0
EVAL_EVERY = 50_000; SAVE_EVERY = 50_000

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


def run_rollout(params, vp, ep):
    """Single lockstep rollout, returns trajectories + metrics."""
    from kaggle_environments import make as kgo_make
    rc={}
    envs=[kgo_make('orbit_wars',debug=False)for _ in range(B_ENV)]
    states=[e.reset(num_agents=2)for e in envs]
    done=[False]*B_ENV;traj=[];ep_rew=[0.0]*B_ENV;outcomes=['?']*B_ENV
    rm={'skip':0,'adj':0,'total':0}
    for step in range(MAX_STEPS):
        active=[i for i in range(B_ENV)if not done[i]]
        if not active:break
        groups=collections.defaultdict(list)
        for i in active:
            obs=states[i][0];od=obs.get('observation',obs);pl=od.get('planets',[])
            P=len(pl)
            if P>0:groups[P].append((i,od,pl))
        for P,group in groups.items():
            n=len(group)
            pa=np.full((n,P),-1,np.int32);po=np.full((n,P),-1,np.int32)
            px=np.zeros((n,P),np.float32);py=np.zeros((n,P),np.float32)
            ps_arr=np.zeros((n,P),np.float32);pp=np.zeros((n,P),np.float32)
            pr=np.zeros((n,P),np.float32);pactv=np.ones((n,P),bool)
            pix=np.zeros((n,P),np.float32);piy=np.zeros((n,P),np.float32);plists=[]
            for bi,(orig_idx,od,planets)in enumerate(group):
                plists.append(planets)
                for i,p in enumerate(planets):
                    pa[bi,i]=int(p[0]);po[bi,i]=int(p[1]);px[bi,i]=float(p[2]);py[bi,i]=float(p[3])
                    pr[bi,i]=float(p[4])if len(p)>4 else 5;ps_arr[bi,i]=float(p[5])if len(p)>5 else 0
                    pp[bi,i]=float(p[6])if len(p)>6 else 3;pactv[bi,i]=True;pix[bi,i]=px[bi,i];piy[bi,i]=py[bi,i]
            st=_ms(n,P,px,py,ps_arr, po,pactv,pids=jnp.array(pa))
            pf=extract_planet_features(st);gf=extract_global_features(st,0);pe_arr,ge_arr=_encode(ep,pf,gf)
            key=jax.random.PRNGKey(hash((P,n,step))%(2**31))
            if P not in rc:
                @jax.jit
                def _rf(_s,_pe,_ge,_k):
                    return sample_actions(params,_s,0,_k,planet_emb=_pe,global_emb=_ge,hotfix_aware=True)
                _=_rf(st,pe_arr,ge_arr,key);jax.block_until_ready(_);rc[P]=_rf
            act_raw,tlp,_,info=rc[P](st,pe_arr,ge_arr,key)
            adj,hfm=hotfix_decode(act_raw,info,ps_arr, po,plists)
            rm['skip']+=hfm['n_skip'];rm['adj']+=hfm['n_adj'];rm['total']+=hfm['n_total']
            traj.append({'P':P,'planets_id':pa.copy(),'orig_idx':[g[0]for g in group],
                'pe':np.array(pe_arr).copy(),'ge':np.array(ge_arr).copy(),
                'px':px.copy(),'py':py.copy(),'pships':ps_arr.copy(),'powner':po.copy(),'pactive':pactv.copy(),
                'actions':np.array(act_raw).copy(),'frac_idx':np.array(info['frac_idx']).copy(),
                'total_lp':np.array(tlp).copy(),'active_mask':np.array(info['active_mask']).copy(),
                'src_idx':np.array(info['src_idx']).copy(),'tgt_idx':np.array(info['tgt_idx']).copy(),
                'rewards':np.array([0.0]*n),'dones':np.array([False]*n)})
            for bi,(orig_idx,od,planets)in enumerate(group):
                oa=adj[bi]if bi<len(adj)else[];ra=get_opp(planets)
                states[orig_idx]=envs[orig_idx].step([oa,ra])
                if states[orig_idx][0].get('status','ACTIVE')!='ACTIVE':
                    done[orig_idx]=True
                    r0=states[orig_idx][0].get('reward',0)
                    ep_rew[orig_idx]=1.0 if r0==1 else(0.0 if r0==-1 else 0.5)
                    outcomes[orig_idx]='W'if r0==1 else('L'if r0==-1 else'D')
    for sd in reversed(traj):
        for i,oi in enumerate(sd['orig_idx']):sd['rewards'][i]=ep_rew[oi];sd['dones'][i]=done[oi]
    wins=sum(1 for o in outcomes if o=='W');draws=sum(1 for o in outcomes if o=='D')
    losses=sum(1 for o in outcomes if o=='L');unf=sum(1 for d in done if not d)
    return traj,rm,{'wins':wins,'draws':draws,'losses':losses,'unf':unf}


def ppo_update(params, vp, osp, osv, traj):
    """Run one PPO epoch over trajectory buffer."""
    opt=optax.chain(optax.clip_by_global_norm(0.5),optax.adam(LR))
    jc={}
    buf_by_p=collections.defaultdict(list)
    for sd in traj:buf_by_p[sd['P']].append(sd)
    metrics={'policy_loss':0,'value_loss':0,'kl':0,'n_updates':0,'grad_p':0,'grad_v':0}
    all_ret=[];all_adv=[]
    for P,pb in buf_by_p.items():
        if len(pb)<2:continue
        pec=[];gec=[];pxc=[];pyc=[];psc=[];poc=[];pac_=[];pidc=[];actc=[];frc=[];lpc=[];amc=[];rwc=[];scc=[];tcc=[]
        for b in pb:
            nb=b['actions'].shape[0]
            pec.append(b['pe'][:nb]);gec.append(b['ge'][:nb]);pxc.append(b['px'][:nb]);pyc.append(b['py'][:nb])
            psc.append(b['pships'][:nb]);poc.append(b['powner'][:nb]);pac_.append(b['pactive'][:nb])
            pidc.append(b['planets_id'][:nb]);actc.append(b['actions']);frc.append(b['frac_idx'])
            lpc.append(b['total_lp']);amc.append(b['active_mask']);rwc.append(b['rewards'][:nb])
            scc.append(b['src_idx'][:nb]);tcc.append(b['tgt_idx'][:nb])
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
               'tgt_idx':jnp.array(np.concatenate(tcc))}
        if P not in jc:jc[P]=make_ppo_fn(P)
        for ms in range(0,Bb,MB_SIZE):
            me=min(ms+MB_SIZE,Bb);mb={k:v[ms:me]for k,v in batch.items()}
            (loss,st),(gp,gv)=jc[P](params,vp,mb)
            up,_=opt.update(gp,osp,params);uv,_=opt.update(gv,osv,vp)
            params=optax.apply_updates(params,up);vp=optax.apply_updates(vp,uv)
            metrics['policy_loss']+=float(st['policy_loss']);metrics['value_loss']+=float(st['value_loss'])
            metrics['kl']+=float(st['approx_kl']);metrics['n_updates']+=1
            metrics['grad_p']+=grad_norm(gp);metrics['grad_v']+=grad_norm(gv)
    nu=max(1,metrics['n_updates'])
    for k in['policy_loss','value_loss','kl','grad_p','grad_v']:metrics[k]/=nu
    metrics['ret_mean']=np.mean(all_ret);metrics['ret_std']=np.std(all_ret)
    metrics['adv_std']=np.std(all_adv)
    return params,vp,osp,osv,metrics


def main():
    print(f"=== Phase 53A: 0.2M PPO Smoke ===")
    print(f"B={B_ENV} TOTAL={TOTAL_STEPS} LR={LR}")
    t0=time.perf_counter()
    with open(INIT_CKPT,'rb')as f:params=pickle.load(f)
    vp=init_value_params(jax.random.PRNGKey(123))
    ep=init_policy_params(jax.random.PRNGKey(99),num_slots=8)
    opt=optax.chain(optax.clip_by_global_norm(0.5),optax.adam(LR))
    osp=opt.init(params);osv=opt.init(vp)
    steps_done=0;epoch=0

    while steps_done<TOTAL_STEPS:
        epoch+=1;t1=time.perf_counter()
        traj,rm,outcomes=run_rollout(params,vp,ep)
        roll_steps=B_ENV*(MAX_STEPS//10)# approximate
        params,vp,osp,osv,pp_metrics=ppo_update(params,vp,osp,osv,traj)
        steps_done+=B_ENV;dt=time.perf_counter()-t1

        print(f"epoch={epoch:3d} steps={steps_done:>8d} "
              f"W={outcomes['wins']} L={outcomes['losses']} D={outcomes['draws']} "
              f"skip={rm['skip']} WR={outcomes['wins']/B_ENV:.0%} "
              f"pl={pp_metrics['policy_loss']:.4f} vl={pp_metrics['value_loss']:.4f} "
              f"kl={pp_metrics['kl']:.4f} adv_std={pp_metrics['adv_std']:.3f} "
              f"gp={pp_metrics['grad_p']:.2f} ({dt:.0f}s)",
              flush=True)

        if steps_done%SAVE_EVERY==0:
            with open(f'{OUT}/params_step_{steps_done:07d}.pkl','wb')as f:pickle.dump(params,f)
            print(f"  [saved checkpoint]",flush=True)

    with open(f'{OUT}/bc_best.pkl','wb')as f:pickle.dump(params,f)
    dt=(time.perf_counter()-t0)/60
    print(f"\nDone in {dt:.0f}m. Saved: {OUT}/bc_best.pkl")


if __name__=='__main__':
    main()
