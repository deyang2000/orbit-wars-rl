#!/usr/bin/env python3
"""Phase 52H Quick: B=16, single P=32 — fast budget-seq BC verification."""
import sys,os,json,math,collections,time,pickle
import jax,jax.numpy as jnp,numpy as np,optax
sys.path.insert(0,'/mnt/data1/orbit_wars');sys.path.insert(0,'/mnt/data1/orbit_wars/src')
from src.jax_env.orbit_wars_jax import EnvState,stack_env_states
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features,extract_global_features
from src.jax_rl.policy import init_policy_params,_encode

TRACES=['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
        'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
        'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']
MAX_S=20000;B=16;EPOCHS=3;LR=3e-4;M=12;P_T=32
OUT='checkpoints/phase52h_quick';os.makedirs(OUT,exist_ok=True)

def make_state(planets):
    P=len(planets)
    pid=np.full((1,P),-1,np.int32);pown=np.full((1,P),-1,np.int32)
    px=np.zeros((1,P),np.float32);py=np.zeros((1,P),np.float32);pr=np.zeros((1,P),np.float32)
    ps=np.zeros((1,P),np.float32);pp=np.zeros((1,P),np.float32);pact=np.zeros((1,P),bool)
    pix=np.zeros((1,P),np.float32);piy=np.zeros((1,P),np.float32)
    for i,p in enumerate(planets):
        if i>=P: break;pid[0,i]=int(p[0]);pown[0,i]=int(p[1])
        px[0,i]=float(p[2]);py[0,i]=float(p[3]);pr[0,i]=float(p[4]) if len(p)>4 else 5.0
        ps[0,i]=float(p[5]) if len(p)>5 else 0.0;pp[0,i]=float(p[6]) if len(p)>6 else 3.0
        pact[0,i]=True;pix[0,i]=px[0,i];piy[0,i]=py[0,i]
    return EnvState(planets_id=pid,planets_owner=pown,planets_x=px,planets_y=py,planets_radius=pr,
        planets_ships=ps,planets_production=pp,planets_active=pact,
        planets_initial_x=pix,planets_initial_y=piy,
        comet_planet_ids=np.full((1,0,4,0),-1,np.int32),
        comet_path_x=np.zeros((1,0,4,0),np.float32),comet_path_y=np.zeros((1,0,4,0),np.float32),
        comet_path_len=np.zeros((1,0),np.int32),comet_ships=np.zeros((1,0),np.float32),
        comet_spawn_step=np.zeros((1,0),np.int32),comet_path_index=np.zeros((1,0),np.int32),
        fleets_id=np.full((1,1),-1,np.int32),fleets_owner=np.full((1,1),-1,np.int32),
        fleets_x=np.zeros((1,1),np.float32),fleets_y=np.zeros((1,1),np.float32),
        fleets_angle=np.zeros((1,1),np.float32),fleets_ships=np.zeros((1,1),np.float32),
        fleets_from_planet=np.zeros((1,1),np.int32),fleets_active=np.zeros((1,1),bool),
        step=np.zeros((1,),np.int32),done=np.zeros((1,),bool),winner=np.zeros((1,),np.int32),
        next_fleet_id=np.zeros((1,),np.int32),angular_velocity=np.array([0.035],np.float32),
        max_ship_speed=np.array([10.0],np.float32),episode_steps=np.array([300],np.int32))

def main():
    print(f'Phase52H Quick: B={B} P={P_T} M={M}')
    group=[];total=0;t0=time.perf_counter()
    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if total>=MAX_S: break
                line=line.strip()
                if not line: continue
                d=json.loads(line)
                planets=d.get('planets',[])
                moves=d.get('expert_moves',[])
                if len(planets)!=P_T or len(moves)<2: continue
                pid_to_idx={int(p[0]):i for i,p in enumerate(planets)}
                p_ships={int(p[0]):float(p[5]) if len(p)>5 else 0 for p in planets}
                p_pos={int(p[0]):(float(p[2]),float(p[3])) if len(p)>3 else (0,0) for p in planets}
                st=make_state(planets);init_b=init_budget(st,0);budget_np=np.array(init_b[0])
                launches=[]
                for m in moves:
                    if len(m)<3: continue
                    sid,ang,ships=int(m[0]),float(m[1]),float(m[2])
                    if sid<0 or ships<1: continue
                    xy=p_pos.get(sid)
                    if xy is None: continue
                    bt,bd=None,float('inf')
                    for p in planets:
                        tid=int(p[0])
                        if tid==sid: continue
                        tx,ty=p_pos[tid]
                        ta=math.atan2(ty-xy[1],tx-xy[0])
                        ad=abs(ta-ang);ad=min(ad,6.2832-ad)
                        if ad<bd:
                            bd=ad
                            bt=tid
                    if bt is None: continue
                    frac=min(1.0,ships/max(1.0,p_ships.get(sid,ships)))
                    fi=int(np.argmin(np.abs(FRAC_BINS-frac)));launches.append((sid,bt,fi))
                if not launches: continue
                n=min(len(launches),M);bs=np.zeros((M,P_T),np.float32);bs[0]=budget_np
                pi=np.full(M,-1,np.int32);fi_arr=np.zeros(M,np.int32)
                sm=np.zeros(M,np.float32);fm=np.zeros(M,np.float32)
                for pos in range(n):
                    sid,tid,fi=launches[pos];si=pid_to_idx.get(sid,-1);ti=pid_to_idx.get(tid,-1)
                    if si<0 or ti<0: continue
                    pi[pos]=si*P_T+ti;fi_arr[pos]=fi;sm[pos]=1.0;fm[pos]=1.0
                    ss=float(FRAC_BINS[fi]*budget_np[si]);budget_np[si]=max(0,budget_np[si]-ss)
                    if pos+1<M: bs[pos+1]=budget_np.copy()
                if n<M: pi[n]=P_T*P_T;sm[n]=1.0
                group.append((st,bs,pi,fi_arr,sm,fm,n));total+=1
        print(f'  {os.path.basename(fp)}: {total}')
    print(f'  {total} samples in {time.perf_counter()-t0:.0f}s')

    params=init_pair_policy_params(jax.random.PRNGKey(42))
    ep=init_policy_params(jax.random.PRNGKey(99),num_slots=8)
    opt=optax.adam(LR);os_=opt.init(params);STOP=P_T*P_T

    print(f'Compiling (B={B})...');t0=time.perf_counter()
    @jax.jit
    def loss_fn(p,pe2,ge2,st_b2,bgt2,pid2,fid2,sm2,fm2):
        sts=[]
        for bi2 in range(B):
            ts=jnp.zeros((),jnp.float32)
            for pos in range(M):
                sm_val=sm2[bi2,pos];bgt=bgt2[bi2,pos][None,:]
                sti=jax.tree.map(lambda x:x[bi2:bi2+1],st_b2)
                pl,sl=compute_pair_logits(p,pe2[bi2:bi2+1],ge2[bi2:bi2+1],sti,0,bgt)
                al=jnp.concatenate([pl.reshape(1,STOP),sl[:,None]],-1)
                alp=jax.nn.log_softmax(al,-1)
                pt=jnp.clip(pid2[bi2,pos],0,STOP);ts+=sm_val*(-alp[0,pt])
                pv=pid2[bi2,pos];ip=(pv!=STOP).astype(jnp.float32);fv=fm2[bi2,pos]*ip
                si=jnp.clip(pv//P_T,0,P_T-1);ti=jnp.clip(pv%P_T,0,P_T-1)
                fl=compute_fraction_logits(p,pe2[bi2:bi2+1],jnp.array([si]),jnp.array([ti]))
                flp=jax.nn.log_softmax(fl,-1)
                ts+=sm_val*jnp.where(fv>0.5,-flp[0,jnp.clip(fid2[bi2,pos],0,N_FRAC-1)],0.0)
            sts.append(ts/M)
        return jnp.stack(sts).mean()

    bi=np.arange(B);batch=[group[i] for i in bi]
    st_b=stack_env_states([x[0] for x in batch]);bgt_b=np.stack([x[1] for x in batch])
    pid_b=np.array([x[2] for x in batch],np.int32);fid_b=np.array([x[3] for x in batch],np.int32)
    sm_b=np.array([x[4] for x in batch],np.float32);fm_b=np.array([x[5] for x in batch],np.float32)
    pf=extract_planet_features(st_b);gf=extract_global_features(st_b,0);pe,ge=_encode(ep,pf,gf)
    lv=loss_fn(params,pe,ge,st_b,jnp.array(bgt_b),jnp.array(pid_b),jnp.array(fid_b),jnp.array(sm_b),jnp.array(fm_b))
    print(f'  Compiled in {time.perf_counter()-t0:.0f}s | init loss={float(lv):.4f}')

    print(f'Training {EPOCHS} epochs...')
    best_loss=float('inf')
    for epoch in range(EPOCHS):
        t0=time.perf_counter();total_l=0.0;n_b=0
        for s in range(0,len(group)-B+1,B):
            bi=np.arange(s,s+B);batch=[group[i] for i in bi]
            st_b=stack_env_states([x[0] for x in batch]);bgt_b=np.stack([x[1] for x in batch])
            pid_b=np.array([x[2] for x in batch],np.int32);fid_b=np.array([x[3] for x in batch],np.int32)
            sm_b=np.array([x[4] for x in batch],np.float32);fm_b=np.array([x[5] for x in batch],np.float32)
            pf=extract_planet_features(st_b);gf=extract_global_features(st_b,0);pe,ge=_encode(ep,pf,gf)
            lv,g=jax.value_and_grad(loss_fn)(params,pe,ge,st_b,jnp.array(bgt_b),jnp.array(pid_b),jnp.array(fid_b),jnp.array(sm_b),jnp.array(fm_b))
            u,nos=opt.update(g,os_,params);params=optax.apply_updates(params,u);os_=nos
            total_l+=float(lv);n_b+=1
        avg_l=total_l/max(1,n_b);dt=time.perf_counter()-t0
        mark=' *' if avg_l<best_loss else ''
        if avg_l<best_loss: best_loss=avg_l
        print(f'  {epoch+1}/{EPOCHS} loss={avg_l:.4f}{mark} {dt:.0f}s',flush=True)
        with open(f'{OUT}/bc_epoch{epoch+1}.pkl','wb') as f: pickle.dump(params,f)
    print(f'Done. loss={best_loss:.4f}')

if __name__=='__main__': main()
