#!/usr/bin/env python3
"""Quick sanity: B=4, MAX_L=12, same P — does loss match debug harness?"""
import sys,os,json,math,collections
import jax,jax.numpy as jnp,numpy as np
sys.path.insert(0,'/mnt/data1/orbit_wars');sys.path.insert(0,'/mnt/data1/orbit_wars/src')
from src.jax_rl.pair_policy import *
from src.jax_env.orbit_wars_jax import EnvState,stack_env_states
from src.jax_rl.features import extract_planet_features,extract_global_features
from src.jax_rl.policy import init_policy_params,_encode

B=4; MAX_L=12; target_P=24
fp='data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl'

def make_state(planets):
    P=len(planets)
    pid=np.full((1,P),-1,dtype=np.int32);pown=np.full((1,P),-1,dtype=np.int32)
    px=np.zeros((1,P),dtype=np.float32);py=np.zeros((1,P),dtype=np.float32)
    pr=np.zeros((1,P),dtype=np.float32);ps=np.zeros((1,P),dtype=np.float32)
    pp=np.zeros((1,P),dtype=np.float32);pact=np.zeros((1,P),dtype=bool)
    pix=np.zeros((1,P),dtype=np.float32);piy=np.zeros((1,P),dtype=np.float32)
    for i,p in enumerate(planets):
        if i>=P: break;pid[0,i]=int(p[0]);pown[0,i]=int(p[1]);px[0,i]=float(p[2]);py[0,i]=float(p[3])
        pr[0,i]=float(p[4]) if len(p)>4 else 5.0;ps[0,i]=float(p[5]) if len(p)>5 else 0.0
        pp[0,i]=float(p[6]) if len(p)>6 else 3.0;pact[0,i]=True;pix[0,i]=px[0,i];piy[0,i]=py[0,i]
    return EnvState(planets_id=pid,planets_owner=pown,planets_x=px,planets_y=py,planets_radius=pr,planets_ships=ps,planets_production=pp,planets_active=pact,planets_initial_x=pix,planets_initial_y=piy,comet_planet_ids=np.full((1,0,4,0),-1,dtype=np.int32),comet_path_x=np.zeros((1,0,4,0),dtype=np.float32),comet_path_y=np.zeros((1,0,4,0),dtype=np.float32),comet_path_len=np.zeros((1,0),dtype=np.int32),comet_ships=np.zeros((1,0),dtype=np.float32),comet_spawn_step=np.zeros((1,0),dtype=np.int32),comet_path_index=np.zeros((1,0),dtype=np.int32),fleets_id=np.full((1,1),-1,dtype=np.int32),fleets_owner=np.full((1,1),-1,dtype=np.int32),fleets_x=np.zeros((1,1),dtype=np.float32),fleets_y=np.zeros((1,1),dtype=np.float32),fleets_angle=np.zeros((1,1),dtype=np.float32),fleets_ships=np.zeros((1,1),dtype=np.float32),fleets_from_planet=np.zeros((1,1),dtype=np.int32),fleets_active=np.zeros((1,1),dtype=bool),step=np.zeros((1,),dtype=np.int32),done=np.zeros((1,),dtype=bool),winner=np.zeros((1,),dtype=np.int32),next_fleet_id=np.zeros((1,),dtype=np.int32),angular_velocity=np.array([0.035],dtype=np.float32),max_ship_speed=np.array([10.0],dtype=np.float32),episode_steps=np.array([300],dtype=np.int32))

samples=[]
with open(fp) as f:
    for line in f:
        if len(samples)>=B: break
        d=json.loads(line.strip());planets=d.get('planets',[]);moves=d.get('expert_moves',[])
        if len(planets)==target_P and len(moves)>=2: samples.append((planets,moves))

print(f'Loaded {len(samples)} samples, P={target_P}')

group_data=[]
for planets,moves in samples:
    P=len(planets);pid_to_idx={int(p[0]):i for i,p in enumerate(planets)}
    p_ships={int(p[0]):float(p[5]) if len(p)>5 else 0 for p in planets}
    p_pos={int(p[0]):(float(p[2]),float(p[3])) if len(p)>3 else (0,0) for p in planets}
    st=make_state(planets);init_b=init_budget(st,0);budget_np=np.array(init_b[0])
    launches=[]
    for m in moves:
        if len(m)<3: continue
        sid2,ang,ships=int(m[0]),float(m[1]),float(m[2])
        if sid2<0 or ships<1: continue
        xy=p_pos.get(sid2)
        if xy is None: continue
        bt,bd=None,float('inf')
        for p in planets:
            tid=int(p[0])
            if tid==sid2: continue
            tx,ty=p_pos[tid];ta=math.atan2(ty-xy[1],tx-xy[0]);ad=abs(ta-ang);ad=min(ad,6.2832-ad)
            if ad<bd: bd=ad;bt=tid
        if bt is None: continue
        frac=min(1.0,ships/max(1.0,p_ships.get(sid2,ships)));fi=int(np.argmin(np.abs(FRAC_BINS-frac)))
        launches.append((sid2,bt,fi))
    n=min(len(launches),MAX_L)
    budget_seq=np.zeros((MAX_L,P),dtype=np.float32);budget_seq[0]=budget_np
    pair_ids=np.full(MAX_L,-1,dtype=np.int32);frac_ids=np.zeros(MAX_L,dtype=np.int32)
    step_mask=np.zeros(MAX_L,dtype=np.float32);frac_mask=np.zeros(MAX_L,dtype=np.float32)
    for pos in range(n):
        sid2,tid,fi=launches[pos];si=pid_to_idx.get(sid2,-1);ti=pid_to_idx.get(tid,-1)
        if si<0 or ti<0: continue
        pair_ids[pos]=si*P+ti;frac_ids[pos]=fi;step_mask[pos]=1.0;frac_mask[pos]=1.0
        ships_sent=float(FRAC_BINS[fi]*budget_np[si]);budget_np[si]=max(0,budget_np[si]-ships_sent)
        if pos+1<MAX_L: budget_seq[pos+1]=budget_np.copy()
    if n<MAX_L: pair_ids[n]=P*P;step_mask[n]=1.0
    group_data.append((st,budget_seq,pair_ids,frac_ids,step_mask,frac_mask,n))

st_b=stack_env_states([x[0] for x in group_data])
bgt_b=np.stack([x[1] for x in group_data])
pid_b=np.array([x[2] for x in group_data],dtype=np.int32)
fid_b=np.array([x[3] for x in group_data],dtype=np.int32)
sm_b=np.array([x[4] for x in group_data],dtype=np.float32)
fm_b=np.array([x[5] for x in group_data],dtype=np.float32)
ns=[x[6] for x in group_data]; STOP_IDX=target_P*target_P

params=init_pair_policy_params(jax.random.PRNGKey(42));ep=init_policy_params(jax.random.PRNGKey(99),num_slots=8)
pf=extract_planet_features(st_b);gf=extract_global_features(st_b,0);pe,ge=_encode(ep,pf,gf)

# Manual CE
total_ce=0.0
for bi in range(B):
    for pos in range(MAX_L):
        sm=sm_b[bi,pos]
        if sm==0: continue
        bgt=jnp.array(bgt_b[bi,pos])[None,:]
        st_i=jax.tree.map(lambda x:x[bi:bi+1],st_b)
        pl,sl=compute_pair_logits(params,pe[bi:bi+1],ge[bi:bi+1],st_i,0,bgt)
        all_l=jnp.concatenate([pl.reshape(1,target_P*target_P),sl[:,None]],-1)
        all_lp=jax.nn.log_softmax(all_l,-1)
        pt=int(np.clip(pid_b[bi,pos],0,target_P*target_P))
        ce=-float(all_lp[0,pt])
        total_ce+=ce
        if bi==0 and pos<5:
            pid_val=int(pid_b[bi,pos]);is_stop=(pid_val==STOP_IDX)
            n_valid=int((pl[0]>-1e8).sum())
            masked=(not is_stop) and float(pl[0].reshape(-1)[pt])<-1e8
            print(f'  b0p{pos}: CE={ce:.2f} stop={is_stop} n_valid={n_valid} masked={masked}')

avg_ce=total_ce/(B*MAX_L)
print(f'Avg CE: {avg_ce:.2f} (expected ~{math.log(target_P*target_P+1):.1f})')
print(f'Normal' if avg_ce<20 else f'ABNORMAL: {avg_ce:.0f}')
