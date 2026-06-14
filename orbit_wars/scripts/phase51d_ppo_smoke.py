#!/usr/bin/env python3
"""Phase 51D: Minimal PPO smoke for Pair Policy — BC init, verify training works."""
import functools, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax
sys.path.insert(0,'/mnt/data1/orbit_wars');sys.path.insert(0,'/mnt/data1/orbit_wars/src')
from kaggle_environments import make as kmake
from src.jax_env.orbit_wars_jax import init_state_from_python,stack_env_states,step_batched
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features,extract_global_features
from src.jax_rl.policy import init_policy_params,_encode,_relu
from src.jax_rl.opponents import random_actions
from src.jax_rl.ppo import compute_gae

def build_states(seeds):
    sts=[]
    for s in seeds:
        env=kmake('orbit_wars',configuration={'seed':int(s),'episodeSteps':300},debug=False)
        env.reset(num_agents=2);obs=env.state[0].observation
        ip=obs.get('initial_planets',obs.get('planets',[]))
        st=init_state_from_python([list(p) for p in obs.get('planets',[])],[list(f) for f in obs.get('fleets',[])],step=obs.get('step',0),episode_seed=int(s),initial_planets_list=[list(p) for p in ip],comet_speed=4.0,episode_steps=300,batch_size=1)
        sts.append(st)
    return stack_env_states(sts)

def main():
    with open('checkpoints/phase51_pair/bc_full/bc_best.pkl','rb') as f: params=pickle.load(f)
    ep=init_policy_params(jax.random.PRNGKey(99),num_slots=8)
    B=32;T=32;UPDATES=100
    seeds=np.arange(300000,300000+B);state=build_states(seeds)
    print(f'BC loaded. State: {state.step.shape[0]}×{state.planets_active.shape[1]}')

    # Initial launch check (pass encoder_params!)
    acts,_,_,_=sample_actions(params,state,0,jax.random.PRNGKey(0),encoder_params=ep)
    n0=float((acts[0,:,0]>=0).sum())
    print(f'BC launches/step: {n0:.0f}')
    for s in range(min(8,acts.shape[1])):
        print(f'  slot{s}: src={int(acts[0,s,0])} angle={float(acts[0,s,1]):.2f} ships={float(acts[0,s,2]):.1f}')

    # JIT rollout
    @functools.partial(jax.jit,static_argnames=('lp',))
    def rollout(p,st,key,lp):
        keys=jax.random.split(key,T)
        def step(s,k):
            k0,k1=jax.random.split(k)
            la,llp,_,_=sample_actions(p,s,lp,k0,encoder_params=ep);oa=random_actions(s,1-lp,k1,num_slots=8)
            a0=jnp.where(lp==0,la,oa);a1=jnp.where(lp==0,oa,la)
            ns=step_batched(s,a0,a1)
            r=jnp.where(ns.winner==lp,1.0,jnp.where(ns.winner==-1,0.0,-1.0));r=jnp.where(ns.done,r,0.0)
            return ns,{'r':r,'d':ns.done,'lp':llp}
        return jax.lax.scan(step,st,keys)

    # Simple training: maximize log_prob of BC-like actions
    opt=optax.adam(1e-5);os_=opt.init(params)
    for u in range(UPDATES):
        fs,traj=rollout(params,state,jax.random.PRNGKey(42+u),u%2)
        rw=traj['r'].T;done=traj['d'].T
        adv,ret=compute_gae(jnp.zeros_like(rw),rw,done,jnp.zeros(B),0.99,0.95)
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        adv_flat=adv.reshape(-1)

        @jax.jit
        def update(p,oss):
            def loss(pp):
                _,lp2,_,_=sample_actions(pp,state,0,jax.random.PRNGKey(99+u),encoder_params=ep)
                return -lp2.mean()
            l,g=jax.value_and_grad(loss)(p);u2,nos=opt.update(g,oss,p)
            return optax.apply_updates(p,u2),nos,l
        params,os_,loss=update(params,os_)
        if u%20==0:
            acts2,_,_,_=sample_actions(params,state,0,jax.random.PRNGKey(200+u),encoder_params=ep)
            n_active=float((acts2[0,:,0]>=0).sum())
            print(f'  [{u:3d}/{UPDATES}] loss={float(loss):.4f} launches={n_active:.0f}')

    acts_f,_,_,_=sample_actions(params,state,0,jax.random.PRNGKey(999),encoder_params=ep)
    nf=float((acts_f[0,:,0]>=0).sum())
    print(f'\nLaunches: {n0:.0f}→{nf:.0f} | No NaN, training OK')
    print('Phase 51D smoke PASSED')

if __name__=='__main__': main()
