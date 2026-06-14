#!/usr/bin/env python3
"""Quick loss trace: check if loss explodes after gradient steps."""
import collections, json, math, os, sys, time
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
          'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
          'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']
MAX_SAMPLES = 50000; B = 32; M = 12; LR = 3e-4

# Copy _make_minimal_state from prepacked
def _make_minimal_state(B_val, P_val, px, py, pships, powner, pactive):
    return EnvState(
        planets_id=jnp.full((B_val, P_val), -1, jnp.int32),
        planets_owner=powner, planets_x=px, planets_y=py,
        planets_radius=jnp.ones((B_val, P_val), jnp.float32) * 5.0,
        planets_ships=pships,
        planets_production=jnp.ones((B_val, P_val), jnp.float32) * 3.0,
        planets_active=pactive,
        planets_initial_x=px, planets_initial_y=py,
        comet_planet_ids=jnp.zeros((B_val, 0, 4, 0), jnp.int32),
        comet_path_x=jnp.zeros((B_val, 0, 4, 0), jnp.float32),
        comet_path_y=jnp.zeros((B_val, 0, 4, 0), jnp.float32),
        comet_path_len=jnp.zeros((B_val, 0), jnp.int32),
        comet_ships=jnp.zeros((B_val, 0), jnp.float32),
        comet_spawn_step=jnp.zeros((B_val, 0), jnp.int32),
        comet_path_index=jnp.zeros((B_val, 0), jnp.int32),
        fleets_id=jnp.full((B_val, 1), -1, jnp.int32),
        fleets_owner=jnp.full((B_val, 1), -1, jnp.int32),
        fleets_x=jnp.zeros((B_val, 1), jnp.float32),
        fleets_y=jnp.zeros((B_val, 1), jnp.float32),
        fleets_angle=jnp.zeros((B_val, 1), jnp.float32),
        fleets_ships=jnp.zeros((B_val, 1), jnp.float32),
        fleets_from_planet=jnp.zeros((B_val, 1), jnp.int32),
        fleets_active=jnp.zeros((B_val, 1), bool),
        step=jnp.zeros((B_val,), jnp.int32), done=jnp.zeros((B_val,), bool),
        winner=jnp.zeros((B_val,), jnp.int32), next_fleet_id=jnp.zeros((B_val,), jnp.int32),
        angular_velocity=jnp.array([0.035], jnp.float32),
        max_ship_speed=jnp.array([10.0], jnp.float32),
        episode_steps=jnp.array([300], jnp.int32))


def main():
    print("=== Quick Loss Trace ===")
    # Import prepacked data from main script (reuse the module)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib, scripts.phase52h_prepacked as pp
    importlib.reload(pp)  # no-op if not loaded yet

    t0 = time.perf_counter()
    prepacked = pp.load_and_prepack()
    print(f'Loaded in {time.perf_counter()-t0:.0f}s')

    opt = optax.adam(LR)

    # ─── Test A: loss on 5 different batches with FRESH init params (no training) ───
    print('\n=== A: Loss on 5 random batches (no training, fresh init) ===')
    for P in [20, 32, 44]:
        data = prepacked[P]
        if data['pf'].shape[0] < B: continue
        STOP = P * P

        @jax.jit
        def compute_loss(params, pf, gf, px, py, pships, powner, pactive, bgt, pid, fid, sm, fm):
            B_a = pf.shape[0]
            state = _make_minimal_state(B_a, P, px, py, pships, powner, pactive)
            pe, ge = _encode(ep, pf, gf)
            total = jnp.zeros((B_a,), jnp.float32)
            for pos in range(M):
                pl, sl = compute_pair_logits(params, pe, ge, state, 0, bgt[:, pos, :])
                al = jnp.concatenate([pl.reshape(B_a, STOP), sl[:, None]], -1)
                alp = jax.nn.log_softmax(al, -1)
                pair_labels = jnp.clip(pid[:, pos], 0, STOP)
                total += sm[:, pos] * (-alp[jnp.arange(B_a), pair_labels])
                pv = pid[:, pos]; is_pair = (pv != STOP)
                si = jnp.clip(pv // P, 0, P - 1)
                ti = jnp.clip(pv % P, 0, P - 1)
                fl = compute_fraction_logits(params, pe, si, ti)
                flp = jax.nn.log_softmax(fl, -1)
                frac_ce = -flp[jnp.arange(B_a), jnp.clip(fid[:, pos], 0, N_FRAC - 1)]
                frac_w = sm[:, pos] * fm[:, pos] * is_pair.astype(jnp.float32)
                total += frac_w * frac_ce
            return (total / M).mean()

        params_fresh = init_pair_policy_params(jax.random.PRNGKey(42))
        ep_fresh = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

        for trial in range(5):
            bi = np.random.choice(data['pf'].shape[0], B, replace=False)
            batch = {k: jnp.array(v[bi]) for k, v in data.items()}
            loss = compute_loss(params_fresh, batch['pf'], batch['gf'],
                                batch['px'], batch['py'], batch['pships'],
                                batch['powner'], batch['pactive'],
                                batch['bgt'], batch['pid'], batch['fid'],
                                batch['sm'], batch['fm'])
            jax.block_until_ready(loss)
            print(f'  P={P} trial={trial}: loss={float(loss):.4f}')

    # ─── Test B: trace loss over 200 gradient steps (P=32 only) ───
    print('\n=== B: Loss trace over 200 steps (P=32 only, fresh init) ===')
    P = 32; data = prepacked[P]; STOP = P * P; N = data['pf'].shape[0]
    params = init_pair_policy_params(jax.random.PRNGKey(42))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    opt_state = opt.init(params)

    @jax.jit
    def train_step(p, os_, pf, gf, px, py, pships, powner, pactive, bgt, pid, fid, sm, fm):
        B_a = pf.shape[0]
        state = _make_minimal_state(B_a, P, px, py, pships, powner, pactive)
        def loss_fn(pp):
            pe, ge = _encode(ep, pf, gf)
            total = jnp.zeros((B_a,), jnp.float32)
            for pos in range(M):
                pl, sl = compute_pair_logits(pp, pe, ge, state, 0, bgt[:, pos, :])
                al = jnp.concatenate([pl.reshape(B_a, STOP), sl[:, None]], -1)
                alp = jax.nn.log_softmax(al, -1)
                pair_labels = jnp.clip(pid[:, pos], 0, STOP)
                total += sm[:, pos] * (-alp[jnp.arange(B_a), pair_labels])
                pv = pid[:, pos]; is_pair = (pv != STOP)
                si = jnp.clip(pv // P, 0, P - 1)
                ti = jnp.clip(pv % P, 0, P - 1)
                fl = compute_fraction_logits(pp, pe, si, ti)
                flp = jax.nn.log_softmax(fl, -1)
                frac_ce = -flp[jnp.arange(B_a), jnp.clip(fid[:, pos], 0, N_FRAC - 1)]
                frac_w = sm[:, pos] * fm[:, pos] * is_pair.astype(jnp.float32)
                total += frac_w * frac_ce
            return (total / M).mean()
        loss, grads = jax.value_and_grad(loss_fn)(p)
        pair_gn = float(sum(jnp.linalg.norm(g[k].ravel()) for k, g in grads['pair_mlp'].items()))
        stop_gn = float(sum(jnp.linalg.norm(g[k].ravel()) for k, g in grads['stop_head'].items()))
        frac_gn = float(sum(jnp.linalg.norm(g[k].ravel()) for k, g in grads['fraction_mlp'].items()))
        updates, new_os = opt.update(grads, os_, p)
        new_p = optax.apply_updates(p, updates)
        return loss, new_p, new_os, pair_gn, stop_gn, frac_gn

    idx = np.random.permutation(N)
    losses = []; pgns = []; sgns = []; fgns = []
    t_start = time.perf_counter()
    for step in range(200):
        bi = idx[step*B : (step+1)*B]
        batch = {k: jnp.array(v[bi]) for k, v in data.items()}
        loss, params, opt_state, pgn, sgn, fgn = train_step(
            params, opt_state, batch['pf'], batch['gf'],
            batch['px'], batch['py'], batch['pships'],
            batch['powner'], batch['pactive'],
            batch['bgt'], batch['pid'], batch['fid'],
            batch['sm'], batch['fm'])
        jax.block_until_ready(loss)
        losses.append(float(loss)); pgns.append(pgn); sgns.append(sgn); fgns.append(fgn)
        if step < 10 or step % 50 == 0:
            print(f'  step {step:3d}: loss={losses[-1]:.4f}  '
                  f'grad(p={pgn:.4f} s={sgn:.4f} f={fgn:.4f})  '
                  f'param_norm(pair_w0={float(jnp.linalg.norm(params["pair_mlp"]["w0"])):.4f})')

    print(f'\n  Time: {time.perf_counter()-t_start:.1f}s')
    print(f'  Loss: min={min(losses):.4f} max={max(losses):.4f} first={losses[0]:.4f} last={losses[-1]:.4f}')
    if max(losses) > 10 * losses[0]:
        for i in range(1, len(losses)):
            if losses[i] > 10 * losses[i-1] and losses[i-1] > 0:
                print(f'  EXPLOSION at step {i}: {losses[i-1]:.4f} → {losses[i]:.4f}')
                break
    else:
        print('  No explosion in first 200 steps')
    print(f'  Grad norm ranges: pair=[{min(pgns):.4f}, {max(pgns):.4f}]  '
          f'stop=[{min(sgns):.4f}, {max(sgns):.4f}]  frac=[{min(fgns):.4f}, {max(fgns):.4f}]')

if __name__ == '__main__':
    main()
