#!/usr/bin/env python3
"""Phase 52F: Budget-Seq BC Training — verified logic from debug harness.

Directly uses debug-harness-proven loss function.
First run: 50K samples, M=12, B=64, 3 epochs.
"""
import collections, functools, json, math, os, pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState, stack_env_states
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

# ── Config ──
TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
          'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
          'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']
MAX_SAMPLES = 50000; B = 64; EPOCHS = 3; LR = 3e-4; M = 12
OUT = 'checkpoints/phase52f_budget_seq_bc'; os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════════════════════
# PROVEN FUNCTIONS (from debug harness — DO NOT MODIFY)
# ═══════════════════════════════════════════════════════════

def make_state(planets):
    P = len(planets)
    pid = np.full((1, P), -1, dtype=np.int32); pown = np.full((1, P), -1, dtype=np.int32)
    px = np.zeros((1, P), dtype=np.float32); py = np.zeros((1, P), dtype=np.float32)
    pr = np.zeros((1, P), dtype=np.float32); ps = np.zeros((1, P), dtype=np.float32)
    pp = np.zeros((1, P), dtype=np.float32); pact = np.zeros((1, P), dtype=bool)
    pix = np.zeros((1, P), dtype=np.float32); piy = np.zeros((1, P), dtype=np.float32)
    for i, p in enumerate(planets):
        if i >= P: break
        pid[0, i] = int(p[0]); pown[0, i] = int(p[1]); px[0, i] = float(p[2]); py[0, i] = float(p[3])
        pr[0, i] = float(p[4]) if len(p) > 4 else 5.0; ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
        pp[0, i] = float(p[6]) if len(p) > 6 else 3.0; pact[0, i] = True
        pix[0, i] = px[0, i]; piy[0, i] = py[0, i]
    return EnvState(
        planets_id=pid, planets_owner=pown, planets_x=px, planets_y=py,
        planets_radius=pr, planets_ships=ps, planets_production=pp, planets_active=pact,
        planets_initial_x=pix, planets_initial_y=piy,
        comet_planet_ids=np.full((1, 0, 4, 0), -1, dtype=np.int32),
        comet_path_x=np.zeros((1, 0, 4, 0), dtype=np.float32),
        comet_path_y=np.zeros((1, 0, 4, 0), dtype=np.float32),
        comet_path_len=np.zeros((1, 0), dtype=np.int32), comet_ships=np.zeros((1, 0), dtype=np.float32),
        comet_spawn_step=np.zeros((1, 0), dtype=np.int32), comet_path_index=np.zeros((1, 0), dtype=np.int32),
        fleets_id=np.full((1, 1), -1, dtype=np.int32), fleets_owner=np.full((1, 1), -1, dtype=np.int32),
        fleets_x=np.zeros((1, 1), dtype=np.float32), fleets_y=np.zeros((1, 1), dtype=np.float32),
        fleets_angle=np.zeros((1, 1), dtype=np.float32), fleets_ships=np.zeros((1, 1), dtype=np.float32),
        fleets_from_planet=np.zeros((1, 1), dtype=np.int32), fleets_active=np.zeros((1, 1), dtype=bool),
        step=np.zeros((1,), dtype=np.int32), done=np.zeros((1,), dtype=bool),
        winner=np.zeros((1,), dtype=np.int32), next_fleet_id=np.zeros((1,), dtype=np.int32),
        angular_velocity=np.array([0.035], dtype=np.float32), max_ship_speed=np.array([10.0], dtype=np.float32),
        episode_steps=np.array([300], dtype=np.int32))


def budget_seq_from_trace(planets, moves, M_max):
    """Proven budget_seq builder — matches debug harness exactly."""
    P = len(planets)
    pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
    p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
    p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0) for p in planets}
    st = make_state(planets)
    init_b = init_budget(st, 0); budget_np = np.array(init_b[0])

    launches = []
    for m in moves:
        if len(m) < 3: continue
        sid, ang, ships = int(m[0]), float(m[1]), float(m[2])
        if sid < 0 or ships < 1: continue
        xy = p_pos.get(sid)
        if xy is None: continue
        bt, bd = None, float('inf')
        for p in planets:
            tid = int(p[0])
            if tid == sid: continue
            tx, ty = p_pos[tid]; ta = math.atan2(ty - xy[1], tx - xy[0]); ad = abs(ta - ang)
            ad = min(ad, 6.2832 - ad)
            if ad < bd: bd = ad; bt = tid
        if bt is None: continue
        frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
        fi = int(np.argmin(np.abs(FRAC_BINS - frac)))
        launches.append((sid, bt, fi))

    n = min(len(launches), M_max)
    budget_seq = np.zeros((M_max, P), dtype=np.float32); budget_seq[0] = budget_np
    pair_ids = np.full(M_max, -1, dtype=np.int32); frac_ids = np.zeros(M_max, dtype=np.int32)
    step_mask = np.zeros(M_max, dtype=np.float32); frac_mask = np.zeros(M_max, dtype=np.float32)

    for pos in range(n):
        sid, tid, fi = launches[pos]; si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
        if si < 0 or ti < 0: continue
        pair_ids[pos] = si * P + ti; frac_ids[pos] = fi; step_mask[pos] = 1.0; frac_mask[pos] = 1.0
        ss = float(FRAC_BINS[fi] * budget_np[si]); budget_np[si] = max(0, budget_np[si] - ss)
        if pos + 1 < M_max: budget_seq[pos + 1] = budget_np.copy()
    if n < M_max: pair_ids[n] = P * P; step_mask[n] = 1.0
    return st, budget_seq, pair_ids, frac_ids, step_mask, frac_mask, n


# ═══════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════

def load_data(filepaths, max_samples):
    groups = collections.defaultdict(list)
    total = 0
    for fp in filepaths:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if total >= max_samples: break
                line = line.strip()
                if not line: continue
                try: d = json.loads(line)
                except: continue
                moves = d.get('expert_moves', []); planets = d.get('planets', [])
                if not moves or not planets: continue
                result = budget_seq_from_trace(planets, moves, M)
                if result is None: continue
                P = len(planets)
                groups[P].append(result)
                total += 1
        print(f'  {Path(fp).name}: total={total}')
    print(f'  {len(groups)} P-groups, {total} samples')
    return groups


# ═══════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════

def main():
    print("Phase 52F: Budget-Seq BC Training (verified logic)")
    print(f"Config: M={M}, B={B}, EPOCHS={EPOCHS}, LR={LR}")

    groups = load_data(TRACES, MAX_SAMPLES)
    params = init_pair_policy_params(jax.random.PRNGKey(42))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    opt = optax.adam(LR); os_ = opt.init(params)
    jit_steps = {}

    def get_step(P):
        if P not in jit_steps:
            @functools.partial(jax.jit, static_argnames=('P2',))
            def fn(p, oss, st_b, bgt_b, pid_b, fid_b, sm_b, fm_b, P2):
                B2 = st_b.step.shape[0]; STOP_IDX = P2 * P2
                pf = extract_planet_features(st_b); gf = extract_global_features(st_b, 0)
                pe, ge = _encode(ep, pf, gf)

                def loss(pp):
                    total = 0.0; pos_count = jnp.zeros((), dtype=jnp.float32)
                    pair_ce_total = 0.0; frac_ce_total = 0.0
                    for pos in range(M):
                        pm = sm_b[:, pos]; pm_sum = pm.sum(); has_active = pm_sum > 0.5
                        bgt = bgt_b[:, pos, :]
                        pl, sl = compute_pair_logits(pp, pe, ge, st_b, 0, bgt)
                        al = jnp.concatenate([pl.reshape(B2, P2 * P2), sl[:, None]], axis=-1)
                        alp = jax.nn.log_softmax(al, axis=-1)
                        pt = jnp.clip(pid_b[:, pos], 0, P2 * P2)
                        ce = -pm * alp[jnp.arange(B2), pt]
                        pair_term = jnp.where(has_active, ce.sum() / jnp.maximum(pm_sum, 1.0), 0.0)
                        total += pair_term; pair_ce_total += pair_term
                        pos_count += jnp.where(has_active, 1.0, 0.0)

                        is_pair = (pid_b[:, pos] != STOP_IDX)
                        fv = fm_b[:, pos] * is_pair.astype(jnp.float32)
                        fv_sum = fv.sum(); has_frac = fv_sum > 0.5
                        si = jnp.clip(pid_b[:, pos] // P2, 0, P2 - 1)
                        ti = jnp.clip(pid_b[:, pos] % P2, 0, P2 - 1)
                        fl = compute_fraction_logits(pp, pe, si, ti)
                        flp = jax.nn.log_softmax(fl, axis=-1)
                        fc = -fv * flp[jnp.arange(B2), jnp.clip(fid_b[:, pos], 0, N_FRAC - 1)]
                        frac_term = jnp.where(has_frac, fc.sum() / jnp.maximum(fv_sum, 1.0), 0.0)
                        total += frac_term; frac_ce_total += frac_term

                    avg = total / jnp.maximum(pos_count, 1.0)
                    return avg

                lv, g = jax.value_and_grad(loss)(p)
                u, nos = opt.update(g, oss, p)
                return optax.apply_updates(p, u), nos, lv

            jit_steps[P] = fn
        return jit_steps[P]

    # Training loop
    print(f'\nTraining: {EPOCHS} epochs')
    best_loss = float('inf')
    for epoch in range(EPOCHS):
        t0 = time.perf_counter(); total_l = 0.0; n_b = 0
        for P, group in groups.items():
            N = len(group); fn = get_step(P)
            if N < B: continue
            idx = np.random.permutation(N)
            for s in range(0, N - B + 1, B):
                bi = idx[s:s + B]; batch = [group[i] for i in bi]
                st_b = stack_env_states([x[0] for x in batch])
                bgt_b = np.stack([x[1] for x in batch])
                pid_b = np.array([x[2] for x in batch], dtype=np.int32)
                fid_b = np.array([x[3] for x in batch], dtype=np.int32)
                sm_b = np.array([x[4] for x in batch], dtype=np.float32)
                fm_b = np.array([x[5] for x in batch], dtype=np.float32)
                params, os_, loss = fn(params, os_, st_b, bgt_b, pid_b, fid_b, sm_b, fm_b, P)
                total_l += float(loss); n_b += 1
        avg_l = total_l / max(1, n_b); dt = time.perf_counter() - t0
        mark = ' *' if avg_l < best_loss else ''
        if avg_l < best_loss:
            best_loss = avg_l
            with open(f'{OUT}/bc_best.pkl', 'wb') as f: pickle.dump(params, f)
        print(f'  Epoch {epoch+1}/{EPOCHS} | loss={avg_l:.4f}{mark} | {dt:.0f}s ({len(groups)*B*n_b/max(1,dt):.0f} samp/s)', flush=True)

    with open(f'{OUT}/bc_final.pkl', 'wb') as f: pickle.dump(params, f)
    print(f'\nSaved: {OUT}/bc_best.pkl | best_loss={best_loss:.4f}')
    print('Phase 52F training complete. Next: free-running eval.')


if __name__ == '__main__':
    main()
