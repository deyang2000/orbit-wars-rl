#!/usr/bin/env python3
"""Phase 52H Prepacked: Pre-stacked data + JIT train_step (no eager per-batch ops).

Key improvements over phase52h_fast.py:
  P0: All arrays pre-stacked once — per-batch only does numpy slicing
  P1: Single JIT call per batch: _encode → loss → grad → opt.update
  P2: compute_pair_logits called M=12 times (inside loss_fn, gets gradients)
  P3: Vectorized pair CE + batched fraction CE (no per-sample Python loop)
  P4: Gradient sanity check ensures pair_mlp/stop_head/fraction_mlp all train
"""
import collections, json, math, os, pickle, sys, time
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
MAX_SAMPLES = 50000; B = 32; EPOCHS = 3; LR = 3e-4; M = 12
OUT = f'{_ROOT}/checkpoints/phase52h_prepacked'; os.makedirs(OUT, exist_ok=True)

# ── Minimal EnvState for JIT ───────────────────────────────────────────────

def _make_minimal_state(B_val, P_val, px, py, pships, powner, pactive):
    """Construct minimal EnvState with correct planet fields, dummy everything else.
    Only planets_{x,y,ships,owner,active} and planets_active.shape are accessed
    by compute_pair_logits / build_valid_pair_mask.
    """
    return EnvState(
        planets_id=jnp.full((B_val, P_val), -1, jnp.int32),
        planets_owner=powner,
        planets_x=px,
        planets_y=py,
        planets_radius=jnp.ones((B_val, P_val), jnp.float32) * 5.0,
        planets_ships=pships,
        planets_production=jnp.ones((B_val, P_val), jnp.float32) * 3.0,
        planets_active=pactive,
        planets_initial_x=px,
        planets_initial_y=py,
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
        step=jnp.zeros((B_val,), jnp.int32),
        done=jnp.zeros((B_val,), bool),
        winner=jnp.zeros((B_val,), jnp.int32),
        next_fleet_id=jnp.zeros((B_val,), jnp.int32),
        angular_velocity=jnp.array([0.035], jnp.float32),
        max_ship_speed=jnp.array([10.0], jnp.float32),
        episode_steps=jnp.array([300], jnp.int32),
    )

# ── Data Loading ───────────────────────────────────────────────────────────

def load_and_prepack():
    """Load traces, pre-extract features, build per-P flat numpy arrays."""
    # Per-P accumulators
    acc = collections.defaultdict(lambda: {
        'pf': [], 'gf': [], 'px': [], 'py': [], 'pships': [],
        'powner': [], 'pactive': [],
        'bgt': [], 'pid': [], 'fid': [], 'sm': [], 'fm': [],
    })
    total = 0; skipped_no_launch = 0; skipped_budget = 0

    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if total >= MAX_SAMPLES: break
                line = line.strip()
                if not line: continue
                d = json.loads(line)
                planets = d.get('planets', [])
                moves = d.get('expert_moves', [])
                if not moves or not planets: continue
                P = len(planets)
                pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
                p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
                p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0) for p in planets}

                # Build state (eager, one-time)
                st = _make_single_state(planets, P)
                init_b = init_budget(st, 0)
                budget_np = np.array(init_b[0])

                # Extract raw planet arrays from state [P]
                px_np = np.array(st.planets_x[0])
                py_np = np.array(st.planets_y[0])
                ps_np = np.array(st.planets_ships[0])
                po_np = np.array(st.planets_owner[0])
                pa_np = np.array(st.planets_active[0])

                # Pre-extract features (eager, one-time)
                pf_np = np.array(extract_planet_features(st)[0])      # [P, 10]
                gf_np = np.array(extract_global_features(st, 0)[0])   # [7]

                # Convert expert moves to autoregressive pairs
                launches = []
                for m in moves:
                    if len(m) < 3: continue
                    sid = int(m[0]); ang = float(m[1]); ships = float(m[2])
                    if sid < 0 or ships < 1: continue
                    xy = p_pos.get(sid)
                    if xy is None: continue
                    bt, bd = None, float('inf')
                    for p in planets:
                        tid = int(p[0])
                        if tid == sid: continue
                        tx, ty = p_pos[tid]
                        ta = math.atan2(ty - xy[1], tx - xy[0])
                        ad = abs(ta - ang); ad = min(ad, 6.2832 - ad)
                        if ad < bd: bd = ad; bt = tid
                    if bt is None: continue
                    actual_frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
                    fi = int(np.argmin(np.abs(FRAC_BINS - actual_frac)))
                    launches.append((sid, bt, fi, ships))

                if not launches:
                    skipped_no_launch += 1
                    continue

                # Build autoregressive budget sequence
                n = min(len(launches), M)
                bs = np.zeros((M, P), np.float32); bs[0] = budget_np
                pi = np.full(M, -1, np.int32); fi_arr = np.zeros(M, np.int32)
                sm = np.zeros(M, np.float32); fm = np.zeros(M, np.float32)

                for pos in range(n):
                    sid, tid, fi, ships_sent = launches[pos]
                    si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
                    if si < 0 or ti < 0: continue
                    pi[pos] = si * P + ti; fi_arr[pos] = fi
                    sm[pos] = 1.0; fm[pos] = 1.0
                    # Use exact ships sent for budget deduction (not binned fraction).
                    # Prevents budget tracking drift from fraction quantization errors.
                    ss = float(ships_sent)
                    budget_np[si] = max(0, budget_np[si] - ss)
                    if pos + 1 < M: bs[pos + 1] = budget_np.copy()
                if n < M:
                    pi[n] = P * P; sm[n] = 1.0

                # Validate: all non-STOP positions must have sufficient budget
                valid_sample = True
                for pos in range(M):
                    if sm[pos] == 0 or pi[pos] == P * P:
                        continue
                    src = pi[pos] // P
                    if bs[pos][src] < 1.0:
                        valid_sample = False
                        break
                if not valid_sample:
                    skipped_budget += 1
                    continue

                # Accumulate
                a = acc[P]
                a['pf'].append(pf_np); a['gf'].append(gf_np)
                a['px'].append(px_np); a['py'].append(py_np)
                a['pships'].append(ps_np)
                a['powner'].append(po_np); a['pactive'].append(pa_np)
                a['bgt'].append(bs); a['pid'].append(pi)
                a['fid'].append(fi_arr); a['sm'].append(sm); a['fm'].append(fm)
                total += 1

    # Stack into numpy arrays
    prepacked = {}
    for P, a in sorted(acc.items()):
        prepacked[P] = {
            'pf': np.stack(a['pf']),          # [N, P, 10]
            'gf': np.stack(a['gf']),          # [N, 7]
            'px': np.stack(a['px']),          # [N, P]
            'py': np.stack(a['py']),          # [N, P]
            'pships': np.stack(a['pships']),  # [N, P]
            'powner': np.stack(a['powner']),  # [N, P]
            'pactive': np.stack(a['pactive']),# [N, P]
            'bgt': np.stack(a['bgt']),        # [N, M, P]
            'pid': np.stack(a['pid']),        # [N, M]
            'fid': np.stack(a['fid']),        # [N, M]
            'sm': np.stack(a['sm']),          # [N, M]
            'fm': np.stack(a['fm']),          # [N, M]
        }
        print(f'  P={P}: {prepacked[P]["pf"].shape[0]} samples')

    print(f'  Total: {total} samples, {len(prepacked)} P-groups')
    if skipped_no_launch:
        print(f'  Skipped {skipped_no_launch} samples with no launches')
    if skipped_budget:
        print(f'  Skipped {skipped_budget} samples with budget tracking errors')
    return prepacked


def _make_single_state(planets, P):
    """Build single-sample EnvState from planets list (same as fast.py/final.py)."""
    pid = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
    px = np.zeros((1, P), np.float32); py = np.zeros((1, P), np.float32)
    pr = np.zeros((1, P), np.float32); ps = np.zeros((1, P), np.float32)
    pp = np.zeros((1, P), np.float32); pact = np.zeros((1, P), bool)
    pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
    for i, p in enumerate(planets):
        if i >= P: break
        pid[0, i] = int(p[0]); pown[0, i] = int(p[1])
        px[0, i] = float(p[2]); py[0, i] = float(p[3])
        pr[0, i] = float(p[4]) if len(p) > 4 else 5.0
        ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
        pp[0, i] = float(p[6]) if len(p) > 6 else 3.0
        pact[0, i] = True
        pix[0, i] = px[0, i]; piy[0, i] = py[0, i]
    return EnvState(
        planets_id=pid, planets_owner=pown, planets_x=px, planets_y=py,
        planets_radius=pr, planets_ships=ps, planets_production=pp, planets_active=pact,
        planets_initial_x=pix, planets_initial_y=piy,
        comet_planet_ids=np.full((1, 0, 4, 0), -1, np.int32),
        comet_path_x=np.zeros((1, 0, 4, 0), np.float32),
        comet_path_y=np.zeros((1, 0, 4, 0), np.float32),
        comet_path_len=np.zeros((1, 0), np.int32), comet_ships=np.zeros((1, 0), np.float32),
        comet_spawn_step=np.zeros((1, 0), np.int32), comet_path_index=np.zeros((1, 0), np.int32),
        fleets_id=np.full((1, 1), -1, np.int32), fleets_owner=np.full((1, 1), -1, np.int32),
        fleets_x=np.zeros((1, 1), np.float32), fleets_y=np.zeros((1, 1), np.float32),
        fleets_angle=np.zeros((1, 1), np.float32), fleets_ships=np.zeros((1, 1), np.float32),
        fleets_from_planet=np.zeros((1, 1), np.int32), fleets_active=np.zeros((1, 1), bool),
        step=np.zeros((1,), np.int32), done=np.zeros((1,), bool),
        winner=np.zeros((1,), np.int32), next_fleet_id=np.zeros((1,), np.int32),
        angular_velocity=np.array([0.035], np.float32), max_ship_speed=np.array([10.0], np.float32),
        episode_steps=np.array([300], np.int32))

# ── JIT Train Step Factory ─────────────────────────────────────────────────

def make_train_step(P, M_val, ep_encoder):
    """Create JIT train_step: _encode + loss + grad + opt.update in one call.

    Returns (loss, new_params, new_opt_state, grads) where grads is used
    for sanity checking.
    """
    STOP = P * P
    opt = optax.adam(LR)

    @jax.jit
    def train_step(params, opt_state, pf, gf, px, py, pships, powner, pactive,
                   bgt, pid, fid, sm, fm):
        B_actual = pf.shape[0]
        state = _make_minimal_state(B_actual, P, px, py, pships, powner, pactive)

        def loss_fn(p):
            # Encode inside loss_fn — fused with downstream ops
            pe, ge = _encode(ep_encoder, pf, gf)

            # Pre-compute pair logits ONCE per position (M calls, inside loss_fn → gets grads)
            all_alp = []
            for pos in range(M_val):
                pl, sl = compute_pair_logits(p, pe, ge, state, 0, bgt[:, pos, :])
                al = jnp.concatenate([pl.reshape(B_actual, STOP), sl[:, None]], -1)
                all_alp.append(jax.nn.log_softmax(al, -1))

            # Vectorized gather — no per-sample Python loop
            total_loss = jnp.zeros((B_actual,), jnp.float32)
            for pos in range(M_val):
                # ── Pair CE (vectorized) ──
                pair_labels = jnp.clip(pid[:, pos], 0, STOP)
                pair_ce = -all_alp[pos][jnp.arange(B_actual), pair_labels]
                total_loss += sm[:, pos] * pair_ce

                # ── Fraction CE (batched) ──
                pv = pid[:, pos]
                is_pair = (pv != STOP)
                si = jnp.clip(pv // P, 0, P - 1)
                ti = jnp.clip(pv % P, 0, P - 1)
                fl = compute_fraction_logits(p, pe, si, ti)
                flp = jax.nn.log_softmax(fl, -1)
                frac_ce = -flp[jnp.arange(B_actual), jnp.clip(fid[:, pos], 0, N_FRAC - 1)]
                frac_weight = sm[:, pos] * fm[:, pos] * is_pair.astype(jnp.float32)
                total_loss += frac_weight * frac_ce

            return (total_loss / M_val).mean()

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt_state = opt.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return loss, new_params, new_opt_state, grads

    return train_step


# ── Loss Parity Test ───────────────────────────────────────────────────────

def make_reference_loss_fn(P, M_val):
    """Reference loss matching OOM-fixed phase52h_fast.py behavior.
    Takes pre-computed pe, ge + full EnvState, does per-sample gather.
    Used for loss parity verification only.
    """
    STOP = P * P

    @jax.jit
    def ref_loss_fn(params, pe, ge, state, bgt, pid, fid, sm, fm):
        B_actual = pe.shape[0]

        # Pre-compute pair logits per position (same as fast.py OOM-fix)
        all_alp = []
        for pos in range(M_val):
            pl, sl = compute_pair_logits(params, pe, ge, state, 0, bgt[:, pos, :])
            al = jnp.concatenate([pl.reshape(B_actual, STOP), sl[:, None]], -1)
            all_alp.append(jax.nn.log_softmax(al, -1))

        # Per-sample gather (matching original fast.py logic exactly)
        sample_ces = []
        for bi2 in range(B_actual):
            ts = jnp.zeros((), jnp.float32)
            for pos in range(M_val):
                sm_v = sm[bi2, pos]
                pt = jnp.clip(pid[bi2, pos], 0, STOP)
                ts += sm_v * (-all_alp[pos][bi2, pt])
                pv = pid[bi2, pos]
                ip = (pv != STOP).astype(jnp.float32)
                fv = fm[bi2, pos] * ip
                si = jnp.clip(pv // P, 0, P - 1)
                ti = jnp.clip(pv % P, 0, P - 1)
                fl = compute_fraction_logits(params, pe[bi2:bi2+1], jnp.array([si]), jnp.array([ti]))
                flp = jax.nn.log_softmax(fl, -1)
                ts += sm_v * jnp.where(fv > 0.5, -flp[0, jnp.clip(fid[bi2, pos], 0, N_FRAC - 1)], 0.0)
            sample_ces.append(ts / M_val)
        return jnp.stack(sample_ces).mean()

    return ref_loss_fn


def test_loss_parity(prepacked, params, ep):
    """Compare reference loss (OOM-fix fast.py style) vs new prepacked loss on one batch."""
    print('\n=== Loss Parity Test ===')
    # Pick the largest P-group with enough samples
    for P in sorted(prepacked.keys(), reverse=True):
        data = prepacked[P]
        if data['pf'].shape[0] < B: continue
        break

    N = data['pf'].shape[0]
    idx = np.random.permutation(N)[:B]
    batch = {k: jnp.array(v[idx]) for k, v in data.items()}

    # ── Reference: eager _encode + JIT loss with per-sample gather ──
    t0 = time.perf_counter()
    state_ref = _make_minimal_state(B, P, batch['px'], batch['py'],
                                     batch['pships'], batch['powner'], batch['pactive'])
    pe_eager, ge_eager = _encode(ep, batch['pf'], batch['gf'])
    ref_loss_fn = make_reference_loss_fn(P, M)
    loss_ref = ref_loss_fn(params, pe_eager, ge_eager, state_ref,
                           batch['bgt'], batch['pid'], batch['fid'],
                           batch['sm'], batch['fm'])
    jax.block_until_ready(loss_ref)
    dt_ref = time.perf_counter() - t0

    # ── New: JIT train_step with _encode inside ──
    t0 = time.perf_counter()
    train_step = make_train_step(P, M, ep)
    opt_state = optax.adam(LR).init(params)
    loss_new, _, _, grads = train_step(
        params, opt_state,
        batch['pf'], batch['gf'],
        batch['px'], batch['py'], batch['pships'],
        batch['powner'], batch['pactive'],
        batch['bgt'], batch['pid'], batch['fid'],
        batch['sm'], batch['fm'])
    jax.block_until_ready(loss_new)
    dt_new = time.perf_counter() - t0

    diff = abs(float(loss_ref - loss_new))
    print(f'  P={P}, B={B}')
    print(f'  Reference loss: {float(loss_ref):.6f}  ({dt_ref:.2f}s)')
    print(f'  Prepacked loss: {float(loss_new):.6f}  ({dt_new:.2f}s)')
    print(f'  |diff| = {diff:.2e}')

    if diff < 1e-5:
        print('  ✅ Loss parity PASSED')
    else:
        print(f'  ❌ Loss parity FAILED (diff={diff:.2e} > 1e-5)')
        sys.exit(1)

    # ── Gradient sanity check ──
    print('\n=== Gradient Sanity Check ===')
    grad_norms = {}
    for group_name in ['pair_mlp', 'stop_head', 'fraction_mlp']:
        g = grads[group_name]
        norms = [float(jnp.linalg.norm(g[k].ravel())) for k in sorted(g.keys())]
        grad_norms[group_name] = sum(norms)
        print(f'  {group_name}: total_grad_norm={grad_norms[group_name]:.4f}  (per_param: { {k: f"{v:.4f}" for k, v in zip(sorted(g.keys()), norms)} })')

    all_ok = True
    for group_name in ['pair_mlp', 'stop_head', 'fraction_mlp']:
        if grad_norms[group_name] < 1e-8:
            print(f'  ❌ {group_name} grad norm is ZERO — this head will not train!')
            all_ok = False
    if all_ok:
        print('  ✅ All parameter groups have non-zero gradients')
    else:
        sys.exit(1)

    return True


# ── Free-Running Evaluation ────────────────────────────────────────────────

def eval_free_running(prepacked, params, ep):
    """Run autoregressive sampling on test states, report launch statistics."""
    print('\n=== Free-Running Evaluation ===')
    # Use a batch of states from the largest P-group
    for P in sorted(prepacked.keys(), reverse=True):
        data = prepacked[P]
        if data['pf'].shape[0] < B: continue
        break

    N = data['pf'].shape[0]
    idx = np.random.permutation(N)[:B]
    batch = {k: jnp.array(v[idx]) for k, v in data.items()}

    state = _make_minimal_state(B, P, batch['px'], batch['py'],
                                 batch['pships'], batch['powner'], batch['pactive'])
    pe, ge = _encode(ep, batch['pf'], batch['gf'])

    # Run sample_actions
    key = jax.random.PRNGKey(1234)
    actions, total_lp, total_ent, info = sample_actions(
        params, state, 0, key, planet_emb=pe, global_emb=ge)

    stops = np.array(info['stops'])       # [B, MAX_PAIRS]
    launch_count = np.array(info['launch_count'])  # [B]
    frac_idx = np.array(info['frac_idx'])  # [B, MAX_PAIRS]

    # Per-sample: find first STOP position
    first_stop = np.argmax(stops, axis=1)  # [B], position of first True
    never_stops = ~stops.any(axis=1)
    first_stop[never_stops] = MAX_PAIRS

    # Average launches per step
    avg_launches = float(launch_count.mean())
    print(f'  P={P}, B={B}')
    print(f'  Avg launches/step: {avg_launches:.2f}')
    print(f'  First STOP position: mean={float(first_stop.mean()):.1f}, '
          f'p50={float(np.median(first_stop)):.0f}, never_stop={int(never_stops.sum())}')

    # Fraction distribution
    frac_flat = frac_idx[~stops].flatten()
    if len(frac_flat) > 0:
        frac_bin_names = [f'{float(f):.2f}' for f in FRAC_BINS]
        frac_counts = np.bincount(frac_flat.astype(int), minlength=N_FRAC)
        frac_pct = frac_counts / max(1, frac_counts.sum()) * 100
        print(f'  Fraction bins: { {frac_bin_names[i]: f"{frac_pct[i]:.1f}%" for i in range(N_FRAC)} }')

    return avg_launches


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print(f"Phase 52H Prepacked: B={B}, M={M}, EPOCHS={EPOCHS}, LR={LR}")
    t_load0 = time.perf_counter()

    # ── Phase 0: Load & Prepack ──
    print('\n--- Loading & Prepacking ---')
    prepacked = load_and_prepack()
    print(f'  Prepacked in {time.perf_counter()-t_load0:.1f}s')

    # ── Init ──
    params = init_pair_policy_params(jax.random.PRNGKey(42))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    opt_state = optax.adam(LR).init(params)

    # ── Phase 1: Loss Parity + Gradient Sanity ──
    test_loss_parity(prepacked, params, ep)

    # ── Phase 2: Compile JIT per P ──
    print('\n--- Compiling JIT per P ---')
    train_steps = {}
    t_compile0 = time.perf_counter()
    for P in sorted(prepacked.keys()):
        data = prepacked[P]
        if data['pf'].shape[0] < B: continue
        train_steps[P] = make_train_step(P, M, ep)
        # Warmup compile
        idx = np.arange(B)
        batch = {k: jnp.array(v[idx]) for k, v in data.items()}
        loss, params, opt_state, _ = train_steps[P](
            params, opt_state,
            batch['pf'], batch['gf'],
            batch['px'], batch['py'], batch['pships'],
            batch['powner'], batch['pactive'],
            batch['bgt'], batch['pid'], batch['fid'],
            batch['sm'], batch['fm'])
        jax.block_until_ready(loss)
        print(f'  P={P}: loss={float(loss):.4f}')
    dt_compile = time.perf_counter() - t_compile0
    print(f'  Compiled {len(train_steps)} P-groups in {dt_compile:.0f}s')

    # ── Phase 3: Training ──
    print(f'\n--- Training {EPOCHS} epochs ---')
    for epoch in range(EPOCHS):
        t_epoch0 = time.perf_counter()
        total_loss = 0.0; n_batches = 0; total_samples = 0
        for P, data in prepacked.items():
            train_step = train_steps.get(P)
            if train_step is None: continue
            N = data['pf'].shape[0]
            idx = np.random.permutation(N)
            p_total_loss = 0.0; p_batches = 0
            for s in range(0, N - B + 1, B):
                bi = idx[s:s + B]
                batch = {k: jnp.array(v[bi]) for k, v in data.items()}
                loss, params, opt_state, _ = train_step(
                    params, opt_state,
                    batch['pf'], batch['gf'],
                    batch['px'], batch['py'], batch['pships'],
                    batch['powner'], batch['pactive'],
                    batch['bgt'], batch['pid'], batch['fid'],
                    batch['sm'], batch['fm'])
                loss_f = float(loss)
                total_loss += loss_f; n_batches += 1; total_samples += B
                p_total_loss += loss_f; p_batches += 1
            # Per-P-group summary (only first epoch, to diagnose)
            if epoch == 0 and p_batches > 0:
                print(f'  P={P}: avg_loss={p_total_loss/p_batches:.4f} over {p_batches} batches', flush=True)

        # Block until all async work done
        jax.block_until_ready(loss)
        dt_epoch = time.perf_counter() - t_epoch0
        samp_per_sec = total_samples / max(0.001, dt_epoch)
        avg_loss = total_loss / max(1, n_batches)
        print(f'  Epoch {epoch+1}/{EPOCHS} | loss={avg_loss:.4f} | '
              f'{dt_epoch:.0f}s | {samp_per_sec:.0f} samp/s | {n_batches} batches',
              flush=True)

        with open(f'{OUT}/bc_epoch_{epoch+1:02d}.pkl', 'wb') as f:
            pickle.dump(params, f)

    # ── Phase 4: Save + Eval ──
    with open(f'{OUT}/bc_best.pkl', 'wb') as f:
        pickle.dump(params, f)
    print(f'\nSaved: {OUT}/bc_best.pkl')

    eval_free_running(prepacked, params, ep)
    print('\nDone.')


if __name__ == '__main__':
    main()
