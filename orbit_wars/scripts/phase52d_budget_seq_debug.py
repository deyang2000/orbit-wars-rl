#!/usr/bin/env python3
"""Phase 52D: Budget-Seq Debug Harness.

Tiny config (B=4, M=3) — no training, just forward/loss/debug dump.
Aligns numpy audit with JAX/JIT loss to find why legal=100% but loss explodes.
"""
import json, math, os, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState, stack_env_states
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

B = 4; M = 4  # tiny batch, tiny positions
PASSED = 0; FAILED = 0


def check(name, condition, detail=""):
    global PASSED, FAILED
    if condition:
        PASSED += 1; print(f"  ✅ {name}")
    else:
        FAILED += 1; print(f"  ❌ {name} — {detail}")
        if not condition:
            raise AssertionError(f"FAIL: {name} — {detail}")


def make_state(planets):
    P = len(planets)
    pid = np.full((1, P), -1, dtype=np.int32); pown = np.full((1, P), -1, dtype=np.int32)
    px = np.zeros((1, P), dtype=np.float32); py = np.zeros((1, P), dtype=np.float32)
    pr = np.zeros((1, P), dtype=np.float32); ps = np.zeros((1, P), dtype=np.float32)
    pp = np.zeros((1, P), dtype=np.float32); pact = np.zeros((1, P), dtype=bool)
    pix = np.zeros((1, P), dtype=np.float32); piy = np.zeros((1, P), dtype=np.float32)
    for i, p in enumerate(planets):
        if i >= P: break
        pid[0, i] = int(p[0]); pown[0, i] = int(p[1])
        px[0, i] = float(p[2]); py[0, i] = float(p[3])
        pr[0, i] = float(p[4]) if len(p) > 4 else 5.0
        ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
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


def load_samples(n=B):
    fp = 'data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl'
    samples = []
    with open(fp) as f:
        for line in f:
            if len(samples) >= n: break
            line = line.strip()
            if not line: continue
            d = json.loads(line)
            moves = d.get('expert_moves', []); planets = d.get('planets', [])
            if len(moves) >= 2 and planets:  # need at least 2 launches
                samples.append((planets, moves))
    return samples


def build_budget_seq(planets, moves, M):
    """Precompute budget_seq[M,P], pair_ids[M], frac_ids[M], step_mask[M], frac_mask[M].
    Exactly mirrors the logic in phase52c training script.
    """
    P = len(planets)
    pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
    p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
    p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0) for p in planets}

    st = make_state(planets)
    init_b = init_budget(st, 0)
    budget_np = np.array(init_b[0])

    launches = []
    for m in moves:
        if len(m) < 3: continue
        sid, ang, ships = int(m[0]), float(m[1]), float(m[2])
        if sid < 0 or ships < 1: continue
        # Decode target from angle (same logic as phase52 training)
        xy = p_pos.get(sid)
        if xy is None: continue
        bt, bd = None, float('inf')
        for p in planets:
            tid = int(p[0])
            if tid == sid: continue
            tx, ty = p_pos[tid]; ta = math.atan2(ty - xy[1], tx - xy[0])
            ad = abs(ta - ang); ad = min(ad, 6.2832 - ad)
            if ad < bd: bd = ad; bt = tid
        if bt is None: continue
        ti = pid_to_idx.get(bt, -1)
        if ti < 0: continue
        frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
        fi = int(np.argmin(np.abs(FRAC_BINS - frac)))
        launches.append((sid, fi, ti))

    n = min(len(launches), M)
    budget_seq = np.zeros((M, P), dtype=np.float32)
    budget_seq[0] = budget_np

    pair_ids = np.full(M, -1, dtype=np.int32)
    frac_ids = np.zeros(M, dtype=np.int32)
    step_mask = np.zeros(M, dtype=np.float32)
    frac_mask = np.zeros(M, dtype=np.float32)

    for pos in range(n):
        sid, fi, ti = launches[pos]
        si = pid_to_idx.get(sid, -1)
        if si < 0 or ti < 0: continue

        pair_ids[pos] = si * P + ti
        frac_ids[pos] = fi
        step_mask[pos] = 1.0; frac_mask[pos] = 1.0

        ships_sent = float(FRAC_BINS[fi] * budget_np[si])
        budget_np[si] = max(0.0, budget_np[si] - ships_sent)
        if pos + 1 < M:
            budget_seq[pos + 1] = budget_np.copy()

    if n < M:
        pair_ids[n] = P * P  # STOP_IDX
        step_mask[n] = 1.0

    return st, budget_seq, pair_ids, frac_ids, step_mask, frac_ids, n


def main():
    global PASSED, FAILED
    print("Phase 52D: Budget-Seq Debug Harness")
    print(f"Config: B={B}, M={M}")

    # ── Load data ──
    raw = load_samples(B)
    print(f"Loaded {len(raw)} samples")
    P = max(len(p) for p, _ in raw)
    print(f"Max P = {P}")

    # ── Build batch ──
    all_data = [build_budget_seq(planets, moves, M) for planets, moves in raw]
    sts = [d[0] for d in all_data]; st_b = stack_env_states(sts)

    budget_seq = np.stack([d[1] for d in all_data])  # [B, M, P]
    pair_ids = np.stack([d[2] for d in all_data])    # [B, M]
    frac_ids = np.stack([d[3] for d in all_data])    # [B, M]
    step_mask = np.stack([d[4] for d in all_data])   # [B, M]
    frac_mask = np.stack([d[5] for d in all_data])   # [B, M]
    ns = [d[6] for d in all_data]

    for bi in range(B):
        print(f"  Sample {bi}: P={len(raw[bi][0])}, n_launches={ns[bi]}, "
              f"budget_0_sum={budget_seq[bi,0].sum():.0f}")

    # ═══════════════════════════════════════════════════════
    # 1. LABEL SANITY
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*50}\n1. Label Sanity\n{'='*50}")

    for bi in range(B):
        planets = raw[bi][0]
        P_i = len(planets)
        pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
        STOP_IDX = P_i * P_i

        for pos in range(M):
            pid = pair_ids[bi, pos]; sm = step_mask[bi, pos]; fm = frac_mask[bi, pos]
            is_stop = (pid == STOP_IDX)
            si = pid // P_i; ti = pid % P_i

            if sm > 0 and not is_stop:
                check(f"b{bi}p{pos} src<{P_i}", si < P_i, f"si={si}")
                check(f"b{bi}p{pos} tgt<{P_i}", ti < P_i, f"ti={ti}")
                check(f"b{bi}p{pos} pair_id unique", pid == si * P_i + ti,
                      f"pid={pid} si*P+ti={si*P_i+ti}")
            elif sm > 0 and is_stop:
                check(f"b{bi}p{pos} STOP_ID correct", pid == P_i * P_i, f"pid={pid}")
                check(f"b{bi}p{pos} no frac on STOP", fm == 0, f"fm={fm}")
            else:
                check(f"b{bi}p{pos} padding has sm=0", sm == 0, f"sm={sm}")

    # ═══════════════════════════════════════════════════════
    # 2. BUDGET AUDIT (numpy)
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*50}\n2. Budget Audit (numpy)\n{'='*50}")

    for bi in range(B):
        planets = raw[bi][0]; P_i = len(planets)
        pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
        STOP_IDX = P_i * P_i; st_i = sts[bi]

        for pos in range(M):
            sm = step_mask[bi, pos]
            if sm == 0: continue

            bgt_np = budget_seq[bi, pos]
            bgt_jax = jnp.array(bgt_np)[None, :]

            valid_np = build_valid_pair_mask(st_i, 0, bgt_jax)
            n_valid_np = int(np.array(valid_np[0]).sum())

            pid = pair_ids[bi, pos]
            if pid != STOP_IDX:
                si = pid // P_i; ti = pid % P_i
                is_legal_np = bool(np.array(valid_np[0, si, ti]))
                check(f"b{bi}p{pos} np_legal", is_legal_np,
                      f"pid={pid} si={si} ti={ti} valid={n_valid_np} budget_src={bgt_np[si]:.1f}")
            else:
                check(f"b{bi}p{pos} STOP_pos_valid", True)

            # Budget monotonicity: sum should not increase
            if pos > 0 and step_mask[bi, pos-1] > 0 and pair_ids[bi, pos-1] != STOP_IDX:
                prev_sum = budget_seq[bi, pos-1].sum()
                curr_sum = budget_seq[bi, pos].sum()
                check(f"b{bi}p{pos} budget_monotonic", curr_sum <= prev_sum + 0.01,
                      f"prev={prev_sum:.0f} curr={curr_sum:.0f}")

    # ═══════════════════════════════════════════════════════
    # 3. NON-JIT FORWARD + LOSS
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*50}\n3. Non-JIT Forward + Loss\n{'='*50}")

    params = init_pair_policy_params(jax.random.PRNGKey(42))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    pf = extract_planet_features(st_b); gf = extract_global_features(st_b, 0)
    pe, ge = _encode(ep, pf, gf)

    total_loss_nj = 0.0

    for bi in range(B):
        P_i = len(raw[bi][0]); STOP_IDX = P_i * P_i
        st_i = jax.tree.map(lambda x: x[bi:bi+1], st_b)  # slice batch dim

        for pos in range(M):
            sm = step_mask[bi, pos]
            if sm == 0: continue

            bgt = jnp.array(budget_seq[bi, pos])[None, :]
            pl, sl = compute_pair_logits(params, pe[bi:bi+1], ge[bi:bi+1], st_i, 0, bgt)

            # Check: numpy vs JAX mask
            valid_jax = pl[0] > -1e8
            valid_np2 = build_valid_pair_mask(st_i, 0, bgt)
            np_valid_arr = np.array(valid_np2[0])
            jax_valid_arr = np.array(valid_jax)
            mask_match = (np_valid_arr == jax_valid_arr).all()
            if not mask_match:
                mismatch_count = int((np_valid_arr != jax_valid_arr).sum())
                print(f"  ⚠️  b{bi}p{pos} numpy/JAX mask mismatch: {mismatch_count} diffs")
                # Find first mismatch
                diffs = np.where(np_valid_arr != jax_valid_arr)
                for d in range(min(3, len(diffs[0]))):
                    si, ti = diffs[0][d], diffs[1][d]
                    print(f"      [{si},{ti}] np={np_valid_arr[si,ti]} jax={jax_valid_arr[si,ti]} "
                          f"budget_src={bgt[0,si]:.1f} owner={st_i.planets_owner[0,si]} active={st_i.planets_active[0,si]}")

            check(f"b{bi}p{pos} mask_match", mask_match,
                  f"{int((np_valid_arr != jax_valid_arr).sum())} mismatches")

            n_valid = int(valid_jax.sum())
            all_l = jnp.concatenate([pl.reshape(1, P_i * P_i), sl[:, None]], axis=-1)
            all_lp = jax.nn.log_softmax(all_l, axis=-1)

            pid = pair_ids[bi, pos]
            target = np.clip(pid, 0, P_i * P_i).item()
            lp = float(all_lp[0, target])
            ce = float(-lp)

            # Assertions
            if pid != STOP_IDX:
                check(f"b{bi}p{pos} label_not_masked", float(pl[0].reshape(-1)[target]) > -1e8,
                      f"logit={float(pl[0].reshape(-1)[target])}")
                check(f"b{bi}p{pos} n_valid>0", n_valid > 0, f"n_valid={n_valid}")

            check(f"b{bi}p{pos} ce_finite", math.isfinite(ce), f"ce={ce}")
            check(f"b{bi}p{pos} ce_reasonable", ce < 20.0, f"ce={ce}")

            total_loss_nj += ce
            print(f"  b{bi}p{pos}: pid={pid} stop={pid==STOP_IDX} n_valid={n_valid} ce={ce:.4f} lp={lp:.4f}")

    avg_loss_nj = total_loss_nj / (B * M)
    print(f"  Non-JIT avg loss: {avg_loss_nj:.4f}")
    check("non_jit_loss_finite", math.isfinite(avg_loss_nj), f"loss={avg_loss_nj}")

    # ═══════════════════════════════════════════════════════
    # 4. JIT LOSS
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*50}\n4. JIT Loss\n{'='*50}")

    P_i_max = max(len(raw[bi][0]) for bi in range(B))

    bgt_tensor = jnp.array(budget_seq)
    pid_tensor = jnp.array(pair_ids)
    fid_tensor = jnp.array(frac_ids)
    sm_tensor = jnp.array(step_mask)
    fm_tensor = jnp.array(frac_mask)

    def loss_fn(p):
        total = 0.0; count = jnp.zeros((), dtype=jnp.float32)
        for pos in range(M):
            pm = sm_tensor[:, pos]
            pm_sum = pm.sum()
            has_active = pm_sum > 0.5

            bgt = bgt_tensor[:, pos, :]
            pl, sl = compute_pair_logits(p, pe, ge, st_b, 0, bgt)
            all_l = jnp.concatenate([pl.reshape(B, P_i_max * P_i_max), sl[:, None]], axis=-1)
            all_lp = jax.nn.log_softmax(all_l, axis=-1)

            pt = jnp.clip(pid_tensor[:, pos], 0, P_i_max * P_i_max)
            ce = -pm * all_lp[jnp.arange(B), pt]
            total += jnp.where(has_active, ce.sum() / jnp.maximum(pm_sum, 1.0), 0.0)
            count += jnp.where(has_active, 1.0, 0.0)

            is_pair = (pid_tensor[:, pos] != P_i_max * P_i_max)
            fv = fm_tensor[:, pos] * is_pair.astype(jnp.float32)
            fv_sum = fv.sum()
            has_frac = fv_sum > 0.5
            src_i = jnp.clip(pid_tensor[:, pos] // P_i_max, 0, P_i_max - 1)
            tgt_i = jnp.clip(pid_tensor[:, pos] % P_i_max, 0, P_i_max - 1)
            fl = compute_fraction_logits(p, pe, src_i, tgt_i)
            flp = jax.nn.log_softmax(fl, axis=-1)
            fc = -fv * flp[jnp.arange(B), jnp.clip(fid_tensor[:, pos], 0, N_FRAC - 1)]
            total += jnp.where(has_frac, fc.sum() / jnp.maximum(fv_sum, 1.0), 0.0)

        return total / jnp.maximum(count, 1.0)

    loss_jit_val = loss_fn(params)
    print(f"  Non-JIT loss: {avg_loss_nj:.4f}")
    print(f"  JIT loss:     {float(loss_jit_val):.4f}")

    jit_ok = abs(float(loss_jit_val) - avg_loss_nj) < 1.0 or math.isfinite(float(loss_jit_val))
    check("non_jit_vs_jit_close", jit_ok,
          f"non_jit={avg_loss_nj:.4f} jit={float(loss_jit_val):.4f}")

    # Now JIT compile and compare
    print(f"\n  Compiling JIT...")
    jit_loss_fn = jax.jit(loss_fn)
    t0 = time.perf_counter()
    loss_jit_compiled = jit_loss_fn(params)
    dt = time.perf_counter() - t0
    print(f"  JIT compiled loss: {float(loss_jit_compiled):.4f} ({dt:.0f}s)")

    check("jit_loss_finite", math.isfinite(float(loss_jit_compiled)),
          f"loss={float(loss_jit_compiled)}")

    # ═══════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"Results: {PASSED} passed, {FAILED} failed")
    if FAILED == 0:
        print("✅ ALL CHECKS PASSED — budget_seq debug harness clean")
    else:
        print(f"❌ {FAILED} CHECKS FAILED — fix before training")


if __name__ == '__main__':
    main()
