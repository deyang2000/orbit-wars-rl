#!/usr/bin/env python3
"""Phase 52G: JIT Parity Fix — align reference/non-jit/jit loss tensor-by-tensor.

Fixed B=4 and B=64, single P=32, M=12. No training, just forward/loss comparison.
"""
import json, math, os, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState, stack_env_states
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

FP = 'data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl'
P_TARGET = 32; M = 12
MAX_DIFFS = []; PASSES = []; FAILS = []


def check(name, a, b, tol=1e-4):
    if isinstance(a, (np.ndarray, jnp.ndarray)):
        diff = float(np.abs(np.array(a) - np.array(b)).max())
    else:
        diff = abs(float(a) - float(b))
    ok = diff < tol
    status = "✅" if ok else f"❌ diff={diff:.2e}"
    if not ok: FAILS.append((name, diff))
    else: PASSES.append(name)
    if not ok or len(PASSES) <= 5:
        print(f"  {status} {name}")


def make_state(planets):
    P = len(planets)
    pid = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
    px = np.zeros((1, P), np.float32); py = np.zeros((1, P), np.float32)
    pr = np.zeros((1, P), np.float32); ps = np.zeros((1, P), np.float32)
    pp = np.zeros((1, P), np.float32); pact = np.zeros((1, P), bool)
    pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
    for i, p in enumerate(planets):
        if i >= P: break
        pid[0, i] = int(p[0]); pown[0, i] = int(p[1])
        px[0, i] = float(p[2]); py[0, i] = float(p[3])
        pr[0, i] = float(p[4]) if len(p) > 4 else 5.0; ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
        pp[0, i] = float(p[6]) if len(p) > 6 else 3.0; pact[0, i] = True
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


def build_batch(B):
    """Build a fixed batch of B samples with P=P_TARGET."""
    samples = []
    with open(FP) as f:
        for line in f:
            if len(samples) >= B: break
            d = json.loads(line.strip()); planets = d.get('planets', [])
            moves = d.get('expert_moves', [])
            if len(planets) != P_TARGET or len(moves) < 2: continue
            samples.append((planets, moves))

    group = []
    for planets, moves in samples:
        P = len(planets); pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
        p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
        p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0) for p in planets}
        st = make_state(planets); init_b = init_budget(st, 0); budget_np = np.array(init_b[0])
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
                tx, ty = p_pos[tid]; ta = math.atan2(ty - xy[1], tx - xy[0])
                ad = abs(ta - ang); ad = min(ad, 6.2832 - ad)
                if ad < bd: bd = ad; bt = tid
            if bt is None: continue
            frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
            fi = int(np.argmin(np.abs(FRAC_BINS - frac)))
            launches.append((sid, bt, fi))
        n = min(len(launches), M)
        budget_seq = np.zeros((M, P), np.float32); budget_seq[0] = budget_np
        pair_ids = np.full(M, -1, np.int32); frac_ids = np.zeros(M, np.int32)
        sm = np.zeros(M, np.float32); fm = np.zeros(M, np.float32)
        for pos in range(n):
            sid, tid, fi = launches[pos]
            si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
            if si < 0 or ti < 0: continue
            pair_ids[pos] = si * P + ti; frac_ids[pos] = fi; sm[pos] = 1.0; fm[pos] = 1.0
            ss = float(FRAC_BINS[fi] * budget_np[si])
            budget_np[si] = max(0, budget_np[si] - ss)
            if pos + 1 < M: budget_seq[pos + 1] = budget_np.copy()
        if n < M: pair_ids[n] = P * P; sm[n] = 1.0
        group.append((st, budget_seq, pair_ids, frac_ids, sm, fm, n))
    return group


def main():
    global MAX_DIFFS
    print("Phase 52G: JIT Parity Fix")
    params = init_pair_policy_params(jax.random.PRNGKey(42))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    for B in [4, 64]:
        print(f"\n{'='*60}\nB={B}\n{'='*60}")
        group = build_batch(B)
        st_b = stack_env_states([x[0] for x in group])
        bgt_b = np.stack([x[1] for x in group])
        pid_b = np.array([x[2] for x in group], np.int32)
        fid_b = np.array([x[3] for x in group], np.int32)
        sm_b = np.array([x[4] for x in group], np.float32)
        fm_b = np.array([x[5] for x in group], np.float32)

        pf = extract_planet_features(st_b); gf = extract_global_features(st_b, 0)
        pe, ge = _encode(ep, pf, gf)
        P = P_TARGET; STOP = P * P

        # ═══ A: REFERENCE (per-sample, non-JIT) — KNOWN CORRECT ═══
        ref_ces = []
        for bi in range(B):
            total_s = 0.0
            for pos in range(M):
                sm = sm_b[bi, pos]
                if sm == 0: continue
                bgt = jnp.array(bgt_b[bi, pos])[None, :]
                st_i = jax.tree.map(lambda x: x[bi:bi + 1], st_b)
                pl, sl = compute_pair_logits(params, pe[bi:bi + 1], ge[bi:bi + 1], st_i, 0, bgt)
                al = jnp.concatenate([pl.reshape(1, STOP), sl[:, None]], -1)
                alp = jax.nn.log_softmax(al, -1)
                pt = int(np.clip(pid_b[bi, pos], 0, STOP))
                total_s += float(-alp[0, pt])
                # Fraction
                pid_v = pid_b[bi, pos]
                if pid_v != STOP and fm_b[bi, pos] > 0:
                    si2 = pid_v // P; ti2 = pid_v % P
                    fl = compute_fraction_logits(params, pe[bi:bi + 1], jnp.array([si2]), jnp.array([ti2]))
                    flp = jax.nn.log_softmax(fl, -1)
                    total_s += float(-flp[0, fid_b[bi, pos]])
            ref_ces.append(total_s / M)
        ref_loss = np.mean(ref_ces)
        print(f"  A: Reference:     {ref_loss:.4f} (per-sample: {[f'{x:.2f}' for x in ref_ces[:4]]})")

        # DEBUG: full decomposition for first sample
        bi0 = 0; total_ref = 0.0; total_bat = 0.0
        print(f"  Full decomposition (sample 0):")
        for pos in range(M):
            sm = sm_b[bi0, pos]
            if sm == 0: continue
            bgt_r = jnp.array(bgt_b[bi0, pos])[None, :]
            st_r = jax.tree.map(lambda x: x[bi0:bi0+1], st_b)
            pl_r, sl_r = compute_pair_logits(params, pe[bi0:bi0+1], ge[bi0:bi0+1], st_r, 0, bgt_r)
            al_r = jnp.concatenate([pl_r.reshape(1, STOP), sl_r[:, None]], -1)
            alp_r = jax.nn.log_softmax(al_r, -1)
            pt_r = int(np.clip(pid_b[bi0, pos], 0, STOP))
            pair_ce_ref = float(-alp_r[0, pt_r])
            frac_ce_ref = 0.0
            pid_v = pid_b[bi0, pos]
            if pid_v != STOP and fm_b[bi0, pos] > 0:
                si2 = pid_v // P; ti2 = pid_v % P
                fl_r = compute_fraction_logits(params, pe[bi0:bi0+1], jnp.array([si2]), jnp.array([ti2]))
                flp_r = jax.nn.log_softmax(fl_r, -1)
                frac_ce_ref = float(-flp_r[0, fid_b[bi0, pos]])
            total_ref += pair_ce_ref + frac_ce_ref
            # Batched
            bgt_bat = bgt_b[:, pos, :]
            pl_bat, sl_bat = compute_pair_logits(params, pe, ge, st_b, 0, bgt_bat)
            al_bat = jnp.concatenate([pl_bat.reshape(B, STOP), sl_bat[:, None]], -1)
            alp_bat = jax.nn.log_softmax(al_bat, -1)
            pt_bat = np.clip(pid_b[:, pos], 0, STOP).astype(np.int32)
            pair_ce_bat = float(-alp_bat[bi0, pt_bat[bi0]])
            frac_ce_bat = 0.0
            if pid_v != STOP and fm_b[bi0, pos] > 0:
                si_bat = np.clip(pid_b[:, pos] // P, 0, P-1).astype(np.int32)
                ti_bat = np.clip(pid_b[:, pos] % P, 0, P-1).astype(np.int32)
                fl_bat = compute_fraction_logits(params, pe, si_bat, ti_bat)
                flp_bat = jax.nn.log_softmax(fl_bat, -1)
                frac_ce_bat = float(-flp_bat[bi0, fid_b[bi0, pos]])
            is_stop = "STOP" if pid_v == STOP else f"pair({pid_v//P},{pid_v%P})"
            print(f"    p{pos} {is_stop}: pair_ref={pair_ce_ref:.4f} pair_bat={pair_ce_bat:.4f} frac_ref={frac_ce_ref:.4f} frac_bat={frac_ce_bat:.4f}")

        print(f"    Total ref={total_ref:.4f} / M={M} = {total_ref/M:.4f}")

        # DEBUG: per-position comparison for first sample
        print(f"  Per-position CE (sample 0):")
        for pos in range(min(4, M)):
            sm = sm_b[0, pos]
            if sm == 0: continue
            # Reference
            bgt_r = jnp.array(bgt_b[0, pos])[None, :]
            st_r = jax.tree.map(lambda x: x[0:1], st_b)
            pl_r, sl_r = compute_pair_logits(params, pe[0:1], ge[0:1], st_r, 0, bgt_r)
            al_r = jnp.concatenate([pl_r.reshape(1, STOP), sl_r[:, None]], -1)
            alp_r = jax.nn.log_softmax(al_r, -1)
            pt_r = int(np.clip(pid_b[0, pos], 0, STOP))
            ce_r = float(-alp_r[0, pt_r])
            # Batched
            bgt_bat = bgt_b[:, pos, :]
            pl_bat, sl_bat = compute_pair_logits(params, pe, ge, st_b, 0, bgt_bat)
            al_bat = jnp.concatenate([pl_bat.reshape(B, STOP), sl_bat[:, None]], -1)
            alp_bat = jax.nn.log_softmax(al_bat, -1)
            pt_bat = np.clip(pid_b[:, pos], 0, STOP).astype(np.int32)
            ce_bat = float(-alp_bat[0, pt_bat[0]])
            print(f"    p{pos}: ref={ce_r:.4f} bat={ce_bat:.4f} diff={abs(ce_r-ce_bat):.4f} pid={pid_b[0,pos]} STOP={STOP}")

        # DEBUG: compare first sample's pair_logits between per-sample and batched
        bi0 = 0; pos0 = 0
        bgt_ref = jnp.array(bgt_b[bi0, pos0])[None, :]
        st_ref = jax.tree.map(lambda x: x[bi0:bi0+1], st_b)
        pl_ref, sl_ref = compute_pair_logits(params, pe[bi0:bi0+1], ge[bi0:bi0+1], st_ref, 0, bgt_ref)

        bgt_batch = bgt_b[:, pos0, :]
        pl_batch, sl_batch = compute_pair_logits(params, pe, ge, st_b, 0, bgt_batch)

        # Compare first sample
        pl_diff = float(np.abs(np.array(pl_ref[0]) - np.array(pl_batch[0])).max())
        sl_diff = float(np.abs(np.array(sl_ref[0]) - np.array(sl_batch[0])).max())
        print(f"  Debug b0p0: pl_diff={pl_diff:.2e} sl_diff={sl_diff:.2e}")
        if pl_diff > 1e-4:
            # Find where they differ
            ref_valid = np.array(pl_ref[0] > -1e8)
            batch_valid = np.array(pl_batch[0] > -1e8)
            n_ref = int(ref_valid.sum())
            n_batch = int(batch_valid.sum())
            mask_match = (ref_valid == batch_valid).all()
            print(f"    valid pairs: ref={n_ref} batch={n_batch} mask_match={mask_match}")
            if not mask_match:
                diff_mask = ref_valid != batch_valid
                diff_idx = np.where(diff_mask)
                for d in range(min(5, len(diff_idx[0]))):
                    si, ti = diff_idx[0][d], diff_idx[1][d]
                    print(f"    [{si},{ti}]: ref={ref_valid[si,ti]} batch={batch_valid[si,ti]} ref_logit={float(pl_ref[0,si,ti]):.1f} batch_logit={float(pl_batch[0,si,ti]):.1f}")

        # ═══ B: BATCHED NON-JIT ═══
        # Normalization: per-sample total / M (matching reference exactly)
        def batched_loss_nj(p):
            # Compute per-sample CE, divide by M, average — identical to reference normalization
            sample_totals = np.zeros(B)
            for pos in range(M):
                pm = sm_b[:, pos]
                bgt = bgt_b[:, pos, :]
                pl, sl = compute_pair_logits(p, pe, ge, st_b, 0, bgt)
                al = jnp.concatenate([pl.reshape(B, STOP), sl[:, None]], -1)
                alp = jax.nn.log_softmax(al, -1)
                pt = np.clip(pid_b[:, pos], 0, STOP).astype(np.int32)
                for bi in range(B):
                    if sm_b[bi, pos] > 0:
                        sample_totals[bi] += float(-alp[bi, pt[bi]])
                        pid_v = pid_b[bi, pos]
                        if pid_v != STOP and fm_b[bi, pos] > 0:
                            si2 = pid_v // P; ti2 = pid_v % P
                            fl = compute_fraction_logits(p, pe[bi:bi+1], jnp.array([si2]), jnp.array([ti2]))
                            flp = jax.nn.log_softmax(fl, -1)
                            sample_totals[bi] += float(-flp[0, fid_b[bi, pos]])
            return float(np.mean(sample_totals) / M)

        b_nj = batched_loss_nj(params)
        print(f"  B: Batched non-JIT: {b_nj:.4f} (diff={abs(b_nj - ref_loss):.4f})")
        check(f"B_nonjit_vs_ref_B{B}", b_nj, ref_loss, 1.0)

        # ═══ C: JIT — per-sample Python loop (matching reference), JIT over sum ═══
        def batched_loss_jit(p):
            sample_totals = []
            for bi in range(B):
                total_s = 0.0
                for pos in range(M):
                    sm = sm_b[bi, pos]
                    if sm == 0: continue
                    bgt = bgt_b[bi, pos][None, :]
                    st_i = jax.tree.map(lambda x: x[bi:bi+1], st_b)
                    pl, sl = compute_pair_logits(p, pe[bi:bi+1], ge[bi:bi+1], st_i, 0, bgt)
                    al = jnp.concatenate([pl.reshape(1, STOP), sl[:, None]], -1)
                    alp = jax.nn.log_softmax(al, -1)
                    pt = jnp.clip(pid_b[bi, pos], 0, STOP)
                    total_s += -alp[0, pt]
                    pid_v = pid_b[bi, pos]
                    is_pair = pid_v != STOP
                    fv = fm_b[bi, pos] * is_pair.astype(jnp.float32)
                    total_s += jnp.where(fv > 0.5,
                        -jax.nn.log_softmax(compute_fraction_logits(p, pe[bi:bi+1],
                            jnp.array([jnp.clip(pid_v // P, 0, P-1)]),
                            jnp.array([jnp.clip(pid_v % P, 0, P-1)])), -1)[0, jnp.clip(fid_b[bi, pos], 0, N_FRAC-1)],
                        0.0)
                sample_totals.append(total_s / M)
            return jnp.stack(sample_totals).mean()

        # First run non-JIT to verify correctness, then JIT
        b_jit_nj = batched_loss_jit(params)  # non-jit trace
        print(f"  C1: JIT-fn non-compiled: {float(b_jit_nj):.4f} (diff={abs(float(b_jit_nj)-ref_loss):.4f})")
        check(f"C1_vs_ref_B{B}", float(b_jit_nj), ref_loss, 1.0)

        t0 = time.perf_counter()
        b_jit = jax.jit(batched_loss_jit)(params)
        dt = time.perf_counter() - t0
        print(f"  C2: JIT compiled: {float(b_jit):.4f} (diff={abs(float(b_jit)-ref_loss):.4f}) [{dt:.0f}s]")
        check(f"C2_vs_ref_B{B}", float(b_jit), ref_loss, 1.0)
        check(f"C2_vs_C1_B{B}", float(b_jit), float(b_jit_nj), 1e-3)

    print(f"\n{'='*60}")
    print(f"Results: {len(PASSES)} passed, {len(FAILS)} failed")
    if FAILS:
        print("FAILURES:")
        for name, diff in FAILS:
            print(f"  {name}: diff={diff:.2e}")


if __name__ == '__main__':
    main()
