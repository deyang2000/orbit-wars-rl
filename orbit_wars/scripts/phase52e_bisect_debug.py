#!/usr/bin/env python3
"""Phase 52E: Bisection debug to find samples causing budget_seq loss explosion.

Tests increasing B (4→8→16→32→64) with M=12 to find loss threshold.
Prints full diagnostics for bad samples.
"""
import json, math, os, sys, time, collections
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState, stack_env_states
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

FP = 'data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl'
M = 12  # positions per sample
P_TARGET = None  # if None, use most common P; else specific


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


def build_dataset(n_samples, P_filter):
    """Build budget_seq dataset with n_samples, filtering to specific P."""
    groups = collections.defaultdict(list)
    total = 0
    with open(FP) as f:
        for line in f:
            if total >= n_samples: break
            line = line.strip()
            if not line: continue
            d = json.loads(line)
            moves = d.get('expert_moves', []); planets = d.get('planets', [])
            if not moves or not planets: continue
            P = len(planets)
            if P_filter is not None and P != P_filter: continue
            pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
            p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
            p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0) for p in planets}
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
            if not launches: continue
            n = min(len(launches), M)
            st = make_state(planets); init_b = init_budget(st, 0); budget_np = np.array(init_b[0])
            budget_seq = np.zeros((M, P), dtype=np.float32); budget_seq[0] = budget_np
            pair_ids = np.full(M, -1, dtype=np.int32); frac_ids = np.zeros(M, dtype=np.int32)
            sm = np.zeros(M, dtype=np.float32); fm = np.zeros(M, dtype=np.float32)
            for pos in range(n):
                sid, tid, fi = launches[pos]; si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
                if si < 0 or ti < 0: continue
                pair_ids[pos] = si * P + ti; frac_ids[pos] = fi; sm[pos] = 1.0; fm[pos] = 1.0
                ss = float(FRAC_BINS[fi] * budget_np[si]); budget_np[si] = max(0, budget_np[si] - ss)
                if pos + 1 < M: budget_seq[pos + 1] = budget_np.copy()
            if n < M: pair_ids[n] = P * P; sm[n] = 1.0
            groups[P].append((st, budget_seq, pair_ids, frac_ids, sm, fm, len(launches)))
            total += 1
    return groups


def test_batch_size(B, P):
    """Test JIT loss at specific batch size. Returns (avg_loss, max_ce_per_sample)."""
    groups = build_dataset(B * 2, P)  # get 2x needed
    if P not in groups or len(groups[P]) < B:
        print(f"  Not enough samples for P={P}, B={B}")
        return None, None

    group = groups[P][:B]
    sts = [x[0] for x in group]; st_b = stack_env_states(sts)
    bgt_b = np.stack([x[1] for x in group])
    pid_b = np.array([x[2] for x in group], dtype=np.int32)
    fid_b = np.array([x[3] for x in group], dtype=np.int32)
    sm_b = np.array([x[4] for x in group], dtype=np.float32)
    fm_b = np.array([x[5] for x in group], dtype=np.float32)

    params = init_pair_policy_params(jax.random.PRNGKey(42))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    pf = extract_planet_features(st_b); gf = extract_global_features(st_b, 0); pe, ge = _encode(ep, pf, gf)

    # Per-sample non-JIT loss
    sample_ces = []
    for bi in range(B):
        total_ce = 0.0; n_pos = 0
        for pos in range(M):
            sm = sm_b[bi, pos]
            if sm == 0: continue
            bgt = jnp.array(bgt_b[bi, pos])[None, :]
            st_i = jax.tree.map(lambda x: x[bi:bi + 1], st_b)
            pl, sl = compute_pair_logits(params, pe[bi:bi + 1], ge[bi:bi + 1], st_i, 0, bgt)
            all_l = jnp.concatenate([pl.reshape(1, P * P), sl[:, None]], -1)
            all_lp = jax.nn.log_softmax(all_l, -1)
            pt = int(np.clip(pid_b[bi, pos], 0, P * P))
            ce = -float(all_lp[0, pt])
            total_ce += ce; n_pos += 1
            if ce > 1e6:  # bad sample!
                pid_v = int(pid_b[bi, pos])
                is_stop = (pid_v == P * P)
                si = pid_v // P; ti = pid_v % P
                n_valid = int((pl[0] > -1e8).sum())
                masked = float(pl[0].reshape(-1)[pt]) < -1e8
                budget_sum = float(bgt.sum())
                owner_0 = int((st_i.planets_owner[0] == 0).sum())
                print(f"  BAD b{bi}p{pos}: CE={ce:.1e} stop={is_stop} si={si} ti={ti} "
                      f"n_valid={n_valid} masked={masked} budget={budget_sum:.0f} "
                      f"owned_0={owner_0}")
        sample_ces.append(total_ce / max(1, n_pos))

    avg_ce = np.mean(sample_ces)
    max_ce = max(sample_ces)
    return avg_ce, max_ce


def main():
    print("Phase 52E: Bisection Debug")
    # Find most common P
    groups_all = build_dataset(2000, None)
    P_counts = {P: len(g) for P, g in groups_all.items()}
    best_P = max(P_counts, key=P_counts.get)
    print(f"Most common P: {best_P} ({P_counts[best_P]} samples)")

    # Test increasing batch sizes
    for B in [4, 8, 16, 32, 64]:
        print(f"\nB={B}, P={best_P}: ", end="", flush=True)
        avg_ce, max_ce = test_batch_size(B, best_P)
        if avg_ce is not None:
            ok = avg_ce < 50
            print(f"avg_CE={avg_ce:.2f} max_CE={max_ce:.2f} {'✅' if ok else '❌ EXPLODES'}")

    # Also test with mixed P
    print(f"\nMixed P test (B=4 each from P=24,28,32,36):")
    mixed_sts = []; mixed_data = []
    for P_test in [24, 28, 32, 36]:
        g = build_dataset(10, P_test)
        if P_test in g and len(g[P_test]) >= 4:
            batch = g[P_test][:4]
            mixed_sts.extend([x[0] for x in batch])
            mixed_data.extend(batch)

    if len(mixed_sts) >= 16:
        # Pad budget_seq to max P
        max_P = max(x[1].shape[1] for x in mixed_data)
        for i in range(len(mixed_data)):
            st, bs, pi, fi, sm, fm, nl = mixed_data[i]
            P_i = bs.shape[1]
            if P_i < max_P:
                bs_pad = np.zeros((M, max_P), dtype=np.float32)
                bs_pad[:, :P_i] = bs
                mixed_data[i] = (st, bs_pad, pi, fi, sm, fm, nl)

        B_mixed = len(mixed_sts)
        st_b = stack_env_states(mixed_sts)
        bgt_b = np.stack([x[1] for x in mixed_data])
        pid_b = np.array([x[2] for x in mixed_data], dtype=np.int32)
        fid_b = np.array([x[3] for x in mixed_data], dtype=np.int32)
        sm_b = np.array([x[4] for x in mixed_data], dtype=np.float32)
        fm_b = np.array([x[5] for x in mixed_data], dtype=np.float32)

        params = init_pair_policy_params(jax.random.PRNGKey(42))
        ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
        pf = extract_planet_features(st_b); gf = extract_global_features(st_b, 0); pe, ge = _encode(ep, pf, gf)

        # Non-JIT CE per sample
        for bi in range(B_mixed):
            P_i = mixed_data[bi][1].shape[1]  # original P before padding
            total_ce = 0.0
            for pos in range(M):
                sm = sm_b[bi, pos]
                if sm == 0: continue
                bgt = jnp.array(bgt_b[bi, pos, :P_i])[None, :]  # use original P
                st_i = jax.tree.map(lambda x: x[bi:bi + 1], st_b)
                pl, sl = compute_pair_logits(params, pe[bi:bi + 1], ge[bi:bi + 1], st_i, 0, bgt)
                all_l = jnp.concatenate([pl.reshape(1, max_P * max_P), sl[:, None]], -1)
                all_lp = jax.nn.log_softmax(all_l, -1)
                pt = int(np.clip(pid_b[bi, pos], 0, max_P * max_P))
                ce = -float(all_lp[0, pt])
                total_ce += ce
                if ce > 1e6:
                    print(f"  BAD mixed b{bi}p{pos}: CE={ce:.1e} P_i={P_i} max_P={max_P}")
            avg = total_ce / max(1, M)
            print(f"  mixed b{bi}: avg_CE={avg:.2f} (P={P_i})")


if __name__ == '__main__':
    main()
