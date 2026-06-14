#!/usr/bin/env python3
"""Diagnose P=32 & P=44 loss explosion: per-sample loss in problematic batches."""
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
MAX_SAMPLES = 2000; B = 32; M = 12

# Copy minimal state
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


def quick_load(target_Ps={32, 44}):
    """Load only samples with P in target_Ps, max MAX_SAMPLES total per P."""
    acc = collections.defaultdict(lambda: {
        'pf': [], 'gf': [], 'px': [], 'py': [], 'pships': [],
        'powner': [], 'pactive': [],
        'bgt': [], 'pid': [], 'fid': [], 'sm': [], 'fm': [],
        'planet_data': [],  # for debugging
        'n_launches': [],
    })
    total = 0

    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if all(len(acc[P]['pf']) >= MAX_SAMPLES for P in target_Ps): break
                line = line.strip()
                if not line: continue
                d = json.loads(line)
                planets = d.get('planets', [])
                moves = d.get('expert_moves', [])
                if not moves or not planets: continue
                P = len(planets)
                if P not in target_Ps: continue
                if len(acc[P]['pf']) >= MAX_SAMPLES: continue

                pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
                p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
                p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0) for p in planets}

                # Build state
                pid_a = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
                px_a = np.zeros((1, P), np.float32); py_a = np.zeros((1, P), np.float32)
                pr = np.zeros((1, P), np.float32); ps = np.zeros((1, P), np.float32)
                pp_a = np.zeros((1, P), np.float32); pact = np.zeros((1, P), bool)
                pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
                for i, p in enumerate(planets):
                    if i >= P: break
                    pid_a[0, i] = int(p[0]); pown[0, i] = int(p[1])
                    px_a[0, i] = float(p[2]); py_a[0, i] = float(p[3])
                    pr[0, i] = float(p[4]) if len(p) > 4 else 5.0
                    ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
                    pp_a[0, i] = float(p[6]) if len(p) > 6 else 3.0; pact[0, i] = True
                    pix[0, i] = px_a[0, i]; piy[0, i] = py_a[0, i]
                st = EnvState(
                    planets_id=pid_a, planets_owner=pown, planets_x=px_a, planets_y=py_a,
                    planets_radius=pr, planets_ships=ps, planets_production=pp_a, planets_active=pact,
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
                init_b = init_budget(st, 0)
                budget_np = np.array(init_b[0])
                px_np = np.array(px_a[0]); py_np = np.array(py_a[0])
                ps_np = np.array(ps[0])
                po_np = np.array(pown[0]); pa_np = np.array(pact[0])
                pf_np = np.array(extract_planet_features(st)[0])
                gf_np = np.array(extract_global_features(st, 0)[0])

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
                    frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
                    fi = int(np.argmin(np.abs(FRAC_BINS - frac)))
                    launches.append((sid, bt, fi))
                if not launches: continue

                n = min(len(launches), M)
                bs = np.zeros((M, P), np.float32); bs[0] = budget_np
                pi = np.full(M, -1, np.int32); fi_arr = np.zeros(M, np.int32)
                sm = np.zeros(M, np.float32); fm = np.zeros(M, np.float32)
                skipped = 0
                for pos in range(n):
                    sid, tid, fi = launches[pos]
                    si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
                    if si < 0 or ti < 0:
                        skipped += 1
                        continue
                    pi[pos] = si * P + ti; fi_arr[pos] = fi
                    sm[pos] = 1.0; fm[pos] = 1.0
                    ss = float(FRAC_BINS[fi] * budget_np[si])
                    budget_np[si] = max(0, budget_np[si] - ss)
                    if pos + 1 < M: bs[pos + 1] = budget_np.copy()
                if n < M:
                    pi[n] = P * P; sm[n] = 1.0

                a = acc[P]
                a['pf'].append(pf_np); a['gf'].append(gf_np)
                a['px'].append(px_np); a['py'].append(py_np)
                a['pships'].append(ps_np)
                a['powner'].append(po_np); a['pactive'].append(pa_np)
                a['bgt'].append(bs); a['pid'].append(pi)
                a['fid'].append(fi_arr); a['sm'].append(sm); a['fm'].append(fm)
                a['planet_data'].append({'planets': planets, 'moves': moves, 'launches': launches,
                                         'P': P, 'n': n, 'skipped': skipped})
                a['n_launches'].append(n)
                total += 1

    prepacked = {}
    for P in sorted(acc.keys()):
        a = acc[P]
        if a['pf']:
            prepacked[P] = {
                'pf': np.stack(a['pf']), 'gf': np.stack(a['gf']),
                'px': np.stack(a['px']), 'py': np.stack(a['py']),
                'pships': np.stack(a['pships']), 'powner': np.stack(a['powner']),
                'pactive': np.stack(a['pactive']),
                'bgt': np.stack(a['bgt']), 'pid': np.stack(a['pid']),
                'fid': np.stack(a['fid']), 'sm': np.stack(a['sm']), 'fm': np.stack(a['fm']),
                'planet_data': a['planet_data'], 'n_launches': a['n_launches'],
            }
    return prepacked


def main():
    print("=== P=32/P=44 Loss Diagnosis ===")
    t0 = time.perf_counter()
    prepacked = quick_load({32, 44})
    print(f'Loaded P=32: {len(prepacked.get(32, {}).get("pf", []))} samples, '
          f'P=44: {len(prepacked.get(44, {}).get("pf", []))} samples')
    print(f'Load time: {time.perf_counter()-t0:.0f}s')

    params = init_pair_policy_params(jax.random.PRNGKey(42))
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    for P in [32, 44]:
        data = prepacked.get(P)
        if data is None: continue
        STOP = P * P; N = data['pf'].shape[0]
        print(f'\n=== P={P}: {N} samples, STOP={STOP} ===')

        # Launch count distribution
        from collections import Counter
        lc = Counter(data['n_launches'])
        print(f'  Launches per sample: {dict(sorted(lc.items()))}')
        skipped_samples = sum(1 for pd in data['planet_data'] if pd['skipped'] > 0)
        print(f'  Samples with skipped launches: {skipped_samples}/{N}')

        # Per-sample loss (no training, fresh params)
        @jax.jit
        def per_sample_loss(params, pf, gf, px, py, pships, powner, pactive, bgt, pid, fid, sm, fm):
            B_a = pf.shape[0]
            state = _make_minimal_state(B_a, P, px, py, pships, powner, pactive)
            pe, ge = _encode(ep, pf, gf)
            sample_losses = jnp.zeros((B_a,), jnp.float32)
            for pos in range(M):
                pl, sl = compute_pair_logits(params, pe, ge, state, 0, bgt[:, pos, :])
                al = jnp.concatenate([pl.reshape(B_a, STOP), sl[:, None]], -1)
                alp = jax.nn.log_softmax(al, -1)
                pair_labels = jnp.clip(pid[:, pos], 0, STOP)
                sample_losses += sm[:, pos] * (-alp[jnp.arange(B_a), pair_labels])
                pv = pid[:, pos]; is_pair = (pv != STOP)
                si = jnp.clip(pv // P, 0, P - 1)
                ti = jnp.clip(pv % P, 0, P - 1)
                fl = compute_fraction_logits(params, pe, si, ti)
                flp = jax.nn.log_softmax(fl, -1)
                frac_ce = -flp[jnp.arange(B_a), jnp.clip(fid[:, pos], 0, N_FRAC - 1)]
                frac_w = sm[:, pos] * fm[:, pos] * is_pair.astype(jnp.float32)
                sample_losses += frac_w * frac_ce
            return sample_losses / M

        # Check first 5 batches (B=32 each)
        all_sample_losses = []
        n_batches = min(20, N // B)
        for b_idx in range(n_batches):
            bi = np.arange(b_idx * B, (b_idx + 1) * B)
            batch = {k: jnp.array(v[bi]) for k, v in data.items() if k not in ('planet_data', 'n_launches')}
            sl = per_sample_loss(params, batch['pf'], batch['gf'],
                                 batch['px'], batch['py'], batch['pships'],
                                 batch['powner'], batch['pactive'],
                                 batch['bgt'], batch['pid'], batch['fid'],
                                 batch['sm'], batch['fm'])
            sl_np = np.array(sl)
            all_sample_losses.extend(sl_np.tolist())
            batch_mean = float(sl_np.mean())
            batch_max = float(sl_np.max())
            flag = '⚠️ ' if batch_max > 20 else ''
            print(f'  batch {b_idx:3d}: mean_loss={batch_mean:.4f} max_loss={batch_max:.4f} {flag}')

        all_sl = np.array(all_sample_losses)
        print(f'\n  Summary: mean={all_sl.mean():.4f} median={np.median(all_sl):.4f} '
              f'min={all_sl.min():.4f} max={all_sl.max():.4f}')
        high_loss = all_sl > 100
        if high_loss.any():
            print(f'  HIGH LOSS SAMPLES (>100): {high_loss.sum()}/{len(all_sl)}')

        # Inspect a high-loss sample
        if high_loss.any():
            hi_idx = np.where(all_sl > 100)[0][0]
            actual_sample_idx = hi_idx  # in the first n_batches*B samples
            pd_sample = data['planet_data'][actual_sample_idx]
            print(f'\n  --- Inspecting sample {actual_sample_idx} (loss={all_sl[hi_idx]:.1f}) ---')
            print(f'  P={pd_sample["P"]}, n_launches={pd_sample["n"]}, skipped={pd_sample["skipped"]}')
            print(f'  Planets ({len(pd_sample["planets"])}):')
            for p in pd_sample['planets'][:5]:
                print(f'    id={int(p[0])} owner={int(p[1])} ships={float(p[5]) if len(p)>5 else 0:.1f} pos=({float(p[2]):.0f},{float(p[3]):.0f})')
            if len(pd_sample['planets']) > 5:
                print(f'    ... and {len(pd_sample["planets"])-5} more')
            print(f'  Expert moves ({len(pd_sample["moves"])}):')
            for m in pd_sample['moves'][:6]:
                print(f'    origin={m[0]} angle={m[1]:.3f} ships={m[2]:.1f}')
            if len(pd_sample['moves']) > 6:
                print(f'    ... and {len(pd_sample["moves"])-6} more')
            print(f'  Parsed launches ({len(pd_sample["launches"])}):')
            for l in pd_sample['launches'][:6]:
                print(f'    src={l[0]} tgt={l[1]} frac_bin={l[2]}')

            # Check: which positions have the pair masked?
            actual_bi = hi_idx % B
            batch_num = hi_idx // B
            bi = np.arange(batch_num * B, (batch_num + 1) * B)
            batch = {k: jnp.array(v[bi]) for k, v in data.items() if k not in ('planet_data', 'n_launches')}
            pid_val = int(batch['pid'][actual_bi, 0])  # first position
            sm_val = float(batch['sm'][actual_bi, 0])
            bgt_val = np.array(batch['bgt'][actual_bi, 0])  # [P]
            pships_val = np.array(batch['pships'][actual_bi])  # [P]
            powner_val = np.array(batch['powner'][actual_bi])  # [P]
            print(f'\n  Position 0 details:')
            print(f'    pair_id={pid_val} sm={sm_val}')
            if pid_val >= 0 and pid_val < STOP:
                si = pid_val // P; ti = pid_val % P
                print(f'    src_idx={si} tgt_idx={ti}')
                print(f'    src_budget={bgt_val[si]:.2f} src_ships={pships_val[si]:.2f} src_owner={powner_val[si]}')
                print(f'    budget_ok={bgt_val[si] >= 1.0} owner_ok={powner_val[si]==0}')
            elif pid_val == STOP:
                print(f'    (STOP)')
            else:
                print(f'    (invalid/clipped to 0)')

if __name__ == '__main__':
    main()
