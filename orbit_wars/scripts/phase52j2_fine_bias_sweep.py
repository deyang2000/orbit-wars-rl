#!/usr/bin/env python3
"""Phase 52J2: Fine STOP Bias Sweep (vanilla only)."""
import sys; sys.stderr.write('START\n'); sys.stderr.flush()
import collections, json, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CHECKPOINT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
          'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
          'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']
B_EVAL = 32; M = 12; TARGET_SAMPLES = 576

BIASES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25]


def _make_minimal_state(Bv, Pv, px, py, pships, powner, pactive):
    return EnvState(
        planets_id=jnp.full((Bv, Pv), -1, jnp.int32),
        planets_owner=powner, planets_x=px, planets_y=py,
        planets_radius=jnp.ones((Bv, Pv), jnp.float32) * 5.0,
        planets_ships=pships,
        planets_production=jnp.ones((Bv, Pv), jnp.float32) * 3.0,
        planets_active=pactive,
        planets_initial_x=px, planets_initial_y=py,
        comet_planet_ids=jnp.zeros((Bv, 0, 4, 0), jnp.int32),
        comet_path_x=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_y=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_len=jnp.zeros((Bv, 0), jnp.int32),
        comet_ships=jnp.zeros((Bv, 0), jnp.float32),
        comet_spawn_step=jnp.zeros((Bv, 0), jnp.int32),
        comet_path_index=jnp.zeros((Bv, 0), jnp.int32),
        fleets_id=jnp.full((Bv, 1), -1, jnp.int32),
        fleets_owner=jnp.full((Bv, 1), -1, jnp.int32),
        fleets_x=jnp.zeros((Bv, 1), jnp.float32),
        fleets_y=jnp.zeros((Bv, 1), jnp.float32),
        fleets_angle=jnp.zeros((Bv, 1), jnp.float32),
        fleets_ships=jnp.zeros((Bv, 1), jnp.float32),
        fleets_from_planet=jnp.zeros((Bv, 1), jnp.int32),
        fleets_active=jnp.zeros((Bv, 1), bool),
        step=jnp.zeros((Bv,), jnp.int32), done=jnp.zeros((Bv,), bool),
        winner=jnp.zeros((Bv,), jnp.int32), next_fleet_id=jnp.zeros((Bv,), jnp.int32),
        angular_velocity=jnp.array([0.035], jnp.float32),
        max_ship_speed=jnp.array([10.0], jnp.float32),
        episode_steps=jnp.array([300], jnp.int32))


def load_eval_samples(max_samples):
    groups = collections.defaultdict(list)
    total = 0
    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if total >= max_samples: break
                line = line.strip()
                if not line: continue
                d = json.loads(line)
                planets = d.get('planets', [])
                if not planets: continue
                P = len(planets)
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
                pf_np = np.array(extract_planet_features(st)[0])
                gf_np = np.array(extract_global_features(st, 0)[0])
                px_np = np.array(px_a[0]); py_np = np.array(py_a[0])
                ps_np = np.array(ps[0]); po_np = np.array(pown[0]); pa_np = np.array(pact[0])
                groups[P].append({'pf': pf_np, 'gf': gf_np, 'px': px_np, 'py': py_np,
                                  'pships': ps_np, 'powner': po_np, 'pactive': pa_np})
                total += 1
    return groups, total


def sample_actions_vanilla(params, state, player, key, stop_bias,
                            planet_emb=None, global_emb=None):
    """Vanilla autoregressive sampling with stop_bias + stopped flag."""
    Bv = state.planets_active.shape[0]; Pv = state.planets_active.shape[1]
    STOP_IDX = Pv * Pv

    def _step(carry, step_idx):
        budget, logp_sum, lc, stopped = carry
        pl, sl = compute_pair_logits_at_step(
            params, planet_emb, global_emb, state, player, budget, step_idx)

        sl_biased = jnp.where(stopped, sl + 1e9, sl + stop_bias)
        pl_masked = jnp.where(stopped[:, None, None], -1e9, pl)

        all_l = jnp.concatenate([pl_masked.reshape(Bv, Pv * Pv), sl_biased[:, None]], axis=-1)
        gumbel = -jnp.log(-jnp.log(jax.random.uniform(
            jax.random.fold_in(key, step_idx), (Bv, Pv * Pv + 1)) + 1e-8) + 1e-8)
        sampled = jnp.argmax(all_l + gumbel, axis=-1)

        is_stop = (sampled == STOP_IDX) | stopped
        src_idx = jnp.where(stopped, jnp.zeros(Bv, dtype=jnp.int32), sampled // Pv)
        tgt_idx = jnp.where(stopped, jnp.zeros(Bv, dtype=jnp.int32), sampled % Pv)

        fl = compute_fraction_logits(params, planet_emb, src_idx, tgt_idx)
        frac_key = jax.random.fold_in(key, step_idx * 1000 + 1)
        frac_gumbel = -jnp.log(-jnp.log(jax.random.uniform(frac_key, (Bv, N_FRAC)) + 1e-8) + 1e-8)
        frac_idx = jnp.argmax(fl + frac_gumbel, axis=-1)
        frac_idx = jnp.where(stopped, jnp.zeros(Bv, dtype=jnp.int32), frac_idx)

        budget_new, ships = apply_virtual_launch(budget, src_idx, frac_idx, state)
        budget_new = jnp.where(is_stop[:, None].repeat(Pv, axis=1), budget, budget_new)

        src_id = jnp.take_along_axis(state.planets_id, src_idx[:, None], axis=-1)[:, 0].astype(jnp.float32)
        tgt_x = jnp.take_along_axis(state.planets_x, tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(state.planets_y, tgt_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(state.planets_x, src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(state.planets_y, src_idx[:, None], axis=-1)[:, 0]
        angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        action = jnp.stack([src_id, angle, ships], axis=-1)
        action = jnp.where(is_stop[:, None], jnp.array([-1.0, 0.0, 0.0]), action)

        stopped_new = stopped | (sampled == STOP_IDX)
        lc_new = lc + jnp.where(stopped_new, 0, 1).astype(jnp.int32)

        return (budget_new, logp_sum, lc_new, stopped_new), \
               (action, frac_idx, is_stop, src_idx, budget)

    init_carry = (init_budget(state, player), jnp.zeros(Bv),
                  jnp.zeros(Bv, dtype=jnp.int32), jnp.zeros(Bv, bool))
    (_, _, final_lc, _), (actions, frac_idx, stops, src_idx, budget_seq) = \
        jax.lax.scan(_step, init_carry, jnp.arange(MAX_PAIRS))
    return (jnp.transpose(actions, (1, 0, 2)), jnp.transpose(frac_idx, (1, 0)),
            jnp.transpose(stops, (1, 0)), jnp.transpose(src_idx, (1, 0)),
            final_lc, jnp.transpose(budget_seq, (2, 1, 0)))


def compute_metrics(all_stops, all_fracs, all_srcs, all_budgets, all_powner, all_pships):
    # Per-P data — concatenate within same shape groups
    stops = np.concatenate(all_stops, axis=0)       # [N, M]
    fracs = np.concatenate(all_fracs, axis=0)       # [N, M]
    srcs = np.concatenate(all_srcs, axis=0)         # [N, M]
    N = stops.shape[0]

    # Launch count = position of first STOP
    first_stop = np.argmax(stops, axis=1)
    never_stop = ~stops.any(axis=1)
    first_stop[never_stop] = M
    lc = first_stop.copy()

    # Distinct sources + validation (per-P data, aligned within each batch group)
    distinct_srcs = np.zeros(N, dtype=np.int32)
    invalid_count = 0; budget_violation_count = 0; total_launches = 0
    i_offset = 0
    for g_idx in range(len(all_powner)):
        powner_g = all_powner[g_idx]  # [B, P]
        budgets_g = all_budgets[g_idx]  # [B, P, M]
        B_g = powner_g.shape[0]; P_g = powner_g.shape[1]
        for i in range(B_g):
            gi = i_offset + i
            if gi >= N: break
            src_set = set()
            for pos in range(first_stop[gi]):
                src = int(srcs[gi, pos])
                src_set.add(src)
                # Invalid check
                if src < 0 or src >= P_g or powner_g[i, src] != 0:
                    invalid_count += 1
                # Budget violation: budgets_g has shape [P, B, M]
                if budgets_g[src, i, pos] < 1.0:
                    budget_violation_count += 1
                total_launches += 1
            distinct_srcs[gi] = len(src_set)
        i_offset += B_g

    # Fraction histogram (up to first STOP)
    non_stop_mask = np.zeros_like(stops, dtype=bool)
    for i in range(N):
        if first_stop[i] > 0:
            non_stop_mask[i, :first_stop[i]] = True
    frac_flat = fracs[non_stop_mask].flatten()
    frac_pct = {}
    if len(frac_flat) > 0:
        frac_counts = np.bincount(frac_flat.astype(int), minlength=N_FRAC)
        frac_pct = {f'{float(FRAC_BINS[i]):.2f}': float(frac_counts[i] / max(1, frac_counts.sum()) * 100)
                    for i in range(N_FRAC)}

    return {
        'n': N,
        'avg_launches': float(lc.mean()),
        'p50_launches': float(np.median(lc.astype(float))),
        'p90_launches': float(np.percentile(lc.astype(float), 90)),
        'max_launches': int(lc.max()),
        'geq2_rate': float((lc >= 2).mean()),
        'geq3_rate': float((lc >= 3).mean()),
        'geq5_rate': float((lc >= 5).mean()),
        'never_stop_rate': float(never_stop.mean()),
        'avg_distinct_srcs': float(distinct_srcs.mean()),
        'multi_source_rate': float((distinct_srcs >= 2).mean()),
        'one_to_multi_rate': float((distinct_srcs >= 3).mean()),
        'stop_positions': {int(i): int((first_stop == i).sum()) for i in range(M + 1)},
        'fraction_pct': frac_pct,
        'launch_dist': {int(i): int((lc == i).sum()) for i in range(int(min(lc.max(), 12)) + 1)},
        'invalid_rate': float(invalid_count / max(1, total_launches)),
        'budget_violation_rate': float(budget_violation_count / max(1, total_launches)),
    }


def main():
    print(f"=== Phase 52J2: Fine STOP Bias Sweep ===")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Biases: {BIASES}")

    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    print("\nLoading eval data...")
    t0 = time.perf_counter()
    groups, n_loaded = load_eval_samples(TARGET_SAMPLES)
    print(f"Loaded {n_loaded} samples across {len(groups)} P-groups in {time.perf_counter()-t0:.0f}s")

    print("\nCompiling eval JIT per P...")
    eval_fns = {}
    for P in sorted(groups.keys()):
        samples = groups[P]; n_b = min(B_EVAL, len(samples))
        bi = list(range(n_b)) + [0] * (B_EVAL - n_b)
        samps = [samples[i] for i in bi]
        px_b = jnp.array(np.stack([s['px'] for s in samps]))
        py_b = jnp.array(np.stack([s['py'] for s in samps]))
        ps_b = jnp.array(np.stack([s['pships'] for s in samps]))
        po_b = jnp.array(np.stack([s['powner'] for s in samps]))
        pa_b = jnp.array(np.stack([s['pactive'] for s in samps]))
        pf_b = jnp.array(np.stack([s['pf'] for s in samps]))
        gf_b = jnp.array(np.stack([s['gf'] for s in samps]))
        state_d = _make_minimal_state(B_EVAL, P, px_b, py_b, ps_b, po_b, pa_b)
        pe_d, ge_d = _encode(ep, pf_b, gf_b)

        @jax.jit
        def _eval(_st, _pe, _ge, _key, _bias):
            _act, _fi, _sto, _src, _lc, _budget = sample_actions_vanilla(
                params, _st, 0, _key, _bias,
                planet_emb=_pe, global_emb=_ge)
            return _sto, _fi, _src, _budget

        key0 = jax.random.PRNGKey(0)
        _eval(state_d, pe_d, ge_d, key0, 0.0)
        jax.block_until_ready(_eval(state_d, pe_d, ge_d, key0, 0.0))
        eval_fns[P] = {'fn': _eval, 'samples': samples, 'n_avail': len(samples)}
        print(f"  P={P}: compiled")

    # ── Sweep ──
    print(f"\n{'='*105}")
    header = (f"{'Bias':>6s} | {'avg_lc':>7s} | {'p50':>4s} | {'p90':>4s} | {'never':>6s} | "
              f"{'>=2':>5s} | {'>=3':>5s} | {'dsrc':>5s} | {'multi':>6s} | "
              f"{'inv%':>5s} | {'budV%':>5s} | {'frac1.0':>7s}")
    print(header)
    print(f"{'='*105}")

    all_results = {}
    for bias in BIASES:
        all_stops = []; all_fracs = []; all_srcs = []; all_budgets = []
        all_powner_ = []; all_pships_ = []
        sd = 0

        for P in sorted(eval_fns.keys()):
            if sd >= TARGET_SAMPLES: break
            ef = eval_fns[P]; fn = ef['fn']
            n_take = min(ef['n_avail'], TARGET_SAMPLES - sd)
            for start in range(0, n_take, B_EVAL):
                end = min(start + B_EVAL, n_take)
                ab = end - start
                bi = list(range(start, end))
                if ab < B_EVAL: bi += [bi[-1]] * (B_EVAL - ab)
                samps = [ef['samples'][i] for i in bi]
                px_b = jnp.array(np.stack([s['px'] for s in samps]))
                py_b = jnp.array(np.stack([s['py'] for s in samps]))
                ps_b = jnp.array(np.stack([s['pships'] for s in samps]))
                po_b = jnp.array(np.stack([s['powner'] for s in samps]))
                pa_b = jnp.array(np.stack([s['pactive'] for s in samps]))
                pf_b = jnp.array(np.stack([s['pf'] for s in samps]))
                gf_b = jnp.array(np.stack([s['gf'] for s in samps]))
                st_b = _make_minimal_state(B_EVAL, P, px_b, py_b, ps_b, po_b, pa_b)
                pe_b, ge_b = _encode(ep, pf_b, gf_b)
                key_b = jax.random.PRNGKey(int(bias * 10000) + sd + start)
                s, f, sr, budg = fn(st_b, pe_b, ge_b, key_b, bias)
                jax.block_until_ready(s)
                all_stops.append(np.array(s[:ab]))
                all_fracs.append(np.array(f[:ab]))
                all_srcs.append(np.array(sr[:ab]))
                # budg has shape [P, B, M] — slice batch dim (axis 1)
                all_budgets.append(np.array(budg)[:, :ab, :])
                all_powner_.append(np.array(po_b[:ab]))
                all_pships_.append(np.array(ps_b[:ab]))
                sd += ab

        m = compute_metrics(all_stops, all_fracs, all_srcs, all_budgets,
                            all_powner_, all_pships_)
        all_results[bias] = m

        print(f"{bias:6.2f} | {m['avg_launches']:7.2f} | {m['p50_launches']:4.0f} | "
              f"{m['p90_launches']:4.0f} | {m['never_stop_rate']:6.1%} | "
              f"{m['geq2_rate']:5.1%} | {m['geq3_rate']:5.1%} | "
              f"{m['avg_distinct_srcs']:5.2f} | {m['multi_source_rate']:6.1%} | "
              f"{m['invalid_rate']:5.1%} | {m['budget_violation_rate']:5.1%} | "
              f"{m['fraction_pct'].get('1.00',0):6.1f}%")

    # ── STOP histogram ──
    print(f"\n{'='*105}")
    print("STOP position histograms:")
    for bias in BIASES:
        m = all_results[bias]; sp = m['stop_positions']
        hist = ' '.join([f"p{i}:{sp.get(i,0):3d}" for i in range(8)])
        never = sp.get(M, 0)
        print(f"  bias={bias:5.2f}: {hist} ... never:{never:3d}  lc={m['avg_launches']:.1f} dsrc={m['avg_distinct_srcs']:.2f}")

    # ── Fraction distribution for best biases ──
    print(f"\nFraction distributions (selected biases):")
    for bias in [0.0, 0.1, 0.2, 0.3, 0.5]:
        if bias in all_results:
            fp = all_results[bias]['fraction_pct']
            print(f"  bias={bias:.2f}: {fp}")

    # ── Recommendation ──
    print(f"\n{'='*105}")
    print("Criteria: avg_lc 3.0-4.5, never_stop < 5%, multi_src > 35%, d_src > 2.0, >=3 > 25%")
    print(f"{'Bias':>6s} | {'avg_lc':>7s} | {'never':>6s} | {'multi':>6s} | {'dsrc':>5s} | {'>=3':>5s} | {'Status'}")
    print(f"{'-'*60}")

    candidates = []
    for bias in BIASES:
        m = all_results[bias]
        ok_lc = 3.0 <= m['avg_launches'] <= 4.5
        ok_ns = m['never_stop_rate'] < 0.05
        ok_ms = m['multi_source_rate'] > 0.35
        ok_ds = m['avg_distinct_srcs'] > 2.0
        ok_g3 = m['geq3_rate'] > 0.25
        ok = ok_lc and ok_ns and ok_ms and ok_ds and ok_g3

        status = '✅' if ok else (
            f'❌ {"lc" if not ok_lc else ""}{" ns" if not ok_ns else ""}'
            f'{" ms" if not ok_ms else ""}{" ds" if not ok_ds else ""}{" g3" if not ok_g3 else ""}'
        )
        print(f"{bias:6.2f} | {m['avg_launches']:7.2f} | {m['never_stop_rate']:6.1%} | "
              f"{m['multi_source_rate']:6.1%} | {m['avg_distinct_srcs']:5.2f} | "
              f"{m['geq3_rate']:5.1%} | {status}")

        if ok:
            candidates.append((bias, m))

    if candidates:
        # Pick best: closest to avg_lc=4.0 with lowest never_stop
        best = min(candidates, key=lambda x: abs(x[1]['avg_launches'] - 4.0) + x[1]['never_stop_rate'] * 50)
        b, m = best
        print(f"\n  🏆 BEST: bias={b:.2f}")
        print(f"     avg_lc={m['avg_launches']:.2f} p50={m['p50_launches']:.0f} never_stop={m['never_stop_rate']:.2%}")
        print(f"     multi_src={m['multi_source_rate']:.1%} d_src={m['avg_distinct_srcs']:.2f}")
        print(f"     >=2={m['geq2_rate']:.1%} >=3={m['geq3_rate']:.1%} >=5={m['geq5_rate']:.1%}")
        print(f"     invalid={m['invalid_rate']:.3%} budget_violation={m['budget_violation_rate']:.3%}")
    else:
        # Find closest compromise
        best = min(BIASES, key=lambda b: (
            abs(all_results[b]['avg_launches'] - 3.5) +
            all_results[b]['never_stop_rate'] * 100 +
            max(0, 0.35 - all_results[b]['multi_source_rate']) * 50
        ))
        m = all_results[best]
        print(f"\n  No perfect match. Closest: bias={best:.2f}")
        print(f"     avg_lc={m['avg_launches']:.2f} never_stop={m['never_stop_rate']:.2%} multi={m['multi_source_rate']:.1%}")

    return all_results


if __name__ == '__main__':
    main()
